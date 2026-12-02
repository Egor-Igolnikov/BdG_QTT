module Hankel

using LinearAlgebra
using SpecialFunctions: besselj

export hankel_grid, bessel_zeros, clear_grid_cache!, round_mpo, tt_ranks, MPO, TTVector

function _check_size(dimension::Integer)
    dimension >= 2 && ispow2(dimension) ||
        throw(ArgumentError("Dimension must be a power of two and at least 2"))
    return trailing_zeros(dimension)
end

"""Compute the first `count` positive zeros of the Bessel function `J_nu`."""
function bessel_zeros(
    count::Integer;
    nu::Integer = 0,
    rtol::Real = eps(Float64),
)
    count >= 1 || throw(ArgumentError("count must be positive"))
    nu >= 0 || throw(ArgumentError("nu must be nonnegative"))
    0 < rtol < 1e-6 || throw(ArgumentError("rtol must be between 0 and 1e-6"))

    roots = Vector{Float64}(undef, count)
    step = pi / 4
    left = max(Float64(nu), 1e-8)
    left_value = besselj(nu, left)
    root_count = 0

    while root_count < count
        right = left + step
        right_value = besselj(nu, right)
        isfinite(left_value) && isfinite(right_value) ||
            error("Nonfinite Bessel evaluation")

        if right_value == 0
            root_count += 1
            roots[root_count] = right
        elseif left_value != 0 && signbit(left_value) != signbit(right_value)
            a = left
            b = right
            value_a = left_value

            while b - a > rtol * max(1.0, (abs(a) + abs(b)) / 2)
                midpoint = a + (b - a) / 2
                (midpoint == a || midpoint == b) && break
                midpoint_value = besselj(nu, midpoint)

                if midpoint_value == 0
                    a = midpoint
                    b = midpoint
                    break
                elseif signbit(midpoint_value) == signbit(value_a)
                    a = midpoint
                    value_a = midpoint_value
                else
                    b = midpoint
                end
            end

            root_count += 1
            roots[root_count] = (a + b) / 2
        end

        left = right
        left_value = right_value
    end

    return roots
end

const _grid_cache = Dict{Tuple{Int, Int, Symbol}, Any}()

function clear_grid_cache!()
    empty!(_grid_cache)
    return nothing
end

function _grid_uncached(
    dimension::Integer;
    nu::Integer = 0,
    normalization::Symbol = :absolute,
)
    _check_size(dimension)
    normalization in (:absolute, :signed) ||
        throw(ArgumentError("normalization must be :absolute or :signed"))

    roots = bessel_zeros(dimension + 1; nu)
    alpha = roots[1:dimension]
    S = roots[dimension + 1]
    b = besselj.(nu + 1, alpha)
    normalization == :absolute && (b = abs.(b))

    return (; alpha, S, b)
end

"""Return the radial grid defined by zeros of `J_nu`."""
function hankel_grid(
    dimension::Integer;
    nu::Integer = 0,
    normalization::Symbol = :absolute,
)
    _check_size(dimension)
    nu >= 0 || throw(ArgumentError("nu must be nonnegative"))
    normalization in (:absolute, :signed) ||
        throw(ArgumentError("Invalid normalization"))

    key = (Int(dimension), Int(nu), normalization)
    grid = get!(_grid_cache, key) do
        _grid_uncached(dimension; nu, normalization)
    end

    return (
        alpha = copy(grid.alpha),
        S = grid.S,
        b = copy(grid.b),
    )
end

"""Matrix-product-operator representation with binary physical indices."""
struct MPO{T <: Number}
    cores::Vector{Array{T, 4}}
    output_bits::Symbol
    input_bits::Symbol
end

"""Tensor-train representation of a vector with binary physical indices."""
struct TTVector{T <: Number}
    cores::Vector{Array{T, 3}}
    bits::Symbol
end

function _rank_for_tail(singular_values, tolerance_squared::Real, rank_limit::Integer)
    tail_squared = zeros(Float64, length(singular_values) + 1)

    for index in length(singular_values):-1:1
        tail_squared[index] =
            tail_squared[index + 1] + abs2(singular_values[index])
    end

    required_rank = findfirst(
        index -> tail_squared[index + 1] <= tolerance_squared,
        1:length(singular_values),
    )
    rank = min(something(required_rank, length(singular_values)), rank_limit)

    return rank, tail_squared[rank + 1]
end

"""Convert a vector into a binary tensor train using TT-SVD."""
function vector_to_mps(
    vector::AbstractVector;
    tol::Real = 1e-12,
    maxrank::Integer = typemax(Int),
    bits::Symbol = :msb,
)
    dimension = length(vector)
    site_count = _check_size(dimension)

    bits in (:msb, :lsb) || throw(ArgumentError("bits must be :msb or :lsb"))
    0 <= tol < 1 || throw(ArgumentError("tol must be in [0, 1)"))
    maxrank >= 1 || throw(ArgumentError("maxrank must be positive"))

    tensor = reshape(
        promote_type(eltype(vector), Float64).(vector),
        ntuple(_ -> 2, site_count),
    )
    bits == :msb && (tensor = permutedims(tensor, reverse(1:site_count)))

    vector_norm = norm(vector)
    vector_norm > 0 && (tensor ./= vector_norm)

    element_type = eltype(tensor)
    cores = Vector{Array{element_type, 3}}(undef, site_count)
    left_rank = 1
    local_tolerance_squared = tol^2 / max(1, site_count - 1)

    for site in 1:site_count-1
        factorization = svd(reshape(tensor, 2 * left_rank, :); full = false)
        rank, discarded_squared = _rank_for_tail(
            factorization.S,
            local_tolerance_squared,
            maxrank,
        )

        if discarded_squared > local_tolerance_squared * (1 + 1e-8)
            @warn "TT input rank limit is active" maxrank
        end

        cores[site] = reshape(
            Matrix(factorization.U[:, 1:rank]),
            left_rank,
            2,
            rank,
        )
        tensor = Diagonal(factorization.S[1:rank]) * factorization.Vt[1:rank, :]
        left_rank = rank
    end

    cores[end] = reshape(tensor .* vector_norm, left_rank, 2, 1)
    return TTVector(cores, bits)
end

function reverse_sites(vector::TTVector)
    cores = [
        permutedims(core, (3, 2, 1))
        for core in reverse(vector.cores)
    ]
    bit_order = vector.bits == :msb ? :lsb : :msb
    return TTVector(cores, bit_order)
end

function tt_ranks(tensor::Union{TTVector, MPO})
    return vcat(1, [size(core, ndims(core)) for core in tensor.cores])
end

function _mps_norm(vector::TTVector)
    element_type = eltype(vector.cores[1])
    environment = fill(one(element_type), 1, 1)

    for core in vector.cores
        right_rank = size(core, 3)
        next_environment = zeros(element_type, right_rank, right_rank)

        for physical_index in 1:2
            slice = @view core[:, physical_index, :]
            next_environment .+= adjoint(slice) * environment * slice
        end

        environment = next_environment
    end

    return sqrt(max(0.0, real(environment[1, 1])))
end

"""Round a TT vector by orthogonalization followed by a right-to-left SVD."""
function round_mps(
    vector::TTVector;
    tol::Real = 1e-10,
    maxrank::Integer = typemax(Int),
)
    0 <= tol < 1 || throw(ArgumentError("tol must be in [0, 1)"))
    maxrank >= 1 || throw(ArgumentError("maxrank must be positive"))

    cores = [copy(core) for core in vector.cores]
    site_count = length(cores)
    site_count == 1 && return TTVector(cores, vector.bits)

    for site in 1:site_count-1
        left_rank, _, right_rank = size(cores[site])
        factorization = qr(reshape(cores[site], 2 * left_rank, right_rank))
        rank = min(2 * left_rank, right_rank)

        q_factor = Matrix(factorization.Q[:, 1:rank])
        r_factor = Matrix(factorization.R)[1:rank, :]
        cores[site] = reshape(q_factor, left_rank, 2, rank)

        next_right_rank = size(cores[site + 1], 3)
        cores[site + 1] = reshape(
            r_factor * reshape(cores[site + 1], right_rank, :),
            rank,
            2,
            next_right_rank,
        )
    end

    local_tolerance_squared = (tol * norm(cores[end]))^2 / (site_count - 1)

    for site in site_count:-1:2
        left_rank, _, right_rank = size(cores[site])
        factorization = svd(reshape(cores[site], left_rank, 2 * right_rank); full = false)
        rank, discarded_squared = _rank_for_tail(
            factorization.S,
            local_tolerance_squared,
            maxrank,
        )

        if discarded_squared > local_tolerance_squared * (1 + 1e-8)
            @warn "TT rounding rank limit is active" maxrank
        end

        cores[site] = reshape(
            Matrix(factorization.Vt[1:rank, :]),
            rank,
            2,
            right_rank,
        )

        carry = factorization.U[:, 1:rank] * Diagonal(factorization.S[1:rank])
        previous_left_rank = size(cores[site - 1], 1)
        cores[site - 1] = reshape(
            reshape(cores[site - 1], :, left_rank) * carry,
            previous_left_rank,
            2,
            rank,
        )
    end

    return TTVector(cores, vector.bits)
end

"""Apply an MPO to a TT vector and optionally round the result."""
function apply_mpo(
    operator::MPO,
    vector::TTVector;
    tol::Real = 1e-10,
    maxrank::Integer = typemax(Int),
    round::Bool = true,
)
    length(operator.cores) == length(vector.cores) ||
        throw(DimensionMismatch("MPO and TT site counts differ"))
    operator.input_bits == vector.bits ||
        throw(ArgumentError("MPO and TT bit orders differ"))

    element_type = promote_type(
        eltype(operator.cores[1]),
        eltype(vector.cores[1]),
    )
    output_cores = Vector{Array{element_type, 3}}(undef, length(vector.cores))

    for site in eachindex(vector.cores)
        operator_core = operator.cores[site]
        vector_core = vector.cores[site]

        operator_rank_in, _, _, operator_rank_out = size(operator_core)
        vector_rank_in, _, vector_rank_out = size(vector_core)
        output_core = zeros(
            element_type,
            operator_rank_in * vector_rank_in,
            2,
            operator_rank_out * vector_rank_out,
        )

        @inbounds for operator_left in 1:operator_rank_in
            for output_index in 1:2, input_index in 1:2
                for operator_right in 1:operator_rank_out
                    for vector_left in 1:vector_rank_in
                        for vector_right in 1:vector_rank_out
                            left_index = (operator_left - 1) * vector_rank_in + vector_left
                            right_index = (operator_right - 1) * vector_rank_out + vector_right
                            output_core[left_index, output_index, right_index] +=
                                operator_core[operator_left, output_index, input_index, operator_right] *
                                vector_core[vector_left, input_index, vector_right]
                        end
                    end
                end
            end
        end

        output_cores[site] = output_core
    end

    result = TTVector(output_cores, operator.output_bits)
    return round ? round_mps(result; tol, maxrank) : result
end

stored_parameters(operator::MPO) = sum(length, operator.cores)
mpo_bytes(operator::MPO) =
    sum(sizeof(eltype(core)) * length(core) for core in operator.cores)

function _mpo_norm(operator::MPO)
    element_type = promote_type(eltype(operator.cores[1]), Float64)
    environment = ones(element_type, 1, 1)

    for core in operator.cores
        right_rank = size(core, 4)
        next_environment = zeros(element_type, right_rank, right_rank)

        for output_index in 1:2, input_index in 1:2
            slice = @view core[:, output_index, input_index, :]
            next_environment .+= adjoint(slice) * environment * slice
        end

        environment = next_environment
    end

    return sqrt(max(0.0, real(environment[1, 1])))
end

"""Round an MPO by orthogonalization followed by a right-to-left SVD."""
function round_mpo(
    operator::MPO;
    tol::Real = 1e-10,
    maxrank::Integer = typemax(Int),
)
    0 <= tol < 1 || throw(ArgumentError("tol must be in [0, 1)"))
    maxrank >= 1 || throw(ArgumentError("maxrank must be positive"))

    cores = [copy(core) for core in operator.cores]
    site_count = length(cores)
    site_count == 1 && return MPO(cores, operator.output_bits, operator.input_bits)

    for site in 1:site_count-1
        left_rank, _, _, right_rank = size(cores[site])
        factorization = qr(reshape(cores[site], 4 * left_rank, right_rank))
        rank = min(4 * left_rank, right_rank)

        q_factor = Matrix(factorization.Q[:, 1:rank])
        r_factor = Matrix(factorization.R)[1:rank, :]
        cores[site] = reshape(q_factor, left_rank, 2, 2, rank)

        next_right_rank = size(cores[site + 1], 4)
        cores[site + 1] = reshape(
            r_factor * reshape(cores[site + 1], right_rank, :),
            rank,
            2,
            2,
            next_right_rank,
        )
    end

    local_tolerance_squared = (tol * norm(cores[end]))^2 / (site_count - 1)

    for site in site_count:-1:2
        left_rank, _, _, right_rank = size(cores[site])
        factorization = svd(reshape(cores[site], left_rank, 4 * right_rank); full = false)
        rank, discarded_squared = _rank_for_tail(
            factorization.S,
            local_tolerance_squared,
            maxrank,
        )

        if discarded_squared > local_tolerance_squared * (1 + 1e-8)
            @warn "MPO rounding rank limit is active" maxrank
        end

        cores[site] = reshape(
            Matrix(factorization.Vt[1:rank, :]),
            rank,
            2,
            2,
            right_rank,
        )

        carry = factorization.U[:, 1:rank] * Diagonal(factorization.S[1:rank])
        previous_left_rank = size(cores[site - 1], 1)
        cores[site - 1] = reshape(
            reshape(cores[site - 1], :, left_rank) * carry,
            previous_left_rank,
            2,
            2,
            rank,
        )
    end

    return MPO(cores, operator.output_bits, operator.input_bits)
end

end
