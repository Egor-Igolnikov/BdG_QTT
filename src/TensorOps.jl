function _bdg_tt_scale(vector::Hankel.TTVector, coefficient::Number)
    element_type = promote_type(
        eltype(vector.cores[1]),
        typeof(coefficient * one(eltype(vector.cores[1]))),
    )
    cores = [element_type.(core) for core in vector.cores]
    cores[1] .*= coefficient
    return Hankel.TTVector(cores, vector.bits)
end

function _bdg_tt_add(
    left::Hankel.TTVector,
    right::Hankel.TTVector,
    left_coefficient::Number,
    right_coefficient::Number;
    tol::Real = 1e-10,
    maxrank::Int = 128,
)
    left.bits == right.bits || throw(ArgumentError("TT bit order mismatch"))
    length(left.cores) == length(right.cores) ||
        throw(DimensionMismatch("TT core count mismatch"))

    site_count = length(left.cores)
    element_type = promote_type(
        eltype(left.cores[1]),
        eltype(right.cores[1]),
        typeof(left_coefficient * one(eltype(left.cores[1]))),
        typeof(right_coefficient * one(eltype(right.cores[1]))),
    )

    if site_count == 1
        core = element_type.(
            left_coefficient .* left.cores[1] .+
            right_coefficient .* right.cores[1],
        )
        return Hankel.TTVector([core], left.bits)
    end

    left_cores = left.cores
    right_cores = right.cores
    result_cores = Vector{Array{element_type, 3}}(undef, site_count)

    left_rank = size(left_cores[1], 3)
    right_rank = size(right_cores[1], 3)
    first_core = zeros(element_type, 1, 2, left_rank + right_rank)
    first_core[:, :, 1:left_rank] .= left_coefficient .* left_cores[1]
    first_core[:, :, left_rank + 1:end] .= right_coefficient .* right_cores[1]
    result_cores[1] = first_core

    for site in 2:site_count-1
        left_core = left_cores[site]
        right_core = right_cores[site]

        left_rank_in, _, left_rank_out = size(left_core)
        right_rank_in, _, right_rank_out = size(right_core)

        core = zeros(
            element_type,
            left_rank_in + right_rank_in,
            2,
            left_rank_out + right_rank_out,
        )
        core[1:left_rank_in, :, 1:left_rank_out] .= left_core
        core[left_rank_in + 1:end, :, left_rank_out + 1:end] .= right_core
        result_cores[site] = core
    end

    result_cores[end] = cat(
        element_type.(left_cores[end]),
        element_type.(right_cores[end]);
        dims = 1,
    )

    result = Hankel.TTVector(result_cores, left.bits)
    return Hankel.round_mps(result; tol, maxrank)
end

function _bdg_tt_inner(left::Hankel.TTVector, right::Hankel.TTVector)
    left.bits == right.bits || throw(ArgumentError("TT bit order mismatch"))
    length(left.cores) == length(right.cores) ||
        throw(DimensionMismatch("TT core count mismatch"))

    element_type = promote_type(
        eltype(left.cores[1]),
        eltype(right.cores[1]),
    )
    environment = ones(element_type, 1, 1)

    for site in eachindex(left.cores)
        left_core = left.cores[site]
        right_core = right.cores[site]

        size(left_core, 2) == size(right_core, 2) ||
            throw(DimensionMismatch("TT physical dimensions differ"))

        next_environment = zeros(
            element_type,
            size(left_core, 3),
            size(right_core, 3),
        )

        for physical_index in axes(left_core, 2)
            left_slice = Matrix(@view left_core[:, physical_index, :])
            right_slice = Matrix(@view right_core[:, physical_index, :])
            next_environment .+=
                adjoint(left_slice) * environment * right_slice
        end

        environment = next_environment
    end

    return environment[1, 1]
end

_bdg_tt_norm(vector::Hankel.TTVector) =
    sqrt(max(real(_bdg_tt_inner(vector, vector)), 0.0))

_bdg_vector_to_tt(vector; tol::Real, maxrank::Int) =
    Hankel.vector_to_mps(vec(vector); tol, maxrank, bits = :msb)

function _bdg_diag_mpo(vector::Hankel.TTVector)
    site_count = length(vector.cores)
    element_type = eltype(vector.cores[1])
    cores = Vector{Array{element_type, 4}}(undef, site_count)

    for site in 1:site_count
        core = vector.cores[site]
        rank_in, physical_dimension, rank_out = size(core)
        physical_dimension == 2 ||
            throw(ArgumentError("Only binary TT cores are supported"))

        operator_core = zeros(element_type, rank_in, 2, 2, rank_out)
        operator_core[:, 1, 1, :] .= core[:, 1, :]
        operator_core[:, 2, 2, :] .= core[:, 2, :]
        cores[site] = operator_core
    end

    return Hankel.MPO(cores, :msb, :msb)
end

function _bdg_identity_mpo(dimension::Int)
    dimension >= 2 && ispow2(dimension) ||
        throw(ArgumentError("MPO dimension must be a power of two >= 2"))

    site_count = trailing_zeros(dimension)
    cores = Vector{Array{Float64, 4}}(undef, site_count)

    for site in 1:site_count
        core = zeros(Float64, 1, 2, 2, 1)
        core[1, 1, 1, 1] = 1.0
        core[1, 2, 2, 1] = 1.0
        cores[site] = core
    end

    return Hankel.MPO(cores, :msb, :msb)
end

function _bdg_reflection_mpo(axial_size::Int, radial_size::Int)
    axial_size >= 2 && ispow2(axial_size) ||
        throw(ArgumentError("Nz must be a power of two"))
    radial_size >= 2 && ispow2(radial_size) ||
        throw(ArgumentError("Nr must be a power of two"))

    axial_sites = trailing_zeros(axial_size)
    radial_sites = trailing_zeros(radial_size)
    cores = Vector{Array{Float64, 4}}(undef, axial_sites + radial_sites)

    for site in 1:axial_sites
        core = zeros(Float64, 1, 2, 2, 1)
        core[1, 1, 2, 1] = 1.0
        core[1, 2, 1, 1] = 1.0
        cores[site] = core
    end

    for site in 1:radial_sites
        core = zeros(Float64, 1, 2, 2, 1)
        core[1, 1, 1, 1] = 1.0
        core[1, 2, 2, 1] = 1.0
        cores[axial_sites + site] = core
    end

    return Hankel.MPO(cores, :msb, :msb)
end

function _bdg_kron_mpo(left::Hankel.MPO, right::Hankel.MPO)
    left.output_bits == :msb && left.input_bits == :msb ||
        throw(ArgumentError("The first MPO must use :msb bit ordering"))
    right.output_bits == :msb && right.input_bits == :msb ||
        throw(ArgumentError("The second MPO must use :msb bit ordering"))

    element_type = promote_type(
        eltype(left.cores[1]),
        eltype(right.cores[1]),
    )
    cores = Vector{Array{element_type, 4}}(
        undef,
        length(left.cores) + length(right.cores),
    )

    for site in eachindex(left.cores)
        cores[site] = element_type.(left.cores[site])
    end

    offset = length(left.cores)
    for site in eachindex(right.cores)
        cores[offset + site] = element_type.(right.cores[site])
    end

    return Hankel.MPO(cores, :msb, :msb)
end

const TT = Hankel.TTVector
const MPO = Hankel.MPO

"""Accuracy settings: `tol` and `rank` for TT vectors, `op_tol` and `op_rank` for MPOs."""
struct Accuracy
    tol::Float64
    rank::Int
    op_tol::Float64
    op_rank::Int
end

scale(vector::TT, coefficient) = _bdg_tt_scale(vector, coefficient)
inner(left::TT, right::TT) = _bdg_tt_inner(left, right)
tnorm(vector::TT) = Hankel._mps_norm(vector)

add(left::TT, right::TT, a::Number, b::Number, accuracy::Accuracy) =
    _bdg_tt_add(left, right, a, b; tol = accuracy.tol, maxrank = accuracy.rank)

unit(vector::TT) = scale(vector, inv(tnorm(vector)))

vec_tt(vector, accuracy::Accuracy) =
    Hankel.vector_to_mps(
        vector;
        tol = accuracy.op_tol,
        maxrank = accuracy.op_rank,
        bits = :msb,
    )

diag_tt(vector::TT) = _bdg_diag_mpo(vector)
identity_mpo(dimension) = _bdg_identity_mpo(dimension)
kron_mpo(left, right) = _bdg_kron_mpo(left, right)

apply(operator::MPO, vector::TT, accuracy::Accuracy) =
    Hankel.apply_mpo(
        operator,
        vector;
        tol = accuracy.tol,
        maxrank = accuracy.rank,
    )

hadamard(left::TT, right::TT, accuracy::Accuracy) =
    apply(diag_tt(left), right, accuracy)

conj_tt(vector::TT) = TT([conj.(core) for core in vector.cores], vector.bits)

function real_tt(vector::TT, accuracy::Accuracy)
    return add(vector, conj_tt(vector), 0.5, 0.5, accuracy)
end

function kron_tt(left::TT, right::TT)
    element_type = promote_type(
        eltype(left.cores[1]),
        eltype(right.cores[1]),
    )
    cores = vcat(
        [element_type.(core) for core in left.cores],
        [element_type.(core) for core in right.cores],
    )
    return TT(cores, :msb)
end

function mpo_scale(operator::MPO, coefficient::Number)
    element_type = promote_type(eltype(operator.cores[1]), typeof(coefficient))
    cores = [element_type.(core) for core in operator.cores]
    cores[1] .*= coefficient
    return MPO(cores, operator.output_bits, operator.input_bits)
end

function mpo_adjoint(operator::MPO)
    cores = [
        permutedims(conj.(core), (1, 3, 2, 4))
        for core in operator.cores
    ]
    return MPO(cores, operator.input_bits, operator.output_bits)
end

function mpo_add(
    left::MPO,
    right::MPO,
    left_coefficient::Number,
    right_coefficient::Number,
    accuracy::Accuracy,
)
    left.input_bits == right.input_bits && left.output_bits == right.output_bits ||
        throw(ArgumentError("MPO bit order mismatch"))
    length(left.cores) == length(right.cores) ||
        throw(DimensionMismatch("MPO core count mismatch"))

    site_count = length(left.cores)
    element_type = promote_type(
        eltype(left.cores[1]),
        eltype(right.cores[1]),
        typeof(left_coefficient),
        typeof(right_coefficient),
    )
    cores = Vector{Array{element_type, 4}}(undef, site_count)

    if site_count == 1
        core = element_type.(
            left_coefficient .* left.cores[1] .+
            right_coefficient .* right.cores[1],
        )
        return MPO([core], left.output_bits, left.input_bits)
    end

    cores[1] = cat(
        element_type.(left_coefficient .* left.cores[1]),
        element_type.(right_coefficient .* right.cores[1]);
        dims = 4,
    )

    for site in 2:site_count-1
        left_core = left.cores[site]
        right_core = right.cores[site]

        left_rank_in, _, _, left_rank_out = size(left_core)
        right_rank_in, _, _, right_rank_out = size(right_core)

        core = zeros(
            element_type,
            left_rank_in + right_rank_in,
            2,
            2,
            left_rank_out + right_rank_out,
        )
        core[1:left_rank_in, :, :, 1:left_rank_out] .= left_core
        core[left_rank_in + 1:end, :, :, left_rank_out + 1:end] .= right_core
        cores[site] = core
    end

    cores[end] = cat(
        element_type.(left.cores[end]),
        element_type.(right.cores[end]);
        dims = 1,
    )

    result = MPO(cores, left.output_bits, left.input_bits)
    return Hankel.round_mpo(
        result;
        tol = accuracy.op_tol,
        maxrank = accuracy.op_rank,
    )
end

function compose(left::MPO, right::MPO, accuracy::Accuracy)
    left.input_bits == right.output_bits ||
        throw(ArgumentError("MPO bit order mismatch"))
    length(left.cores) == length(right.cores) ||
        throw(DimensionMismatch("MPO core count mismatch"))

    site_count = length(left.cores)
    element_type = promote_type(
        eltype(left.cores[1]),
        eltype(right.cores[1]),
    )
    cores = Vector{Array{element_type, 4}}(undef, site_count)
    carry = ones(element_type, 1, 1)

    for site in 1:site_count
        left_core = left.cores[site]
        right_core = right.cores[site]

        left_rank_in, _, _, left_rank_out = size(left_core)
        right_rank_in, _, _, right_rank_out = size(right_core)
        carry_rank = size(carry, 1)

        product_core = zeros(
            element_type,
            carry_rank,
            2,
            2,
            right_rank_out * left_rank_out,
        )

        for output_index in 1:2, input_index in 1:2, middle_index in 1:2
            for carry_index in 1:carry_rank
                carry_matrix = reshape(
                    @view(carry[carry_index, :]),
                    right_rank_in,
                    left_rank_in,
                )
                product =
                    transpose(@view(right_core[:, middle_index, input_index, :])) *
                    carry_matrix *
                    @view(left_core[:, output_index, middle_index, :])

                product_core[carry_index, output_index, input_index, :] .+=
                    vec(product)
            end
        end

        if site == site_count
            cores[site] = reshape(product_core, carry_rank, 2, 2, 1)
            continue
        end

        factorization = svd(reshape(product_core, 4 * carry_rank, :); full = false)
        next_rank = min(length(factorization.S), accuracy.op_rank)
        discarded_norm = norm(factorization.S[next_rank + 1:end])

        if discarded_norm > accuracy.op_tol * norm(factorization.S)
            @warn "MPO product rank cap is active" rank = next_rank site
        end

        cores[site] = reshape(
            factorization.U[:, 1:next_rank],
            carry_rank,
            2,
            2,
            next_rank,
        )
        carry = Diagonal(factorization.S[1:next_rank]) *
                factorization.Vt[1:next_rank, :]
    end

    result = MPO(cores, left.output_bits, right.input_bits)
    return Hankel.round_mpo(
        result;
        tol = accuracy.op_tol,
        maxrank = accuracy.op_rank,
    )
end

function sampled_diag(function_value, radial_size, axial_size, accuracy::Accuracy)
    radial_values = [function_value(i, 1) for i in 1:radial_size]
    radial_tt = vec_tt(radial_values, accuracy)

    first_axial_vector = [j == 1 ? 1.0 : 0.0 for j in 1:axial_size]
    axial_tt = vec_tt(first_axial_vector, accuracy)
    diagonal_vector = kron_tt(axial_tt, radial_tt)

    for axial_index in 2:axial_size
        radial_values = [
            function_value(radial_index, axial_index)
            for radial_index in 1:radial_size
        ]
        radial_tt = vec_tt(radial_values, accuracy)

        axial_values = [
            index == axial_index ? 1.0 : 0.0
            for index in 1:axial_size
        ]
        axial_tt = vec_tt(axial_values, accuracy)

        slice = kron_tt(axial_tt, radial_tt)
        diagonal_vector = add(diagonal_vector, slice, 1, 1, accuracy)
    end

    return diag_tt(diagonal_vector)
end

function shift_mpo(dimension::Int, lag::Int)
    0 <= lag < dimension && ispow2(dimension) ||
        throw(ArgumentError("Invalid shift"))

    site_count = trailing_zeros(dimension)
    cores = Array{Float64, 4}[]

    for site in 1:site_count
        left_rank = site == 1 ? 1 : 2
        right_rank = site == site_count ? 1 : 2
        core = zeros(Float64, left_rank, 2, 2, right_rank)
        shift_bit = (lag >> (site_count - site)) & 1

        for carry_in in 0:right_rank-1, input_bit in 0:1
            total = input_bit + shift_bit + carry_in
            carry_out = total >> 1
            output_bit = total & 1

            if carry_out < left_rank
                core[carry_out + 1, output_bit + 1, input_bit + 1, carry_in + 1] = 1.0
            end
        end

        push!(cores, core)
    end

    return MPO(cores, :msb, :msb)
end
