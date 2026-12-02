function coefficients(order, element_type = Float64)
    values = ones(element_type, 20)

    for index in 1:19
        values[index + 1] =
            values[index] * element_type(4 * order^2 - (2 * index - 1)^2) /
            element_type(8 * index)
    end

    return values
end

function pq(argument, coefficients)
    inverse_square = inv(argument^2)
    p_value = zero(argument)
    q_value = zero(argument)

    for index in 9:-1:0
        sign = isodd(index) ? -1 : 1
        p_value = p_value * inverse_square + sign * coefficients[2 * index + 1]
        q_value = q_value * inverse_square + sign * coefficients[2 * index + 2]
    end

    return p_value, q_value / argument
end

function bigj(order, argument)
    term = (argument / 2)^order / factorial(order)
    value = term

    for index in 1:300
        term *= -argument^2 / (4 * index * (order + index))
        value += term
        abs(term) < eps(BigFloat) * max(abs(value), one(argument)) &&
            index > abs(argument) && break
    end

    return value
end

function stable_grid(dimension, order)
    order in (0, 1) || error("Implemented Bessel orders are m = 0 and m = 1")

    return setprecision(BigFloat, 160) do
        asymptotic_coefficients = coefficients(order, BigFloat)
        roots = Vector{BigFloat}(undef, dimension + 1)
        initial_roots = Hankel.bessel_zeros(min(dimension + 1, 12); nu = order)

        for index in 1:dimension+1
            phase = (
                BigFloat(index) + BigFloat(order) / 2 - BigFloat(1) / 4
            ) * BigFloat(pi)
            root = phase

            if phase < 32
                root = BigFloat(initial_roots[index])
                for _ in 1:5
                    value = bigj(order, root)
                    derivative = order * value / root - bigj(order + 1, root)
                    root -= value / derivative
                end
            else
                for _ in 1:5
                    p_value, q_value = pq(root, asymptotic_coefficients)
                    root = phase - atan(q_value / p_value)
                end
            end

            roots[index] = root
        end

        roots_high = Float64.(roots)
        roots_low = Float64.(roots .- BigFloat.(roots_high))
        weights = abs.(besselj.(order + 1, roots_high[1:dimension]))

        return (
            alpha = roots_high[1:dimension],
            alpha_lo = roots_low[1:dimension],
            b = weights,
            S = roots_high[end],
            S_lo = roots_low[end],
            m = order,
            coef = coefficients(order),
        )
    end
end

function dht_entry(grid, row_index, column_index)
    alpha_row = grid.alpha[row_index]
    alpha_column = grid.alpha[column_index]
    product = alpha_row * alpha_column
    product_low =
        fma(alpha_row, alpha_column, -product) +
        alpha_row * grid.alpha_lo[column_index] +
        grid.alpha_lo[row_index] * alpha_column

    scaled_argument = product / grid.S
    scaled_argument_low = (
        fma(-scaled_argument, grid.S, product) +
        product_low -
        scaled_argument * grid.S_lo
    ) / grid.S

    if scaled_argument < 32
        value = besselj(grid.m, scaled_argument + scaled_argument_low)
    else
        sine, cosine = sincos(scaled_argument)
        correction_sine, correction_cosine = sincos(
            scaled_argument_low - pi * (grid.m / 2 + 0.25),
        )
        p_value, q_value = pq(scaled_argument, grid.coef)
        value = sqrt(2 / (pi * scaled_argument)) * (
            (cosine * correction_cosine - sine * correction_sine) * p_value -
            (sine * correction_cosine + cosine * correction_sine) * q_value
        )
    end

    return 2 * value / (grid.S * grid.b[row_index] * grid.b[column_index])
end

function hankel_factor(
    site_count,
    order;
    tol = 1e-11,
    workspace = 2^20,
    verbose = false,
    kind = :K,
    maxrank = typemax(Int),
)
    dimension = 2^site_count
    grid = stable_grid(dimension, order)
    inverse_dct = kind == :K ? FFTW.plan_idct(zeros(dimension)) : nothing

    row_function = function (row_index)
        row = [dht_entry(grid, row_index, column) for column in 1:dimension]
        return kind == :K ? inverse_dct * row : row
    end

    kind in (:K, :T) || error("kind must be :K or :T")

    norm_bound =
        2 * dimension / (grid.S * minimum(grid.b)^2) * (1 + 1e-10)
    result = streamed_mpo(
        row_function,
        site_count;
        tol,
        workspace,
        verbose,
        norm_bound,
        maxrank,
    )

    return (; result..., grid, kind, m = order, tol)
end

function interpolation_basis(value, nodes, weights)
    differences = value .- nodes
    nearest = argmin(abs.(differences))

    if abs(differences[nearest]) < 4 * eps()
        basis = zeros(length(nodes))
        basis[nearest] = 1.0
        return basis
    end

    basis = weights ./ differences
    return basis ./ sum(basis)
end

function phase_mpo(site_count; order = 32, cosine = false)
    nodes = [(1 - cospi(index / (order - 1))) / 2 for index in 0:order-1]
    weights = [(-1.0)^index for index in 0:order-1]
    weights[1] /= 2
    weights[end] /= 2

    states = [(node, parity) for parity in 0:(cosine ? 1 : 0) for node in nodes]
    cores = Array{ComplexF64, 4}[]

    for site in 0:site_count-1
        left_states = site == 0 ? [(0.0, 0)] : states
        is_last_site = site == site_count - 1
        right_dimension = is_last_site ? 1 : length(states)
        core = zeros(ComplexF64, length(left_states), 2, 2, right_dimension)

        for (left_index, (state, parity)) in enumerate(left_states)
            for input_bit in 0:1, output_bit in 0:1
                shifted_state = (state + output_bit) / 2
                value = if cosine
                    (-1)^(parity * output_bit) *
                    cis(-pi * input_bit * shifted_state - 2pi * input_bit * 2.0^(-site - 3))
                else
                    cis(-2pi * input_bit * shifted_state)
                end

                if is_last_site
                    core[left_index, input_bit + 1, output_bit + 1, 1] = value
                else
                    offset = cosine ? input_bit * order : 0
                    core[
                        left_index,
                        input_bit + 1,
                        output_bit + 1,
                        offset + 1:offset + order,
                    ] .= value .* interpolation_basis(shifted_state, nodes, weights)
                end
            end
        end

        push!(cores, core)
    end

    cores[1] .*= sqrt((cosine ? 2 : 1) / 2^site_count)
    return MPO(cores, :msb, :lsb)
end

function real_mpo(operator::MPO)
    cores = operator.cores
    length(cores) == 1 &&
        return MPO([real.(cores[1])], operator.output_bits, operator.input_bits)

    real_cores = [cat(real.(cores[1]), imag.(cores[1]); dims = 4)]

    for core in cores[2:end-1]
        upper = cat(real.(core), imag.(core); dims = 4)
        lower = cat(-imag.(core), real.(core); dims = 4)
        push!(real_cores, cat(upper, lower; dims = 1))
    end

    push!(real_cores, cat(real.(cores[end]), -imag.(cores[end]); dims = 1))
    return MPO(real_cores, operator.output_bits, operator.input_bits)
end

qft_mpo(site_count; tol = 1e-11, order = 32) =
    round_left(phase_mpo(site_count; order), tol).A

function cosine_inverse(site_count; tol = 1e-13, order = 32)
    cosine_operator = real_mpo(phase_mpo(site_count; order, cosine = true))

    # The zero-frequency row of DCT-II has an additional factor 1/sqrt(2).
    corrected_cores = copy.(cosine_operator.cores)
    for core in corrected_cores
        core[:, 2, :, :] .= 0
    end

    accuracy = Accuracy(tol, typemax(Int), tol, typemax(Int))
    correction = MPO(corrected_cores, :msb, :lsb)
    cosine_operator = mpo_add(
        cosine_operator,
        correction,
        1.0,
        inv(sqrt(2.0)) - 1,
        accuracy,
    )

    # Transpose and reverse sites to preserve the MSB-output/LSB-input convention.
    cores = [
        permutedims(core, (4, 3, 2, 1))
        for core in reverse(cosine_operator.cores)
    ]
    return MPO(cores, :msb, :lsb)
end

function cosine_inverse_same(site_count; tol = 1e-13, workspace = 2^20)
    dimension = 2^site_count
    row_function = function (row_index)
        return [
            sqrt(2 / dimension) *
            (column == 1 ? inv(sqrt(2.0)) : 1.0) *
            cospi((row_index - 0.5) * (column - 1) / dimension)
            for column in 1:dimension
        ]
    end

    return streamed_mpo(
        row_function,
        site_count;
        tol,
        workspace,
        norm_bound = sqrt(dimension) * (1 + 1e-12),
    ).A
end

function sine_same(site_count; tol = 1e-13, workspace = 2^20)
    dimension = 2^site_count
    row_function = function (row_index)
        return [
            sqrt(2 / (dimension + 1)) * sinpi(row_index * column / (dimension + 1))
            for column in 1:dimension
        ]
    end

    return streamed_mpo(
        row_function,
        site_count;
        tol,
        workspace,
        norm_bound = sqrt(dimension) * (1 + 1e-12),
    ).A
end

function factored_apply(
    hankel_operator,
    cosine_operator,
    vector;
    tol = 1e-12,
    maxrank = 256,
)
    input = cosine_operator.input_bits == vector.bits ?
        vector :
        Hankel.reverse_sites(vector)
    transformed = Hankel.apply_mpo(
        cosine_operator,
        input;
        tol = tol / 2,
        maxrank,
    )
    return Hankel.apply_mpo(
        hankel_operator,
        transformed;
        tol = tol / 2,
        maxrank,
    )
end

function tt_entry(vector::TT, index::Int)
    site_count = length(vector.cores)
    1 <= index <= 2^site_count || throw(BoundsError())

    value = ones(eltype(vector.cores[1]), 1)
    for site in 1:site_count
        bit_position = vector.bits == :msb ? site_count - site : site - 1
        physical_index = 1 + (((index - 1) >> bit_position) & 1)
        value = transpose(@view vector.cores[site][:, physical_index, :]) * value
    end

    return value[1]
end

function mpo_entry(operator::MPO, row_index::Int, column_index::Int)
    site_count = length(operator.cores)
    value = ones(eltype(operator.cores[1]), 1)

    for site in 1:site_count
        output_position = operator.output_bits == :msb ? site_count - site : site - 1
        input_position = operator.input_bits == :msb ? site_count - site : site - 1
        output_index = 1 + (((row_index - 1) >> output_position) & 1)
        input_index = 1 + (((column_index - 1) >> input_position) & 1)

        operator_slice = @view operator.cores[site][:, output_index, input_index, :]
        value = transpose(operator_slice) * value
    end

    return value[1]
end

function gaussian_check(
    hankel_operator,
    cosine_operator,
    grid;
    R = 8.0,
    tol = 1e-12,
    rank = 256,
)
    radial_coordinate = R .* grid.alpha ./ grid.S
    radial_momentum = grid.alpha ./ R
    accuracy = Accuracy(tol, rank, tol, rank)

    input = vec_tt(
        R .* radial_coordinate .^ grid.m .* exp.(-radial_coordinate .^ 2) ./ grid.b,
        accuracy,
    )
    output = factored_apply(
        hankel_operator,
        cosine_operator,
        input;
        tol,
        maxrank = rank,
    )

    exact =
        radial_momentum .^ grid.m ./ (2.0^(grid.m + 1)) .*
        exp.(-radial_momentum .^ 2 ./ 4)
    weight = vec_tt(grid.b .* (R / grid.S), accuracy)
    weighted_output = hadamard(weight, output, accuracy)
    reference = vec_tt(exact, accuracy)
    relative_error = tnorm(add(weighted_output, reference, 1, -1, accuracy)) / tnorm(reference)

    return (;
        error = relative_error,
        value = weighted_output,
        exact = reference,
        k = radial_momentum,
        r = radial_coordinate,
        input,
        output,
    )
end
