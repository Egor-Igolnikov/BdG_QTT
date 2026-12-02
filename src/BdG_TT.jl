"""Build the BdG factors L, M and A = L*M as MPO operators."""
function build_bdg(model::TTModel, ground; ground_tol = 1e-6)
    ground.residual <= ground_tol ||
        error("The GPE ground state is not stationary: residual = $(ground.residual)")

    accuracy = model.c
    identity = identity_mpo(model.nr * model.nz)

    kinetic_operator = compose(
        mpo_adjoint(model.Tkin),
        compose(model.epsk, model.Tkin, accuracy),
        accuracy,
    )
    single_particle_hamiltonian = mpo_add(
        kinetic_operator,
        model.V,
        1,
        1,
        accuracy,
    )

    L = mpo_add(
        mpo_add(
            single_particle_hamiltonian,
            diag_tt(ground.fields.C),
            1,
            1,
            accuracy,
        ),
        identity,
        1,
        -ground.mu,
        accuracy,
    )

    X = mpo_scale(diag_tt(ground.fields.rho), model.g)
    if model.conv !== nothing
        density_operator = diag_tt(ground.fields.psi)
        dipolar_term = compose(
            density_operator,
            compose(model.conv, density_operator, accuracy),
            accuracy,
        )
        X = mpo_add(X, dipolar_term, 1, 1, accuracy)
    end

    L = mpo_add(L, mpo_adjoint(L), 0.5, 0.5, accuracy)
    X = mpo_add(X, mpo_adjoint(X), 0.5, 0.5, accuracy)

    M = mpo_add(L, X, 1, 2, accuracy)
    A = compose(L, M, accuracy)

    @printf(
        "Maximum MPO ranks: L=%d, X=%d, M=%d, LM=%d\n",
        maximum(Hankel.tt_ranks(L)),
        maximum(Hankel.tt_ranks(X)),
        maximum(Hankel.tt_ranks(M)),
        maximum(Hankel.tt_ranks(A)),
    )

    return (; m = model, ground, L, X, M, A)
end

function reference_L(bdg, vector::TT)
    model = bdg.m
    accuracy = model.c

    result = add(
        kinetic(model, vector),
        apply(model.V, vector, accuracy),
        1,
        1,
        accuracy,
    )
    result = add(
        result,
        hadamard(bdg.ground.fields.C, vector, accuracy),
        1,
        1,
        accuracy,
    )
    return add(result, vector, 1, -bdg.ground.mu, accuracy)
end

function reference_X(bdg, vector::TT)
    model = bdg.m
    accuracy = model.c
    fields = bdg.ground.fields

    result = scale(hadamard(fields.rho, vector, accuracy), model.g)
    if model.conv !== nothing
        weighted_vector = hadamard(fields.psi, vector, accuracy)
        dipolar_vector = apply(model.conv, weighted_vector, accuracy)
        dipolar_vector = hadamard(fields.psi, dipolar_vector, accuracy)
        result = add(result, dipolar_vector, 1, 1, accuracy)
    end

    return result
end

reference_M(bdg, vector) =
    add(reference_L(bdg, vector), reference_X(bdg, vector), 1, 2, bdg.m.c)

reference_A(bdg, vector) = reference_L(bdg, reference_M(bdg, vector))

function orthogonalize(bdg, vector, basis, parity; drop_tol = 1e-9)
    model = bdg.m
    accuracy = model.c
    vector = project(model, vector, parity)

    if parity != :odd
        ground_component = inner(bdg.ground.x, vector)
        vector = add(vector, bdg.ground.x, 1, -ground_component, accuracy)
    end

    initial_norm = tnorm(vector)
    initial_norm <= drop_tol && return nothing

    for _ in 1:2
        for basis_vector in basis
            projection = inner(basis_vector, vector)
            vector = add(vector, basis_vector, 1, -projection, accuracy)
        end
    end

    final_norm = tnorm(vector)
    final_norm <= drop_tol * max(initial_norm, 1.0) && return nothing
    return unit(vector)
end

function product_basis(bdg, parity, capacity)
    model = bdg.m
    accuracy = model.c

    radial_count = min(model.nr, max(4, ceil(Int, sqrt(2 * capacity))))
    axial_count = min(model.nz, max(4, ceil(Int, sqrt(4 * capacity))))

    radial_argument = model.omega_r .* model.r .^ 2
    axial_argument = sqrt(model.omega_z) .* (model.z .- model.L / 2)

    radial_functions = Vector{Vector{Float64}}()
    axial_functions = Vector{Vector{Float64}}()

    push!(
        radial_functions,
        sqrt.(2pi * model.dz .* model.wr) .* exp.(-radial_argument ./ 2),
    )
    if radial_count > 1
        push!(radial_functions, (1 .- radial_argument) .* radial_functions[1])
    end

    for order in 1:radial_count-2
        next_function = (
            (2 * order + 1 .- radial_argument) .* radial_functions[order + 1] .-
            order .* radial_functions[order]
        ) ./ (order + 1)
        push!(radial_functions, next_function)
    end

    push!(axial_functions, exp.(-(axial_argument .^ 2) ./ 2))
    if axial_count > 1
        push!(axial_functions, sqrt(2.0) .* axial_argument .* axial_functions[1])
    end

    for order in 1:axial_count-2
        next_function =
            sqrt(2 / (order + 1)) .* axial_argument .* axial_functions[order + 1] .-
            sqrt(order / (order + 1)) .* axial_functions[order]
        push!(axial_functions, next_function)
    end

    radial_basis = [unit(vec_tt(values, accuracy)) for values in radial_functions]
    axial_basis = [unit(vec_tt(values, accuracy)) for values in axial_functions]

    basis_labels = [
        (
            2 * (radial_index - 1) * model.omega_r +
            (axial_index - 1) * model.omega_z,
            radial_index,
            axial_index,
        )
        for radial_index in 1:radial_count
        for axial_index in 1:axial_count
        if parity == :none || (isodd(axial_index) == (parity == :even))
    ]
    sort!(basis_labels; by = first)

    return basis_labels, radial_basis, axial_basis
end

function delta_tt(dimension::Int, index::Int)
    dimension >= 2 && ispow2(dimension) ||
        throw(ArgumentError("Dimension must be a power of two >= 2"))
    1 <= index <= dimension || throw(BoundsError())

    site_count = trailing_zeros(dimension)
    cores = Array{Float64, 3}[]

    for site in 1:site_count
        core = zeros(Float64, 1, 2, 1)
        bit_position = site_count - site
        bit = ((index - 1) >> bit_position) & 1
        core[1, bit + 1, 1] = 1.0
        push!(cores, core)
    end

    return TT(cores, :msb)
end

function combine(basis, coefficients, accuracy::Accuracy)
    result = scale(basis[1], coefficients[1])

    for index in 2:length(basis)
        if abs(coefficients[index]) > 0
            result = add(result, basis[index], 1, coefficients[index], accuracy)
        end
    end

    return result
end

function check_mode(bdg, vector::TT, eigenvalue, parity)
    model = bdg.m
    accuracy = model.c

    M_vector = reference_M(bdg, vector)
    A_vector = reference_L(bdg, M_vector)
    mpo_vector = apply(bdg.A, vector, accuracy)

    lm_residual = tnorm(add(A_vector, vector, 1, -eigenvalue, accuracy)) / tnorm(vector)
    mpo_error = tnorm(add(mpo_vector, A_vector, 1, -1, accuracy)) / max(tnorm(A_vector), 1.0)

    omega = sqrt(complex(eigenvalue))
    if abs(omega) <= eps()
        return (
            omega = omega,
            lambda = eigenvalue,
            residual = lm_residual,
            mpo_error = mpo_error,
            parity = parity,
            f = vector,
            u = nothing,
            v = nothing,
            bog_norm = 0.0,
            bdg_residual = Inf,
        )
    end

    # For positive frequency: u = (f + M*f/omega)/2 and v = (f - M*f/omega)/2.
    h_vector = scale(M_vector, inv(omega))
    u = add(vector, h_vector, 0.5, 0.5, accuracy)
    v = add(vector, h_vector, 0.5, -0.5, accuracy)
    bog_norm = real(inner(u, u) - inner(v, v))

    if abs(imag(omega)) < 1e-8 && bog_norm > 1e-12
        normalization = inv(sqrt(bog_norm))
        vector = scale(vector, normalization)
        u = scale(u, normalization)
        v = scale(v, normalization)
    end

    sum_uv = add(u, v, 1, 1, accuracy)
    interaction_vector = reference_X(bdg, sum_uv)

    u_residual = add(
        add(reference_L(bdg, u), interaction_vector, 1, 1, accuracy),
        u,
        1,
        -omega,
        accuracy,
    )
    v_residual = add(
        add(reference_L(bdg, v), interaction_vector, -1, -1, accuracy),
        v,
        1,
        -omega,
        accuracy,
    )

    bdg_residual =
        hypot(tnorm(u_residual), tnorm(v_residual)) /
        max(hypot(tnorm(u), tnorm(v)), eps())

    return (
        omega = omega,
        lambda = eigenvalue,
        residual = lm_residual,
        mpo_error = mpo_error,
        parity = parity,
        f = vector,
        u = u,
        v = v,
        bog_norm = real(inner(u, u) - inner(v, v)),
        bdg_residual = bdg_residual,
    )
end

"""Compute low-lying BdG modes in a selected parity sector using a restarted TT-Ritz method."""
function diagonalize(
    bdg;
    nev = 4,
    parity = :odd,
    initial_dim = 16,
    maxdim = 112,
    residual_tol = 1e-5,
    restarts = 4,
)
    parity in (:odd, :even, :none) ||
        throw(ArgumentError("Choose parity = :odd, :even or :none"))
    nev >= 1 || throw(ArgumentError("nev must be positive"))
    initial_dim >= 1 || throw(ArgumentError("initial_dim must be positive"))
    maxdim >= 2 || throw(ArgumentError("maxdim must be at least 2"))
    restarts >= 0 || throw(ArgumentError("restarts must be nonnegative"))
    residual_tol > 0 || throw(ArgumentError("residual_tol must be positive"))

    model = bdg.m
    accuracy = model.c
    physical_dimension = model.nr * model.nz
    sector_dimension = parity == :none ?
        physical_dimension :
        physical_dimension ÷ 2
    ground_state_removed = parity == :odd ? 0 : 1
    available_dimension = sector_dimension - ground_state_removed

    capacity = min(maxdim, available_dimension - 1)
    capacity >= nev + 1 || throw(ArgumentError("Grid or Ritz subspace is too small for nev"))

    basis_labels, radial_basis, axial_basis = product_basis(bdg, parity, capacity)
    basis = TT[]
    operator_images = TT[]
    next_product_index = 1
    next_coordinate_index = 1
    history = NamedTuple[]

    function append_basis_vector!(candidate)
        length(basis) >= capacity && return false

        orthogonal_vector = orthogonalize(bdg, candidate, basis, parity)
        orthogonal_vector === nothing && return false

        push!(basis, orthogonal_vector)
        push!(operator_images, apply(bdg.A, orthogonal_vector, accuracy))
        return true
    end

    function add_product_basis_vector!()
        for pair_index in next_product_index:length(basis_labels)
            next_product_index = pair_index + 1
            _, radial_index, axial_index = basis_labels[pair_index]
            candidate = kron_tt(axial_basis[axial_index], radial_basis[radial_index])

            append_basis_vector!(candidate) && return true
        end

        for coordinate_index in next_coordinate_index:physical_dimension
            next_coordinate_index = coordinate_index + 1
            radial_index = mod(coordinate_index - 1, model.nr) + 1
            axial_index = (coordinate_index - 1) ÷ model.nr + 1

            candidate = kron_tt(
                delta_tt(model.nz, axial_index),
                delta_tt(model.nr, radial_index),
            )
            append_basis_vector!(candidate) && return true
        end

        return false
    end

    initial_basis_size = min(capacity, max(initial_dim, nev + 2))
    for _ in 1:initial_basis_size
        length(basis) >= initial_basis_size && break
        add_product_basis_vector!() || break
    end

    preconditioner = kinetic_filter(
        model,
        energy -> 1 / (energy + max(model.omega_r, model.omega_z, 1.0))^2,
    )

    modes = NamedTuple[]
    restart_count = 0
    max_iterations = (restarts + 1) * (capacity + 1)

    for iteration in 1:max_iterations
        basis_size = length(basis)
        basis_size >= nev || error("Too few independent Ritz basis vectors")

        projected_operator = ComplexF64[
            inner(basis[row], operator_images[column])
            for row in 1:basis_size, column in 1:basis_size
        ]
        gram_matrix = ComplexF64[
            inner(basis[row], basis[column])
            for row in 1:basis_size, column in 1:basis_size
        ]

        orthogonality_defect = norm(gram_matrix - I)
        if orthogonality_defect > 1e-5
            @warn "TT Ritz basis has lost orthogonality" defect = orthogonality_defect
        end

        decomposition = eigen(projected_operator, gram_matrix)
        eigenvalue_order = sortperm(decomposition.values; by = abs)

        modes = NamedTuple[]
        residual_vectors = TT[]

        for eigenvalue_index in eigenvalue_order[1:nev]
            eigenvalue = decomposition.values[eigenvalue_index]
            coefficients = decomposition.vectors[:, eigenvalue_index]
            vector = unit(combine(basis, coefficients, accuracy))
            mode = check_mode(bdg, vector, eigenvalue, parity)
            push!(modes, mode)

            needs_refinement =
                mode.residual > residual_tol ||
                mode.bdg_residual > residual_tol ||
                mode.mpo_error > 1e-7

            if needs_refinement
                residual = add(
                    reference_A(bdg, vector),
                    vector,
                    1,
                    -eigenvalue,
                    accuracy,
                )
                push!(residual_vectors, spectral_apply(model, preconditioner, residual))
            end
        end

        maximum_lm_residual = maximum(mode.residual for mode in modes)
        maximum_bdg_residual = maximum(mode.bdg_residual for mode in modes)
        push!(
            history,
            (
                iteration = iteration,
                restart = restart_count,
                dim = basis_size,
                lm = maximum_lm_residual,
                bdg = maximum_bdg_residual,
            ),
        )
        @printf(
            "Ritz iteration=%d restart=%d dim=%d max LM residual=%.3e max BdG residual=%.3e\n",
            iteration,
            restart_count,
            basis_size,
            maximum_lm_residual,
            maximum_bdg_residual,
        )

        isempty(residual_vectors) && break

        if basis_size >= capacity
            restart_count >= restarts && break

            retained_count = min(
                basis_size,
                max(nev, min(nev + 6, capacity ÷ 2)),
            )
            retained_vectors = [
                unit(combine(basis, decomposition.vectors[:, index], accuracy))
                for index in eigenvalue_order[1:retained_count]
            ]

            empty!(basis)
            empty!(operator_images)
            restart_count += 1

            for retained_vector in retained_vectors
                append_basis_vector!(retained_vector)
            end
        end

        previous_basis_size = length(basis)

        for residual_vector in residual_vectors
            append_basis_vector!(residual_vector)
        end

        for _ in 1:2
            add_product_basis_vector!() || break
        end

        length(basis) == previous_basis_size && break
    end

    verified_modes = [
        mode for mode in modes
        if mode.residual <= residual_tol &&
           mode.bdg_residual <= residual_tol &&
           mode.mpo_error <= 1e-7
    ]

    if length(verified_modes) < nev
        @warn "Some requested eigenpairs did not pass the residual checks" verified = length(verified_modes) nev = nev
    end

    return (;
        modes = modes,
        verified = verified_modes,
        basis_dim = length(basis),
        parity,
        history,
    )
end

"""Save the grid, ground state, operators and BdG result to a `.jls` file."""
function save_result(path, bdg, result)
    mkpath(dirname(abspath(path)))

    data = (
        grid = (
            r = bdg.m.r,
            z = bdg.m.z,
            wr = bdg.m.wr,
            dz = bdg.m.dz,
        ),
        ground = bdg.ground,
        operators = (
            L = bdg.L,
            X = bdg.X,
            M = bdg.M,
            A = bdg.A,
            Isw = bdg.m.Isw,
            K = bdg.m.radial_K,
            Cinv = bdg.m.radial_Cinv,
            T = bdg.m.radial_T,
        ),
        result = result,
    )

    serialize(path, data)
    return path
end
