struct TTModel
    nr::Int
    nz::Int
    R::Float64
    L::Float64
    r::Vector{Float64}
    z::Vector{Float64}
    kr::Vector{Float64}
    kz::Vector{Float64}
    wr::Vector{Float64}
    dz::Float64
    g::Float64
    gdd::Float64
    omega_r::Float64
    omega_z::Float64
    c::Accuracy
    Tkin::MPO
    epsk::MPO
    V::MPO
    Sw::MPO
    Isw::MPO
    conv::Union{Nothing, MPO}
    reflect::MPO
    radial_K::MPO
    radial_Cinv::MPO
    radial_T::MPO
    hankel_bound::Float64
    polar_defect::Float64
end

function cutoff(argument)
    if abs(argument) < 0.1
        square = argument^2
        return square * (
            1 / 10 + square * (-1 / 280 + square * (1 / 15120 - square / 1330560))
        )
    end

    return 1 + 3 * (argument * cos(argument) - sin(argument)) / argument^3
end

function convolution_mpo(radial_size, axial_size, radial_momentum, R, dz, gdd, radial_transform, accuracy)
    fft_size = nextpow(2, 4 * (axial_size + 1))
    axial_momentum = [
        2pi * (index <= fft_size ÷ 2 ? index : index - fft_size) /
        (fft_size * dz)
        for index in 0:fft_size-1
    ]

    convolution = nothing

    for lag in 0:axial_size-1
        coefficients = [
            sum(
                gdd * (3 * momentum^2 / (radial_k^2 + momentum^2) - 1) *
                cutoff(R * hypot(radial_k, momentum)) *
                cos(2pi * (fft_index - 1) * lag / fft_size)
                for (fft_index, momentum) in enumerate(axial_momentum)
            ) / fft_size
            for radial_k in radial_momentum
        ]

        shift = shift_mpo(axial_size, lag)
        if lag > 0
            shift = mpo_add(shift, mpo_adjoint(shift), 1, 1, accuracy)
        end

        radial_diagonal = diag_tt(vec_tt(coefficients, accuracy))
        term = kron_mpo(shift, radial_diagonal)
        convolution = convolution === nothing ?
            term :
            mpo_add(convolution, term, 1, 1, accuracy)
    end

    radial_map = kron_mpo(identity_mpo(axial_size), radial_transform)
    return compose(
        mpo_adjoint(radial_map),
        compose(convolution, radial_map, accuracy),
        accuracy,
    )
end

"""Construct the cylindrical GPE operators in QTT form."""
function setup(;
    nr = 16,
    nz = 16,
    R = 2.0,
    L = 2.0,
    g = 5.0,
    gdd = 2.0,
    omega_r = 9.0,
    omega_z = 12.0,
    accuracy = Accuracy(1e-12, 128, 1e-12, 256),
    hankel_tol = 1e-13,
    workspace = 2^20,
    verbose = true,
)
    ispow2(nr) && ispow2(nz) && nr >= 2 && nz >= 2 ||
        throw(ArgumentError("nr and nz must be powers of two >= 2"))

    axial_site_count = trailing_zeros(nz)
    radial_site_count = trailing_zeros(nr)

    hankel = hankel_factor(
        radial_site_count,
        0;
        tol = hankel_tol,
        workspace,
        verbose,
    )
    hankel_grid = hankel.grid

    radial_cosine_inverse = cosine_inverse_same(
        radial_site_count;
        tol = hankel_tol,
        workspace,
    )
    radial_transform = compose(hankel.A, radial_cosine_inverse, accuracy)
    radial_transform = mpo_add(
        radial_transform,
        mpo_adjoint(radial_transform),
        0.5,
        0.5,
        accuracy,
    )

    radial_identity = identity_mpo(nr)
    polar_defect = Inf

    for _ in 1:4
        transform_square = compose(radial_transform, radial_transform, accuracy)
        polar_defect =
            Hankel._mpo_norm(mpo_add(transform_square, radial_identity, 1, -1, accuracy)) /
            sqrt(nr)

        polar_defect <= max(1e-11, 10 * accuracy.op_tol) && break
        correction = compose(radial_transform, transform_square, accuracy)
        radial_transform = mpo_add(radial_transform, correction, 1.5, -0.5, accuracy)
    end

    polar_defect =
        Hankel._mpo_norm(
            mpo_add(
                compose(mpo_adjoint(radial_transform), radial_transform, accuracy),
                radial_identity,
                1,
                -1,
                accuracy,
            ),
        ) / sqrt(nr)

    polar_defect <= max(1e-8, 100 * accuracy.op_tol) ||
        error("Hankel polar iteration did not converge: $polar_defect")

    if verbose
        println(
            "Hankel K ranks: $(hankel.ranks); " *
            "C inverse ranks: $(Hankel.tt_ranks(radial_cosine_inverse)); " *
            "polar defect: $polar_defect",
        )
    end

    r = R .* hankel_grid.alpha ./ hankel_grid.S
    kr = hankel_grid.alpha ./ R
    wr = 2 * R^2 / hankel_grid.S^2 ./ hankel_grid.b .^ 2

    dz = L / (nz + 1)
    z = collect(1:nz) .* dz
    kz = pi .* collect(1:nz) ./ L

    axial_sine = sine_same(axial_site_count; tol = hankel_tol, workspace)
    axial_identity = identity_mpo(nz)
    kinetic_transform = kron_mpo(axial_sine, radial_transform)

    function sum_of_diagonals(radial_values, axial_values)
        radial_part = kron_mpo(
            axial_identity,
            diag_tt(vec_tt(radial_values, accuracy)),
        )
        axial_part = kron_mpo(
            diag_tt(vec_tt(axial_values, accuracy)),
            radial_identity,
        )
        return mpo_add(radial_part, axial_part, 1, 1, accuracy)
    end

    kinetic_energy = sum_of_diagonals(kr .^ 2 ./ 2, kz .^ 2 ./ 2)
    potential = sum_of_diagonals(
        omega_r^2 .* r .^ 2 ./ 2,
        omega_z^2 .* (z .- L / 2) .^ 2 ./ 2,
    )

    weight = sqrt.(2pi * dz .* wr)
    weight_operator = kron_mpo(
        axial_identity,
        diag_tt(vec_tt(weight, accuracy)),
    )
    inverse_weight_operator = kron_mpo(
        axial_identity,
        diag_tt(vec_tt(inv.(weight), accuracy)),
    )

    convolution = gdd == 0 ?
        nothing :
        convolution_mpo(nr, nz, kr, R, dz, gdd, radial_transform, accuracy)
    reflection = _bdg_reflection_mpo(nz, nr)

    return TTModel(
        nr,
        nz,
        R,
        L,
        r,
        z,
        kr,
        kz,
        wr,
        dz,
        g,
        gdd,
        omega_r,
        omega_z,
        accuracy,
        kinetic_transform,
        kinetic_energy,
        potential,
        weight_operator,
        inverse_weight_operator,
        convolution,
        reflection,
        hankel.A,
        radial_cosine_inverse,
        radial_transform,
        hankel.relative_bound,
        polar_defect,
    )
end

function project(model::TTModel, vector::TT, parity)
    parity == :none && return vector
    parity in (:even, :odd) || throw(ArgumentError("Invalid parity"))

    sign = parity == :even ? 1 : -1
    reflected = apply(model.reflect, vector, model.c)
    return add(vector, reflected, 0.5, sign * 0.5, model.c)
end

function kinetic(model::TTModel, vector::TT)
    transformed = apply(model.Tkin, vector, model.c)
    weighted = apply(model.epsk, transformed, model.c)
    return apply(mpo_adjoint(model.Tkin), weighted, model.c)
end

function interaction(model::TTModel, vector::TT)
    accuracy = model.c
    psi = apply(model.Isw, vector, accuracy)
    density = hadamard(conj_tt(psi), psi, accuracy)

    dipolar_potential = model.conv === nothing ?
        scale(density, 0.0) :
        apply(
            model.Isw,
            apply(model.conv, apply(model.Sw, density, accuracy), accuracy),
            accuracy,
        )
    contact_potential = add(density, dipolar_potential, model.g, 1, accuracy)

    return (
        psi = psi,
        rho = density,
        phi = dipolar_potential,
        C = contact_potential,
    )
end

function gp_action(model::TTModel, vector::TT)
    accuracy = model.c
    fields = interaction(model, vector)
    linear_part = add(
        kinetic(model, vector),
        apply(model.V, vector, accuracy),
        1,
        1,
        accuracy,
    )
    nonlinear_part = hadamard(fields.C, vector, accuracy)
    hamiltonian_vector = add(linear_part, nonlinear_part, 1, 1, accuracy)

    chemical_potential = real(inner(vector, hamiltonian_vector) / inner(vector, vector))
    energy = real(inner(vector, linear_part) + inner(vector, nonlinear_part) / 2)
    residual_vector = add(hamiltonian_vector, vector, 1, -chemical_potential, accuracy)

    return (
        fields = fields,
        hamiltonian_vector = hamiltonian_vector,
        mu = chemical_potential,
        E = energy,
        residual_vector = residual_vector,
        residual = tnorm(residual_vector),
    )
end

function kinetic_filter(model::TTModel, function_value)
    return sampled_diag(
        (radial_index, axial_index) ->
            function_value((model.kr[radial_index]^2 + model.kz[axial_index]^2) / 2),
        model.nr,
        model.nz,
        model.c,
    )
end

function spectral_apply(model::TTModel, diagonal_operator::MPO, vector::TT)
    transformed = apply(model.Tkin, vector, model.c)
    weighted = apply(diagonal_operator, transformed, model.c)
    return apply(mpo_adjoint(model.Tkin), weighted, model.c)
end

function local_rhs(model::TTModel, vector::TT)
    fields = interaction(model, vector)
    potential_part = apply(model.V, vector, model.c)
    nonlinear_part = hadamard(fields.C, vector, model.c)
    return add(potential_part, nonlinear_part, -1, -1, model.c)
end

function split_step(model::TTModel, vector::TT, kinetic_step::MPO, dt)
    accuracy = model.c
    half_step = spectral_apply(model, kinetic_step, vector)

    k1 = local_rhs(model, half_step)
    k2 = local_rhs(model, add(half_step, k1, 1, dt / 2, accuracy))
    k3 = local_rhs(model, add(half_step, k2, 1, dt / 2, accuracy))
    k4 = local_rhs(model, add(half_step, k3, 1, dt, accuracy))

    weighted_sum = add(
        add(k1, k2, 1, 2, accuracy),
        add(k3, k4, 2, 1, accuracy),
        1,
        1,
        accuracy,
    )
    updated = add(half_step, weighted_sum, 1, dt / 6, accuracy)
    return unit(project(model, spectral_apply(model, kinetic_step, updated), :even))
end

"""Find a normalized stationary GPE state by imaginary-time evolution and refinement."""
function ground_state(
    model::TTModel;
    dt = 3e-4,
    nsteps = 300,
    refine_steps = 400,
    ground_tol = 1e-8,
    log_every = 50,
)
    accuracy = model.c

    axial_initial = exp.(-0.5 .* ((model.z .- model.L / 2) ./ 0.40) .^ 2)
    radial_initial =
        sqrt.(2pi * model.dz .* model.wr) .* exp.(-0.5 .* (model.r ./ 0.55) .^ 2)
    vector = unit(kron_tt(vec_tt(axial_initial, accuracy), vec_tt(radial_initial, accuracy)))

    kinetic_step = kinetic_filter(
        model,
        energy -> (1 - dt * energy / 4) / (1 + dt * energy / 4),
    )
    history = NamedTuple[]

    for iteration in 1:nsteps
        vector = split_step(model, vector, kinetic_step, dt)

        if iteration % log_every == 0 || iteration == nsteps
            state = gp_action(model, vector)
            push!(
                history,
                (
                    step = iteration,
                    E = state.E,
                    residual = state.residual,
                    rank = maximum(Hankel.tt_ranks(vector)),
                ),
            )
            @printf(
                "GPE CN/RK4 %d E=%.12g residual=%.3e\n",
                iteration,
                state.E,
                state.residual,
            )
        end
    end

    preconditioner = kinetic_filter(
        model,
        energy -> 1 / (energy + max(model.omega_r, model.omega_z, 1.0)),
    )
    state = gp_action(model, vector)
    step_size = 1.0

    for iteration in 1:refine_steps
        state.residual <= ground_tol && break

        direction = spectral_apply(model, preconditioner, state.residual_vector)
        direction = add(
            direction,
            vector,
            1,
            -real(inner(vector, direction)),
            accuracy,
        )
        descent = real(inner(state.residual_vector, direction))
        descent > 0 || break

        accepted = false
        trial_step = min(step_size * 1.5, 4.0)

        for _ in 1:24
            candidate = unit(project(model, add(vector, direction, 1, -trial_step, accuracy), :even))
            candidate_state = gp_action(model, candidate)
            energy_decreased = candidate_state.E <= state.E - 1e-4 * trial_step * descent
            residual_decreased =
                candidate_state.E <= state.E + 20 * eps(Float64) * max(1, abs(state.E)) &&
                candidate_state.residual < state.residual

            if energy_decreased || residual_decreased
                vector = candidate
                state = candidate_state
                step_size = trial_step
                accepted = true
                break
            end

            trial_step /= 2
        end

        accepted || break

        if iteration % log_every == 0 || state.residual <= ground_tol
            push!(
                history,
                (
                    step = nsteps + iteration,
                    E = state.E,
                    residual = state.residual,
                    rank = maximum(Hankel.tt_ranks(vector)),
                ),
            )
            @printf(
                "GPE refinement %d E=%.12g residual=%.3e\n",
                iteration,
                state.E,
                state.residual,
            )
        end
    end

    @printf(
        "Ground E=%.12g mu=%.12g residual=%.3e\n",
        state.E,
        state.mu,
        state.residual,
    )
    if state.residual > ground_tol
        @warn "Ground-state residual is above the requested tolerance" residual = state.residual ground_tol = ground_tol
    end

    return (
        x = vector,
        mu = state.mu,
        E = state.E,
        residual = state.residual,
        fields = state.fields,
        history = history,
    )
end
