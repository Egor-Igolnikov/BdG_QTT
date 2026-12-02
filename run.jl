using BdG_Project
using LinearAlgebra

function integer_argument(arguments, index, default)
    return length(arguments) >= index ? parse(Int, arguments[index]) : default
end

function float_setting(name, default)
    return parse(Float64, get(ENV, name, string(default)))
end

function integer_setting(name, default)
    return parse(Int, get(ENV, name, string(default)))
end

function main(arguments)
    BLAS.set_num_threads(integer_setting("BLAS_THREADS", 2))

    grid_size = integer_argument(arguments, 1, 16)
    parity_option = Symbol(length(arguments) >= 2 ? arguments[2] : "both")
    mode_count = integer_argument(arguments, 3, 4)

    parity_option in (:both, :even, :odd, :none) ||
        throw(ArgumentError("Parity must be both, even, odd or none"))

    model = setup(;
        nr = grid_size,
        nz = grid_size,
        g = float_setting("G", 5.0),
        gdd = float_setting("GDD", 2.0),
    )
    ground = ground_state(
        model;
        nsteps = integer_setting("GPE_STEPS", 300),
        refine_steps = integer_setting("REFINE_STEPS", 600),
    )
    bdg = build_bdg(model, ground)

    parities = parity_option == :both ? (:even, :odd) : (parity_option,)
    maxdim = integer_setting("MAXDIM", 112)
    restarts = integer_setting("RESTARTS", 4)

    for parity in parities
        result = diagonalize(
            bdg;
            nev = mode_count,
            parity,
            maxdim,
            restarts,
        )

        for mode in result.modes
            println(
                "omega=$(mode.omega), " *
                "LM residual=$(mode.residual), " *
                "BdG residual=$(mode.bdg_residual), " *
                "Bogoliubov norm=$(mode.bog_norm), " *
                "MPO error=$(mode.mpo_error)",
            )
        end

        println("Verified modes: $(length(result.verified)) / $mode_count")
        output_path = joinpath("results", "bdg_$(grid_size)_$(parity).jls")
        save_result(output_path, bdg, result)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
