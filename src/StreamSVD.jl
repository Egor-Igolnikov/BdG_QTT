function prefix_slice(cores, prefix::Int)
    prefix_tensor = ones(eltype(cores[1]), 1, 1)
    site_count = length(cores)

    for site in 1:site_count
        core = cores[site]
        input_bit = 1 + ((prefix >> (site_count - site)) & 1)
        next_tensor = zeros(eltype(core), size(core, 4), 2 * size(prefix_tensor, 2))

        for output_bit in 1:2
            next_tensor[:, output_bit:2:end] .=
                transpose(@view core[:, input_bit, output_bit, :]) * prefix_tensor
        end

        prefix_tensor = next_tensor
    end

    return prefix_tensor
end

function suffix_slab(row_function, cores, site_count, site, suffix_indices, element_type)
    prefix_count = 2^site
    suffix_count = 2^(site_count - site)
    left_rank = isempty(cores) ? 1 : size(cores[end], 4)
    slab = zeros(
        element_type,
        left_rank,
        2,
        2,
        suffix_count,
        length(suffix_indices),
    )

    for prefix in 0:prefix_count-1
        input_bit = 1 + (prefix & 1)
        prefix_tensor = isempty(cores) ?
            ones(element_type, 1, 1) :
            prefix_slice(cores, prefix >> 1)

        for (slice_index, suffix_index) in enumerate(suffix_indices)
            row = row_function(prefix * suffix_count + suffix_index + 1)
            length(row) == 2^site_count || error("Incorrect row length")
            row_matrix = reshape(row, suffix_count, prefix_count)

            for output_bit in 1:2
                block = Matrix(@view row_matrix[:, output_bit:2:prefix_count])
                @views slab[:, input_bit, output_bit, :, slice_index] .+=
                    conj(prefix_tensor) * transpose(block)
            end
        end
    end

    return reshape(slab, 4 * left_rank, :)
end

"""Build an MPO from streamed matrix rows without storing the full matrix."""
function streamed_mpo(
    row_function,
    site_count::Int;
    tol = 1e-11,
    maxrank = typemax(Int),
    norm_bound = Inf,
    workspace = 2^20,
    T = Float64,
    verbose = false,
)
    site_count >= 1 && 0 <= tol < 1 && maxrank >= 1 ||
        throw(ArgumentError("Invalid TT-SVD parameters"))

    cores = Array{T, 4}[]
    discarded_squared = 0.0
    matrix_norm = NaN
    left_rank = 1

    for site in 1:site_count
        suffix_count = 2^(site_count - site)
        unfolding_rows = 4 * left_rank

        if site == site_count
            final_slab = suffix_slab(row_function, cores, site_count, site, 0:0, T)
            push!(cores, reshape(final_slab, left_rank, 2, 2, 1))
            isnan(matrix_norm) && (matrix_norm = norm(final_slab))
            break
        end

        if unfolding_rows <= 64 &&
           unfolding_rows <= suffix_count^2 &&
           unfolding_rows <= maxrank &&
           isfinite(norm_bound)
            suffix_indices = 0:min(suffix_count - 1, max(0, cld(unfolding_rows, suffix_count) - 1))
            sample = suffix_slab(
                row_function,
                cores,
                site_count,
                site,
                suffix_indices,
                T,
            )
            singular_values = svdvals(sample)

            lower_bound = tol * norm_bound / sqrt(max(site_count - 1, 1))
            if length(singular_values) == unfolding_rows && singular_values[end] > lower_bound
                identity_core = Matrix{T}(I, unfolding_rows, unfolding_rows)
                push!(cores, reshape(identity_core, left_rank, 2, 2, unfolding_rows))
                left_rank = unfolding_rows
                verbose && println("  bond $site: rank $left_rank (untruncated)")
                continue
            end
        end

        if left_rank < 4^(site - 1) && unfolding_rows * suffix_count^2 <= workspace
            tail = suffix_slab(
                row_function,
                cores,
                site_count,
                site,
                0:suffix_count-1,
                T,
            )
            isnan(matrix_norm) && (matrix_norm = norm(tail))

            remaining_bits = site_count - site
            permutation = [1]
            for bit in remaining_bits:-1:1
                push!(permutation, 1 + remaining_bits + bit, 1 + bit)
            end
            tail = permutedims(
                reshape(tail, (unfolding_rows, ntuple(_ -> 2, 2 * remaining_bits)...)),
                permutation,
            )

            for tail_site in site:site_count-1
                factorization = svd(reshape(tail, 4 * left_rank, :); full = false)
                rank, lost_squared = Hankel._rank_for_tail(
                    factorization.S,
                    (tol * matrix_norm)^2 / max(site_count - 1, 1),
                    maxrank,
                )
                discarded_squared += lost_squared

                push!(cores, reshape(factorization.U[:, 1:rank], left_rank, 2, 2, rank))
                tail = Diagonal(factorization.S[1:rank]) * factorization.Vt[1:rank, :]
                left_rank = rank
                verbose && println("  bond $tail_site: rank $left_rank (compressed tail)")
            end

            push!(cores, reshape(tail, left_rank, 2, 2, 1))
            break
        end

        batch_size = max(
            1,
            min(max(1, suffix_count ÷ 2), workspace ÷ max(unfolding_rows * suffix_count, 1)),
        )
        accumulator = zeros(T, 0, unfolding_rows)

        for first_suffix in 0:batch_size:suffix_count-1
            last_suffix = min(suffix_count - 1, first_suffix + batch_size - 1)
            slab = suffix_slab(
                row_function,
                cores,
                site_count,
                site,
                first_suffix:last_suffix,
                T,
            )
            accumulator = Matrix(qr(vcat(accumulator, Matrix(adjoint(slab)))).R)
        end

        factorization = svd(Matrix(adjoint(accumulator)); full = false)
        isnan(matrix_norm) && (matrix_norm = norm(factorization.S))

        rank, lost_squared = Hankel._rank_for_tail(
            factorization.S,
            (tol * matrix_norm)^2 / max(site_count - 1, 1),
            maxrank,
        )
        discarded_squared += lost_squared

        basis = rank == unfolding_rows ?
            Matrix{T}(I, unfolding_rows, unfolding_rows) :
            factorization.U[:, 1:rank]
        push!(cores, reshape(basis, left_rank, 2, 2, rank))
        left_rank = rank
        verbose && println("  bond $site: rank $left_rank")
    end

    relative_bound = sqrt(discarded_squared) / max(matrix_norm, eps())
    relative_bound > tol * (1 + 1e-8) &&
        error("TT rank limit prevents the requested tolerance: $relative_bound")

    operator = MPO(cores, :msb, :msb)
    return (
        A = operator,
        relative_bound = relative_bound,
        norm0 = matrix_norm,
        ranks = Hankel.tt_ranks(operator),
    )
end

function round_left(operator::MPO, tol; maxrank = typemax(Int))
    cores = copy.(operator.cores)
    site_count = length(cores)
    discarded_squared = 0.0

    for site in site_count:-1:2
        left_rank, _, _, right_rank = size(cores[site])
        factorization = qr(Matrix(adjoint(reshape(cores[site], left_rank, 4 * right_rank))))
        rank = min(left_rank, 4 * right_rank)
        q_factor = Matrix(factorization.Q[:, 1:rank])
        r_factor = Matrix(factorization.R)[1:rank, :]

        cores[site] = reshape(Matrix(adjoint(q_factor)), rank, 2, 2, right_rank)
        previous_left_rank = size(cores[site - 1], 1)
        cores[site - 1] = reshape(
            reshape(cores[site - 1], :, left_rank) * adjoint(r_factor),
            previous_left_rank,
            2,
            2,
            rank,
        )
    end

    matrix_norm = norm(cores[1])
    local_tolerance_squared = (tol * matrix_norm)^2 / max(site_count - 1, 1)

    for site in 1:site_count-1
        left_rank, _, _, right_rank = size(cores[site])
        factorization = svd(reshape(cores[site], 4 * left_rank, right_rank); full = false)
        rank, lost_squared = Hankel._rank_for_tail(
            factorization.S,
            local_tolerance_squared,
            maxrank,
        )
        discarded_squared += lost_squared

        cores[site] = reshape(factorization.U[:, 1:rank], left_rank, 2, 2, rank)
        next_right_rank = size(cores[site + 1], 4)
        cores[site + 1] = reshape(
            (Diagonal(factorization.S[1:rank]) * factorization.Vt[1:rank, :]) *
            reshape(cores[site + 1], right_rank, :),
            rank,
            2,
            2,
            next_right_rank,
        )
    end

    result = MPO(cores, operator.output_bits, operator.input_bits)
    return (
        A = result,
        relative_bound = sqrt(discarded_squared) / max(matrix_norm, eps()),
    )
end
