# =============================================================================
# mode = :exact, solver = :dual: the surrogate penalty as a sum of Gaussians
# =============================================================================
#
# The dual solver (fit_dual.jl) needs the matrix A M⁺ A' between all pairs of data points,
# where M is a surrogate penalty that is diagonal in the tensor modes of the axes. If the
# weights of M⁺ have no product form, every column of the matrix takes a pass over the whole
# grid, and in many dimensions those passes are nearly all of the fit.
#
# This file builds an M⁺ whose weights are a short sum of products over the axes. Away from
# the ends of an axis the penalty of order q acts on a mode as the power q of its rate mu, a
# squared frequency, and the rates of the axes add up. The inverse of such a power is an
# integral of exponentials,
#
#     1 / (mu_1 + ... + mu_D)^q
#         = 1 / (q - 1)! * integral over t > 0 of t^(q - 1) exp(-t mu_1) ... exp(-t mu_D),
#
# and each exponential is a product over the axes: a Gaussian in frequency, and so also in
# space. A few values of t, spaced evenly in log(t), stand in for the integral. The entry of
# the matrix for a pair of points is then a sum over the terms of products of D numbers, one
# per axis, and its cost does not depend on the number of knots of the grid.
#
# The modes at the ends of an axis that are polynomials below degree q have no q-th
# difference and no rate of this kind. Their factor is the inverse of the series that the
# exponential of any other mode stands for, with the lower differences of the mode itself:
# 1 / (sum over k of g[k] t^k / k!).
#
# The sum does not have to be close to the integral. Any sum with positive terms is a valid
# surrogate: the conjugate gradients of fit_dual.jl converge to the minimum of the true
# penalty, and a better surrogate only takes fewer iterations.

const _DUAL_GAUSSIAN_TERMS  = 12    # terms in the sum
# range of t: the narrowest Gaussian relative to the largest sum of rates on the grid, the
# widest relative to the smallest rate. Wider Gaussians outweigh the narrow ones by more
# than double precision can carry
const _DUAL_GAUSSIAN_NARROW = 0.2
const _DUAL_GAUSSIAN_WIDE   = 2.0
const _DUAL_GAUSSIAN_BLOCK  = 256   # data points per block of the matrix

"""Rates of the modes of one axis: the q-th root of the q-th difference `g[q + 1, j]`, and
for the `n_poly` polynomials, which have none, the first difference `g[2, j]`."""
function _dual_gaussian_rates(g::Matrix{F}, n_poly::Int, q::Int) where {F}
    rates = Vector{F}(undef, size(g, 2))
    for j in eachindex(rates)
        if j <= n_poly
            rates[j] = g[2, j]
        else
            rates[j] = g[q + 1, j]^(one(F) / q)
        end
    end
    return rates
end

"""The sum of Gaussians that stands in for the inverse penalty of order `q`, as
`(coefs, factors)`: the weight of the tensor mode `J` is the sum over the terms `r` of
`coefs[r]` times the product over the axes of `factors[d][J[d], r]`. `modes` holds the modes
of every axis (`_dual_axis_modes`)."""
function _dual_gaussian_factors(modes::NTuple{D,<:NamedTuple}, q::Int,
                                ::Type{F}) where {F,D}
    n_poly = ntuple(d -> count(iszero, view(modes[d].g, q + 1, :)), D)
    rates = ntuple(d -> _dual_gaussian_rates(modes[d].g, n_poly[d], q), D)
    largest = sum(maximum, rates)                       # of the sums over the axes
    smallest = minimum(minimum(filter(>(0), rates[d])) for d in 1:D)
    log_t = range(log(F(_DUAL_GAUSSIAN_NARROW) / largest),
                  log(F(_DUAL_GAUSSIAN_WIDE) / smallest), length = _DUAL_GAUSSIAN_TERMS)
    t = exp.(log_t)
    # the integral over t, taken in log(t)
    coefs = step(log_t) .* t .^ q ./ F(factorial(q - 1))

    factors = Vector{Matrix{F}}(undef, D)
    for d in 1:D
        g = modes[d].g
        factors[d] = Matrix{F}(undef, size(g, 2), length(t))
        for r in eachindex(t), j in axes(g, 2)
            if j <= n_poly[d]
                series = sum(g[k + 1, j] * t[r]^k / F(factorial(k)) for k in 0:q)
                factors[d][j, r] = one(F) / series
            else
                factors[d][j, r] = exp(-t[r] * rates[d][j])
            end
        end
    end
    return coefs, factors
end

"""The weights of the sum of Gaussians for every tensor mode of the grid, as a vector with
the first axis fastest."""
function _dual_gaussian_weights(coefs::Vector{F}, factors::Vector{Matrix{F}}) where {F}
    weights = zeros(F, prod(size(factor, 1) for factor in factors))
    for r in eachindex(coefs)
        term = factors[1][:, r]
        for d in 2:length(factors)
            term = kron(view(factors[d], :, r), term)
        end
        weights .+= coefs[r] .* term
    end
    return weights
end

"""One block of `A M⁺ A'` for the sum of Gaussians, between the data points `rows` and
`cols`. `U[d]` holds the weights of every point along axis `d` in the modes of that axis
(knots x points)."""
function _dual_gaussian_block(U::Vector{Matrix{F}}, coefs::Vector{F},
                              factors::Vector{Matrix{F}}, rows::UnitRange{Int},
                              cols::UnitRange{Int}) where {F}
    block = zeros(F, length(rows), length(cols))
    term = similar(block)
    axis_part = similar(block)
    for r in eachindex(coefs)
        fill!(term, coefs[r])
        for d in eachindex(U)
            weighted = view(factors[d], :, r) .* view(U[d], :, cols)
            mul!(axis_part, transpose(view(U[d], :, rows)), weighted)
            term .*= axis_part
        end
        block .+= term
    end
    return block
end

"""`A M⁺ A'` (points x points) for the sum of Gaussians, into `K`. The blocks on and above
the diagonal are computed over the threads, and each one is mirrored below it."""
function _dual_gaussian_assemble!(K::Matrix{F}, U::Vector{Matrix{F}}, coefs::Vector{F},
                                  factors::Vector{Matrix{F}}) where {F}
    ranges = collect(Iterators.partition(axes(K, 1), _DUAL_GAUSSIAN_BLOCK))
    pairs = [(i, j) for j in eachindex(ranges) for i in 1:j]
    blas_threads = BLAS.get_num_threads()
    BLAS.set_num_threads(1)                  # the tasks use the cores, not BLAS inside them
    try
        Threads.@threads for (i, j) in pairs
            rows = UnitRange(ranges[i])
            cols = UnitRange(ranges[j])
            block = _dual_gaussian_block(U, coefs, factors, rows, cols)
            K[rows, cols] .= block
            K[cols, rows] .= transpose(block)
        end
    finally
        BLAS.set_num_threads(blas_threads)
    end
    return K
end