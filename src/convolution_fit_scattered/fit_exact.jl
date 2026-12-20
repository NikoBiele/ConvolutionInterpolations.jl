# =============================================================================
# mode = :exact: the sparse solvers (:cholesky and :qr)
# =============================================================================
#
# The solvers take a list of data vectors at the same points, one per component of the
# data, and return one grid per data vector. The operators and the factorization depend
# on the points alone, so they are formed once. Every data vector then has its own
# multiplier iteration, the one a fit of that vector alone would run.

"""Sparse least-squares factorization: SPQR for Float64, dense QR otherwise."""
_scattered_lsq_factorize(K::SparseMatrixCSC{Float64}) = qr(K)
_scattered_lsq_factorize(K::SparseMatrixCSC{F}) where {F} = qr(Matrix(K))

"""SPD factorization helper: CHOLMOD for Float64 sparse, dense Cholesky
otherwise (BigFloat and friends)."""
_scattered_spd_factorize(H::SparseMatrixCSC{Float64}) = cholesky(Symmetric(H))
function _scattered_spd_factorize(H::SparseMatrixCSC{F}) where {F}
    # generic dense path (BigFloat etc.): tiny relative shift guards against
    # roundoff-indefiniteness in the penalty-scaled system
    Hd = Matrix(H)
    shift = sqrt(eps(F)) * F(1e-3) * maximum(abs, view(Hd, diagind(Hd)))
    @inbounds for i in diagind(Hd)
        Hd[i] += shift
    end
    return cholesky!(Symmetric(Hd))
end

"""Print which data vector the iterations that follow belong to, when there are several."""
function _scattered_announce(m::Int, M::Int, verbose::Bool)
    if verbose && M > 1
        println("  fit_scattered component $m of $M")
    end
    return nothing
end

"""Multiplier iteration of the QR solver for one data vector `f`, on the factorization
`fac` of `[sqrt(W) A; R]`, where `R` has `mR` rows: each step solves the least-squares
problem min ||sqrt(W)(A c - g)||^2 + ||R c||^2 with g = f - lam/W. Stops early when the
violation stops contracting. Returns `(c, viol)`."""
function _scattered_iterate_qr(fac, A::SparseMatrixCSC{F}, f::Vector{F}, mR::Int, W::F,
                               iters::Int, tol::F, verbose::Bool) where {F}
    sqW = sqrt(W)
    lam = zeros(F, size(A, 1))
    c   = zeros(F, size(A, 2))
    viol = F(Inf); prev = F(Inf)
    for it in 1:iters
        rhs = [sqW .* (f .- lam ./ W); zeros(F, mR)]
        c = fac \ rhs
        r = A * c - f
        viol = maximum(abs, r)
        verbose && println("  fit_scattered iter $it: constraint violation $viol")
        (viol < tol || viol > F(0.5) * prev) && break
        prev = viol
        lam .+= W .* r
    end
    return c, viol
end

"""Augmented Lagrangian for  min ||R c||^2  s.t.  A c = f  (or its
least-squares limit when the constraints are infeasible), for every data vector `f` in
`fs`. One factorization for all of them, few multiplier iterations each.
QR-based multiplier iteration: the system is factored once as qr([sqrt(W) A; R]). No
normal equations are formed, so the roundoff floor scales with cond(K) rather than
cond(K)^2. Returns `(cs, viols)`: one grid and one largest data misfit per data vector."""
function _scattered_auglag(A::SparseMatrixCSC{F}, fs::Vector{Vector{F}},
                           R::SparseMatrixCSC{F}, W::F, iters::Int, tol::F,
                           verbose::Bool, ::Val{:qr}) where {F}
    fac = _scattered_lsq_factorize([sqrt(W) * A; R])
    mR  = size(R, 1)
    M   = length(fs)
    cs    = Vector{Vector{F}}(undef, M)
    viols = Vector{F}(undef, M)
    for m in 1:M
        _scattered_announce(m, M, verbose)
        cs[m], viols[m] = _scattered_iterate_qr(fac, A, fs[m], mR, W, iters, tol, verbose)
    end
    return cs, viols
end

# largest sparse-QR fallback of :cholesky, estimated as rows x unknowns x 8 bytes
const _EXACT_QR_FALLBACK_BYTES = 2^31

"""Collocation matrix `A` and roughness penalty `P` of the exact fit on the interior
unknowns of a uniform grid: the two parts of the normal matrix `W A'A + P`. Neither the
ghost-extended operators nor the roughness operator are formed: `A` comes from
`_scattered_interior_collocation` and `P` from the differences of the axes. In 1D the
penalty is the Gram matrix of the q-th difference alone; from 2D it is built from the Gram
matrices of the orders `0:q` of every axis (`_scattered_penalty_iso`)."""
function _scattered_normal_parts(pts::AbstractMatrix{F}, kernels::NTuple{D,Symbol},
                                 axes::NTuple{D,<:AbstractRange},
                                 qv::NTuple{D,Int}) where {F,D}
    q = _isotropic_order(qv)
    At = _scattered_interior_collocation(pts, kernels, axes)
    A = sparse(At')
    if D == 1
        B = _scattered_axis_differences(kernels[1], length(axes[1]), q:q, F)[1]
        return A, B' * B
    end
    grams = ntuple(D) do d
        differences = _scattered_axis_differences(kernels[d], length(axes[d]), 0:q, F)
        _scattered_axis_grams(differences)
    end
    return A, _scattered_penalty_iso(grams, q)
end

"""The same two parts on a nonuniform grid, from the operators themselves: `A` and
`P = R' * R` for the `A` and `R` of `_scattered_operators`."""
function _scattered_normal_parts(pts::AbstractMatrix{F}, kernels::NTuple{D,Symbol},
                                 axes::NTuple{D,<:AbstractVector},
                                 qv::NTuple{D,Int}) where {F,D}
    A, R = _scattered_operators(pts, kernels, axes, qv; isotropic = true)
    return A, R' * R
end

"""Multiplier iteration of the Cholesky solver for one data vector `f`, on the
factorization `fac` of the normal matrix `W A'A + P` equilibrated by the diagonal scaling
`d`. Stops early when the violation stops contracting. Returns `(c, viol)`."""
function _scattered_iterate_normal(fac, d::Vector{F}, A::SparseMatrixCSC{F}, f::Vector{F},
                                   W::F, iters::Int, tol::F, verbose::Bool) where {F}
    lam = zeros(F, size(A, 1))
    c   = zeros(F, size(A, 2))
    viol = F(Inf); prev = F(Inf)
    for it in 1:iters
        rhs = A' * (W .* f .- lam)
        c = d .* (fac \ (d .* rhs))
        r = A * c - f
        viol = maximum(abs, r)
        verbose && println("  fit_scattered iter $it: constraint violation $viol")
        (viol < tol || viol > F(0.5) * prev) && break
        prev = viol
        lam .+= W .* r
    end
    return c, viol
end

"""Cholesky-based multiplier iteration on the normal equations `W A'A + P`, with `P` the
roughness penalty on the unknowns of `A`, for every data vector in `fs`: the normal matrix
is factorized once. Returns `(cs, viols)`, one grid and one largest data misfit per data
vector, or `nothing` if the normal matrix is not numerically positive definite."""
function _scattered_auglag_normal(A::SparseMatrixCSC{F}, fs::Vector{Vector{F}},
                                  P::SparseMatrixCSC{F}, W::F, iters::Int, tol::F,
                                  verbose::Bool) where {F}
    H = A' * A
    nonzeros(H) .*= W
    H = H + P
    # Jacobi equilibration: boundary-adjacent columns carry the (large)
    # polynomial-extrapolation weights of the deep ghosts, so column norms
    # span many orders of magnitude for wide kernels (b9-b13). Symmetric
    # diagonal scaling D H D with D = diag(1 ./ sqrt.(diag(H))) restores
    # balanced scaling, preserves SPD, and lowers the roundoff error floor.
    # H is scaled in place, entry by entry.
    d = Vector(diag(H))
    for i in eachindex(d)
        d[i] = one(F) / sqrt(max(d[i], eps(F)))
    end
    rows = rowvals(H)
    vals = nonzeros(H)
    for j in 1:size(H, 2), p in nzrange(H, j)
        vals[p] = (d[rows[p]] * vals[p]) * d[j]
    end
    fac = try
        _scattered_spd_factorize(H)
    catch err
        err isa PosDefException || rethrow()
        nothing
    end
    if fac === nothing
        return nothing
    end
    M = length(fs)
    cs    = Vector{Vector{F}}(undef, M)
    viols = Vector{F}(undef, M)
    for m in 1:M
        _scattered_announce(m, M, verbose)
        cs[m], viols[m] = _scattered_iterate_normal(fac, d, A, fs[m], W, iters, tol,
                                                    verbose)
    end
    return cs, viols
end

"""Exact fit by the `:cholesky` solver on the given axes, for every data vector in `fs`:
the multiplier iteration on the normal equations, and the fitted interior values with the
largest data misfit of each data vector, `(cs, viols)`. If the normal matrix has lost
positive definiteness numerically (large grids with few data rows), the fit falls back to
the sparse QR of the stacked least-squares system, which does not square the condition
number. Its memory grows as rows x unknowns, so it is the fallback only while that stays
small, and an error otherwise. The roughness operator that the QR needs is built only
then."""
function _scattered_exact_cholesky(pts::AbstractMatrix{F}, fs::Vector{Vector{F}},
                                   kernels::NTuple{D,Symbol},
                                   axes::NTuple{D,<:AbstractVector}, qv::NTuple{D,Int},
                                   W::F, iters::Int, tol::F, verbose::Bool) where {F,D}
    A, P = _scattered_normal_parts(pts, kernels, axes, qv)
    result = _scattered_auglag_normal(A, fs, P, W, iters, tol, verbose)
    if result !== nothing
        return result
    end
    A, R = _scattered_operators(pts, kernels, axes, qv; isotropic = true)
    # unknowns far from the data are the usual cause; where the support applies (uniform
    # grids from 2D), it is the first remedy
    remedy = "Use solver = :dual on a uniform grid, or a smaller gridsize/oversample"
    if D >= 2 && all(ax -> ax isa AbstractRange, axes)
        remedy = "If the data leave part of their bounding box empty, pass " *
                 "support = :data, which fits on the knots near the data only. " *
                 "Otherwise use solver = :dual on a uniform grid, or a smaller " *
                 "gridsize/oversample"
    end
    qr_bytes = (size(A, 1) + size(R, 1)) * size(A, 2) * sizeof(F)
    if qr_bytes > _EXACT_QR_FALLBACK_BYTES
        error("fit_scattered (:exact): the normal equations are not numerically " *
              "positive definite on this grid ($(size(A, 2)) unknowns for " *
              "$(size(A, 1)) points), and solving by sparse QR instead would need " *
              "about $(round(qr_bytes / 2^30; digits = 1)) GB. $remedy; solver = :qr " *
              "forces the sparse QR.")
    end
    @warn "fit_scattered (:exact): the normal equations are not numerically positive " *
          "definite on this grid ($(size(A, 2)) unknowns for $(size(A, 1)) points); " *
          "falling back to solver = :qr. $remedy to avoid this."
    return _scattered_auglag(A, fs, R, W, iters, tol, verbose, Val(:qr))
end