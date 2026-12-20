# =============================================================================
# mode = :exact, support = :data: the fit restricted to the grid knots near the data
# =============================================================================

# neighbours behind the local spacing estimate of a data point
const _SUPPORT_NEIGHBOURS = 6

"""Volume of the unit ball in `D` dimensions."""
function _unit_ball_volume(D::Int)
    if D == 0
        return 1.0
    elseif D == 1
        return 2.0
    end
    return 2 * pi / D * _unit_ball_volume(D - 2)
end

"""Bucket of the coordinate `x` on an axis that starts at `lo` and has `nb` buckets of the
given `width`, clamped to the axis."""
function _support_bucket(x, lo, width, nb::Int)
    if nb == 1
        return 1
    end
    return clamp(floor(Int, (x - lo) / width) + 1, 1, nb)
end

"""
    _scattered_local_spacings(pts, Val(D))

Local spacing of the data at every point of `pts` (`D x Np`, at least two points): the
distance to the point's `_SUPPORT_NEIGHBOURS`-th nearest neighbour (or to its farthest
neighbour, if there are fewer points), scaled so that a uniform set of points returns its
own spacing, the `D`-th root of the volume per point.

The neighbours are found by a bucket search: the points are sorted into buckets of about
two points each over their bounding box, and for each point the block of buckets around
its own is widened until the neighbour sought is closer than the nearest face of the block
that has buckets beyond it. The cost grows with the point count, not with its square.
"""
function _scattered_local_spacings(pts::AbstractMatrix{F}, ::Val{D}) where {F,D}
    Np = size(pts, 2)
    m = min(_SUPPORT_NEIGHBOURS, Np - 1)
    scale = F((_unit_ball_volume(D) / m)^(1 / D))

    # buckets over the bounding box, about two points each
    lo = ntuple(d -> minimum(view(pts, d, :)), Val(D))
    hi = ntuple(d -> maximum(view(pts, d, :)), Val(D))
    extent = ntuple(d -> Float64(hi[d] - lo[d]), Val(D))
    edge = (prod(extent) * 2 / Np)^(1 / D)
    nb = ntuple(Val(D)) do d
        if edge > 0
            return max(1, floor(Int, extent[d] / edge))
        end
        return 1
    end
    width = ntuple(d -> (hi[d] - lo[d]) / nb[d], Val(D))

    # the points sorted by bucket: bucket c holds order[starts[c]:(starts[c + 1] - 1)]
    lin = LinearIndices(nb)
    cell = Vector{Int}(undef, Np)
    starts = zeros(Int, prod(nb) + 1)
    for p in 1:Np
        b = ntuple(d -> _support_bucket(pts[d, p], lo[d], width[d], nb[d]), Val(D))
        cell[p] = lin[b...]
        starts[cell[p] + 1] += 1
    end
    starts[1] = 1
    for c in 2:length(starts)
        starts[c] += starts[c - 1]
    end
    order = Vector{Int}(undef, Np)
    cursor = copy(starts)
    for p in 1:Np
        order[cursor[cell[p]]] = p
        cursor[cell[p]] += 1
    end

    spacings = Vector{F}(undef, Np)
    d2 = F[]                                   # squared distances of the current search
    for p in 1:Np
        b = ntuple(d -> _support_bucket(pts[d, p], lo[d], width[d], nb[d]), Val(D))
        kth = zero(F)
        # the block of buckets within rho of the point's own; at the largest rho it is the
        # whole bounding box, which ends the search
        for rho in 1:maximum(nb)
            empty!(d2)
            ranges = ntuple(d -> max(1, b[d] - rho):min(nb[d], b[d] + rho), Val(D))
            for ci in CartesianIndices(ranges)
                c = lin[ci]
                for i in starts[c]:(starts[c + 1] - 1)
                    q = order[i]
                    total = zero(F)
                    for d in 1:D
                        total += (pts[d, q] - pts[d, p])^2
                    end
                    push!(d2, total)
                end
            end
            # distance from the point to the nearest face of the block with buckets beyond
            # it: a point outside the block is at least this far away
            limit = F(Inf)
            for d in 1:D
                if b[d] - rho > 1
                    below = lo[d] + (b[d] - rho - 1) * width[d]
                    limit = min(limit, pts[d, p] - below)
                end
                if b[d] + rho < nb[d]
                    above = lo[d] + (b[d] + rho) * width[d]
                    limit = min(limit, above - pts[d, p])
                end
            end
            # the m + 1 smallest distances include the point itself at zero
            if length(d2) > m
                kth = partialsort!(d2, m + 1)
                if kth <= limit^2
                    break
                end
            end
        end
        spacings[p] = sqrt(kth) * scale
    end
    return spacings
end

# reach of :a4, the kernel with which the default margin of the support was calibrated
const _SUPPORT_REFERENCE_REACH = 3

"""
    _scattered_support(pts, kernels, axes, margin, At)

Mask over the interior unknowns of a uniform grid (column-major, first axis fastest): true
for the knots near the data, which a fit with `support = :data` keeps as unknowns.

A knot is kept if some data point lies within that point's margin of it. The margin of a
point is counted in grid cells along each axis: `margin` times the local spacing of the
data at the point (`_scattered_local_spacings`), plus the cells by which the kernel of the
axis reaches further than `:a4`, and never less than the kernel's reach, so that the
interpolant can be evaluated at every data point from kept knots alone. Knots that carry a
weight of a data point through the ghost rule at the bounds are kept as well; `At` is the
transposed collocation of the fit on the interior unknowns
(`_scattered_interior_collocation`).
"""
function _scattered_support(pts::AbstractMatrix{F}, kernels::NTuple{D,Symbol},
                            axes::NTuple{D,<:AbstractRange}, margin::Real,
                            At::SparseMatrixCSC) where {F,D}
    Np = size(pts, 2)
    n = ntuple(d -> length(axes[d]), Val(D))
    h = ntuple(d -> Float64(step(axes[d])), Val(D))
    x0 = ntuple(d -> Float64(first(axes[d])), Val(D))
    reach = ntuple(d -> get_equations_for_degree(kernels[d]), Val(D))
    extra = ntuple(d -> max(0, reach[d] - _SUPPORT_REFERENCE_REACH), Val(D))
    spacings = _scattered_local_spacings(pts, Val(D))

    keep = falses(n)
    for p in 1:Np
        ranges = ntuple(Val(D)) do d
            cells = ceil(Int, Float64(margin * spacings[p]) / h[d])
            k = max(reach[d], cells + extra[d])
            # the cell of the point along this axis: knots cell and cell + 1
            offset = (Float64(pts[d, p]) - x0[d]) / h[d]
            cell = clamp(floor(Int, offset) + 1, 1, n[d] - 1)
            return max(1, cell - k):min(n[d], cell + 1 + k)
        end
        keep[ranges...] .= true
    end
    mask = vec(keep)
    # knots that carry a weight of a data point, through the ghost rule at the bounds
    for row in rowvals(At)
        mask[row] = true
    end
    return mask
end

"""Isotropic roughness operator of the fit on the interior unknowns of a uniform grid, by
rows: `R * S` for the `R` of `_scattered_roughness_iso` and the `S` of
`_scattered_extension` under the `:poly` ghost rule. `_scattered_penalty_iso` builds the
penalty `(R * S)' * (R * S)` without the rows; a fit on a subset of the knots needs the
rows themselves, to leave out those that reach beyond the subset."""
function _scattered_roughness_rows(kernels::NTuple{D,Symbol},
                                   axes::NTuple{D,<:AbstractRange}, q::Int,
                                   ::Type{F}) where {F,D}
    ng = ntuple(d -> get_equations_for_degree(kernels[d]) - 1, D)   # ghosts per side
    n_int = ntuple(d -> length(axes[d]), D)
    n_full = ntuple(d -> n_int[d] + 2 * ng[d], D)
    G = ntuple(d -> _scattered_ghost_rule(:poly, kernels[d]), D)
    S = _scattered_extension(n_full, n_int, ng, G, G, F)
    R = _scattered_roughness_iso(n_full, q, F)
    return R * S
end

"""Mask over the rows of the roughness operator `RS`: true for the rows that touch only
unknowns of the support `keep`."""
function _support_rows(RS::SparseMatrixCSC, keep::AbstractVector{Bool})
    inside = trues(size(RS, 1))
    rows = rowvals(RS)
    for j in 1:size(RS, 2)
        if !keep[j]
            for p in nzrange(RS, j)
                inside[rows[p]] = false
            end
        end
    end
    return inside
end

# smallest pivot, relative to the largest, at which the points of a group still count as
# determining the polynomials of the roughness measure: loose, so that only points that
# truly lie on a line or a plane fail
const _SUPPORT_RANK_TOL = 1e-10

"""Root of the group of unknown `j` in the forest `parent`, in which every unknown points
towards the root of its group. The unknowns passed on the way are pointed at the root."""
function _group_root!(parent::Vector{Int}, j::Int)
    root = j
    while parent[root] != root
        root = parent[root]
    end
    while parent[j] != root
        next = parent[j]
        parent[j] = root
        j = next
    end
    return root
end

"""Join the groups of all unknowns (columns) that share a row of `M`, in the forest
`parent`."""
function _join_columns!(parent::Vector{Int}, M::SparseMatrixCSC)
    first_column = zeros(Int, size(M, 1))      # the first unknown met in every row
    rows = rowvals(M)
    for j in 1:size(M, 2)
        for p in nzrange(M, j)
            r = rows[p]
            if first_column[r] == 0
                first_column[r] = j
            else
                a = _group_root!(parent, j)
                b = _group_root!(parent, first_column[r])
                if a != b
                    parent[max(a, b)] = min(a, b)
                end
            end
        end
    end
    return parent
end

"""
    _support_groups(A, R)

Groups of the unknowns of a fit with collocation `A` and roughness operator `R` (one column
per unknown): two unknowns are in the same group if a data point (a row of `A`) or a
roughness row (a row of `R`) touches both. The groups are the independent blocks of the
system: data in separate regions give one group per region. Returns the group number of
every unknown and the number of groups.
"""
function _support_groups(A::SparseMatrixCSC, R::SparseMatrixCSC)
    n = size(A, 2)
    parent = collect(1:n)
    _join_columns!(parent, A)
    _join_columns!(parent, R)
    labels = zeros(Int, n)
    groups = 0
    for j in 1:n
        root = _group_root!(parent, j)
        if labels[root] == 0
            groups += 1
            labels[root] = groups
        end
        labels[j] = labels[root]
    end
    return labels, groups
end

"""
    _points_determine_polynomials(pts, members, q)

Whether the data points `members` (columns of `pts`) determine every polynomial of total
degree below `q`: the monomials, evaluated at the points in coordinates scaled to their
bounding box, have full rank. There must be at least as many points as monomials. Points
on a line in 2D, or on a plane or a line in 3D, do not, however many they are.
"""
function _points_determine_polynomials(pts::AbstractMatrix, members::Vector{Int}, q::Int)
    D = size(pts, 1)
    lo = [minimum(Float64(pts[d, p]) for p in members) for d in 1:D]
    hi = [maximum(Float64(pts[d, p]) for p in members) for d in 1:D]
    if any(d -> hi[d] <= lo[d], 1:D)
        return false                           # all points share a coordinate
    end
    # exponents of the monomials of total degree below q
    exponents = [Tuple(alpha) for alpha in CartesianIndices(ntuple(_ -> 0:(q - 1), D))
                 if sum(Tuple(alpha)) < q]
    V = Matrix{Float64}(undef, length(members), length(exponents))
    for (i, p) in enumerate(members)
        for (k, alpha) in enumerate(exponents)
            value = 1.0
            for d in 1:D
                # the coordinate, from -1 to 1 over the bounding box of the points
                t = (2 * Float64(pts[d, p]) - lo[d] - hi[d]) / (hi[d] - lo[d])
                value *= t^alpha[d]
            end
            V[i, k] = value
        end
    end
    pivots = abs.(diag(qr(V, ColumnNorm()).R))
    return minimum(pivots) > _SUPPORT_RANK_TOL * maximum(pivots)
end

"""
    _check_support_groups(pts, A, R, q)

Check that every group of unknowns of a fit with `support = :data` is determined by its own
data points, and throw an `ArgumentError` that names the first group that is not. `A` and
`R` are the collocation and the roughness operator on the support, `q` the order of the
roughness measure.

The roughness measure does not see the polynomials of total degree below `q`, so the data
points of a group (`_support_groups`) must pin them: there must be at least as many points
as such polynomials, and the points must determine them
(`_points_determine_polynomials`). A group that fails has no unique fit. With too few
points the solve can still return values, which meet the data and are arbitrary between
them; with points on a line the normal matrix of the whole fit loses positive
definiteness. A group that passes is determined, which says nothing about how well its
points resolve the function.
"""
function _check_support_groups(pts::AbstractMatrix, A::SparseMatrixCSC,
                               R::SparseMatrixCSC, q::Int)
    D = size(pts, 1)
    labels, groups = _support_groups(A, R)
    # the data points of every group: a point belongs to the group of its unknowns
    members = [Int[] for _ in 1:groups]
    seen = falses(size(A, 1))
    rows = rowvals(A)
    for j in 1:size(A, 2)
        for p in nzrange(A, j)
            point = rows[p]
            if !seen[point]
                seen[point] = true
                push!(members[labels[j]], point)
            end
        end
    end
    needed = binomial(q - 1 + D, D)            # polynomials of total degree below q
    for g in 1:groups
        n_points = length(members[g])
        if n_points >= needed && _points_determine_polynomials(pts, members[g], q)
            continue
        end
        if n_points == 0
            where_it_is = "with no data points of its own"
        else
            lo = [round(minimum(Float64(pts[d, p]) for p in members[g]); sigdigits = 4)
                  for d in 1:D]
            hi = [round(maximum(Float64(pts[d, p]) for p in members[g]); sigdigits = 4)
                  for d in 1:D]
            where_it_is = "with $n_points data points, between $lo and $hi"
        end
        if n_points < needed
            reason = "it needs at least $needed points"
        else
            reason = "its points lie on a line or a plane, or close to one"
        end
        throw(ArgumentError(
            "fit_scattered (:exact, support = :data): the data form $groups separate " *
            "region(s) at this margin, and the fit of one of them, $where_it_is, is " *
            "not determined: $reason. The roughness measure of order $q leaves the " *
            "polynomials of total degree below $q free, and every region must pin " *
            "them with its own points. A larger `margin` joins a region to its " *
            "neighbours; otherwise leave these points out."))
    end
    return nothing
end

"""
    _scattered_exact_support(pts, fs, kernels, axes, qv, margin, W, iters, tol, verbose)

Exact fit with `support = :data` on a uniform grid, for every data vector in `fs`: the
`:cholesky` fit with the knots near the data as its only unknowns (`_scattered_support`).
Returns the fitted interior values of each data vector, with `NaN` at the knots outside
the support, and its largest data misfit, `(cs, viols)`.

Unknowns far from every data point are held by the roughness penalty alone, and on data
that leave much of their bounding box empty they make the normal matrix lose positive
definiteness. Here they are left out, together with every roughness row that reaches
beyond the support, so the completion is free at the edge of the support. If the support
is the whole grid, the fit is that of `_scattered_exact_cholesky`. If the normal matrix of
the support still loses positive definiteness, the fit falls back to the sparse QR of the
stacked least-squares system while that is affordable, as `_scattered_exact_cholesky`
does.

Data in separate regions give a support in separate parts, each fitted from its own data
points. Before the solve every part is checked to be determined by them
(`_check_support_groups`), and an `ArgumentError` is thrown for one that is not: a region
with too few points, or with points on a line or a plane.

The support, the operators and the factorization depend on the points alone, so they are
the same for every data vector and are formed once.
"""
function _scattered_exact_support(pts::AbstractMatrix{F}, fs::Vector{Vector{F}},
                                  kernels::NTuple{D,Symbol},
                                  axes::NTuple{D,<:AbstractRange}, qv::NTuple{D,Int},
                                  margin::Real, W::F, iters::Int, tol::F,
                                  verbose::Bool) where {F,D}
    At = _scattered_interior_collocation(pts, kernels, axes)
    keep = _scattered_support(pts, kernels, axes, margin, At)
    if all(keep)
        return _scattered_exact_cholesky(pts, fs, kernels, axes, qv, W, iters, tol,
                                         verbose)
    end
    idx = findall(keep)
    if verbose
        println("  fit_scattered support: $(length(idx)) of $(length(keep)) knots kept")
    end

    # collocation and roughness on the support; roughness rows that reach beyond it go
    A = sparse(At')[:, idx]
    q = _isotropic_order(qv)
    RS = _scattered_roughness_rows(kernels, axes, q, F)
    R = RS[findall(_support_rows(RS, keep)), idx]

    # every separate part of the support must be determined by its own data points
    _check_support_groups(pts, A, R, q)

    result = _scattered_auglag_normal(A, fs, R' * R, W, iters, tol, verbose)
    if result === nothing
        qr_bytes = (size(A, 1) + size(R, 1)) * size(A, 2) * sizeof(F)
        if qr_bytes > _EXACT_QR_FALLBACK_BYTES
            error("fit_scattered (:exact, support = :data): the normal equations are not " *
                  "numerically positive definite on the support ($(size(A, 2)) unknowns " *
                  "for $(size(A, 1)) points), and solving by sparse QR instead would " *
                  "need about $(round(qr_bytes / 2^30; digits = 1)) GB. Use a smaller " *
                  "gridsize/oversample or a smaller margin.")
        end
        @warn "fit_scattered (:exact, support = :data): the normal equations are not " *
              "numerically positive definite on the support ($(size(A, 2)) unknowns " *
              "for $(size(A, 1)) points); falling back to the sparse QR. A smaller " *
              "gridsize/oversample avoids this."
        result = _scattered_auglag(A, fs, R, W, iters, tol, verbose, Val(:qr))
    end
    cs_support, viols = result

    # the grid of each data vector: its values on the support, NaN at every other knot
    cs = Vector{Vector{F}}(undef, length(fs))
    for m in eachindex(fs)
        cs[m] = fill(F(NaN), length(keep))
        cs[m][idx] = cs_support[m]
    end
    return cs, viols
end
