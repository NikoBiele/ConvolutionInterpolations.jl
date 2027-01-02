# Weight tables of the nonuniform kernels :n4, :n5, :n7 and :n9, the forms that :a4, :b5,
# :b7 and :b9 take on a nonuniform grid, and of :c7, :c9 and :c13. No linear system is
# solved: every weight is a closed-form expression in the distances between knots, evaluated
# in plain loops.
#
# Between two knots the interpolant is the polynomial of degree 2m + 1 that has the data
# values and the first m derivatives given at both ends, with m = 1 for :n4, 2 for :n5, 3
# for :n7 and 4 for :n9. The derivatives at a knot are finite differences of the data around
# it:
#
#   - :n4, :n7 and :n9 take them from the difference formulas on the 2m + 3 knots centered
#     at the knot, exact to degree 2m + 2.
#   - :n5 takes them from the difference formulas on 7 knots, exact to degree 6, and adds
#     multiples of the divided differences on the three groups of 7 consecutive knots among
#     the 9 around the knot. A divided difference on 7 knots is zero for every polynomial of
#     degree 5, so the sum stays exact to degree 5. The multiples are those that make the
#     sum the finite difference of :b5 on a uniform grid.
#
# The two intervals that meet at a knot use the same derivatives there, so the interpolant
# has m continuous derivatives on every grid. On a uniform grid :n4 equals :a4 and :n5
# equals :b5, while :n7 and :n9 differ from :b7 and :b9, which reproduce polynomials to a
# lower degree.
#
# :c7 and :c9 start from the difference formulas of :n7 and :n9 and add multiples of the
# divided difference on the same knots, which makes derivative m + 1 continuous as well (see
# nonuniform_smoothing.jl). :c13 does the same with m = 6, and makes derivative m + 2
# continuous too. On a uniform grid they equal the uniform kernels :c7, :c9 and :c13.
#
# Derivatives are held as Taylor coefficients throughout: derivative k divided by k!.

# The multiples of the divided differences of :n5, for distances in units of the local
# spacing: the slope takes minus the first, none and plus the first of the left, central and
# right group. The curvature takes the second, the third and the second, which are halved
# here because half the curvature is the Taylor coefficient.
const N5_SLOPE_OUTER = -87//64
const N5_HALF_CURVATURE_OUTER = -87//16
const N5_HALF_CURVATURE_CENTRAL = 91//8

# The kernels of nonuniform grids whose weights are tabulated per interval. :a4, :b5, :b7
# and :b9 have become :n4, :n5, :n7 and :n9 before this is asked (`_kernels_for_grid`)
const TABLE_KERNELS = (:n4, :n5, :n7, :n9, :c7, :c9, :c13, :b11, :b13)

# The number of derivatives given at the knots, for the kernels with closed-form tables
const KNOT_DERIVATIVES = Dict(:n4 => 1, :n5 => 2, :n7 => 3, :n9 => 4, :c7 => 3, :c9 => 4,
                              :c13 => 6)

# The middle of an interval, as a position s in [0, 1] within it
const INTERVAL_MIDDLE = 1//2

# The position s in [0, 1] within an interval that the powers in its weight table are
# measured from. The closed-form tables hold powers of s - 1/2: in powers of s their
# coefficients are large and nearly cancel towards s = 1, up to 540 for :n9, and the
# digits lost there would show in the interpolant.
@inline _table_origin(::Val{:n4}) = INTERVAL_MIDDLE
@inline _table_origin(::Val{:n5}) = INTERVAL_MIDDLE
@inline _table_origin(::Val{:n7}) = INTERVAL_MIDDLE
@inline _table_origin(::Val{:n9}) = INTERVAL_MIDDLE
@inline _table_origin(::Val{:c7}) = INTERVAL_MIDDLE
@inline _table_origin(::Val{:c9}) = INTERVAL_MIDDLE
@inline _table_origin(::Val{:c13}) = INTERVAL_MIDDLE
@inline _table_origin(::Val{:b11}) = 0//1
@inline _table_origin(::Val{:b13}) = 0//1

"""
    _hermite_matrix(m) -> Matrix{Rational{Int}}

The matrix that turns the Taylor coefficients 0 to `m` at s = 0, followed by those at
s = 1, into the coefficients of the polynomial of degree `2m + 1` that has them, in powers
of s - 1/2. Row `q + 1` belongs to the power `q`. The entries are integers divided by powers
of two, which are exact in floating point.
"""
function _hermite_matrix(m::Int)
    n_poly = 2 * m + 2
    # first in powers of s
    matrix = zeros(Int, n_poly, n_poly)
    for k in 0:m, i in 0:m-k
        factor = binomial(m + i, i)
        # coefficient k at s = 0 goes with s^k (1 - s)^(m + 1) times the sum over i of
        # factor s^i
        for r in 0:m+1
            matrix[k+i+r+1, k+1] += factor * (-1)^r * binomial(m + 1, r)
        end
        # coefficient k at s = 1 goes with (s - 1)^k s^(m + 1) times the sum over i of
        # factor (1 - s)^i
        for r in 0:k+i
            matrix[m+r+2, m+k+2] += factor * (-1)^(k + r) * binomial(k + i, r)
        end
    end

    # then in powers of s - 1/2, by the binomial expansion of every power of s
    centered = zeros(Rational{Int}, n_poly, n_poly)
    for c in 1:n_poly, power in 0:n_poly-1, q in 0:power
        centered[q+1, c] += matrix[power+1, c] * binomial(power, q) *
                            INTERVAL_MIDDLE^(power - q)
    end
    return centered
end

const HERMITE_MATRICES = Dict(m => _hermite_matrix(m) for m in values(KNOT_DERIVATIVES))

# The type the tables are computed in: Float64 for Float32 and Float64 knots, and the type
# of the knots for any other, BigFloat among them
_knot_weight_type(::Type{T}) where {T<:Union{Float32,Float64}} = Float64
_knot_weight_type(::Type{T}) where {T<:AbstractFloat} = T

# Work arrays for one knot of a kernel with stencil half-width M and m derivatives at the
# knots: the distances of the 2M - 1 knots around it, in units of the local spacing
# `spacing[]`, and their inverses; the weights of these knots in the Taylor coefficients at
# the knot, in the same units, one row per coefficient 1 to m and one column per knot; and
# `series` and `inner`, which hold polynomials during the computation, `inner` only for the
# smoothing of :c7, :c9 and :c13 (`_add_smoothing!`), whose highest derivative is at most
# m + 2
struct KnotWeights{W<:AbstractFloat}
    distances::Vector{W}
    inverses::Vector{W}
    taylor::Matrix{W}
    series::Vector{W}
    inner::Vector{W}
    spacing::Base.RefValue{W}
end

function KnotWeights{W}(M::Int, m::Int) where {W}
    n = 2 * M - 1
    return KnotWeights{W}(zeros(W, n), zeros(W, n), zeros(W, m, n), zeros(W, m),
                          zeros(W, m + 3), Ref(one(W)))
end

# Distance from knot `i` of an axis to knot `idx`, in the type W. Indices below 1 and above
# the length are the ghost knots, which continue the axis with the spacing of its end
# interval. Only differences of knots are formed, so that nothing is lost on an axis far
# from zero.
@inline function _knot_distance(::Type{W}, knots::AbstractVector, i::Int,
                                idx::Int) where {W}
    n = length(knots)
    x_i = W(knots[i])
    if idx < 1
        first_knot = W(knots[1])
        return (first_knot - x_i) - (1 - idx) * (W(knots[2]) - first_knot)
    elseif idx > n
        last_knot = W(knots[n])
        return (last_knot - x_i) + (idx - n) * (last_knot - W(knots[n-1]))
    end
    return W(knots[idx]) - x_i
end

# The difference formulas on the `half` knots on either side of the knot and the knot
# itself, exact to degree 2 half: the Taylor coefficients, at the knot, of the Lagrange
# polynomials on these knots. With x the distance from the knot, the polynomial of node j is
#   (x / z[j]) times the product over the other nodes k of
#   (1 - x / z[k]) z[k] / (z[k] - z[j]),
# and that of the knot itself is the product over all nodes k of 1 - x / z[k].
function _add_difference_formulas!(weights::KnotWeights{W}, half::Int,
                                   ::Val{m}) where {W,m}
    z = weights.distances
    inverses = weights.inverses
    series = weights.series
    taylor = weights.taylor
    center = div(length(z) + 1, 2)
    nodes = center-half:center+half

    @inbounds for j in nodes
        # the product of the factors 1 - x / z[k], up to the power m of x: series[p] holds
        # the coefficient of x^p, and that of x^0 is one
        for p in 1:m
            series[p] = zero(W)
        end
        numerator = one(W)
        denominator = z[j]
        for k in nodes
            if k == center || k == j
                continue
            end
            for p in m:-1:2
                series[p] -= inverses[k] * series[p-1]
            end
            series[1] -= inverses[k]
            numerator *= z[k]
            denominator *= z[k] - z[j]
        end

        if j == center
            for p in 1:m
                taylor[p, j] += series[p]
            end
        else
            # the factor x / z[j], here part of `factor`, raises every power by one
            factor = numerator / denominator
            taylor[1, j] += factor
            for p in 2:m
                taylor[p, j] += factor * series[p-1]
            end
        end
    end
    return weights
end

# Adds multiples of the divided difference on 7 consecutive knots, the first of them
# `first_node`, to the first two Taylor coefficients
function _add_divided_difference!(weights::KnotWeights{W}, first_node::Int,
                                  slope_factor::W, half_curvature_factor::W) where {W}
    z = weights.distances
    nodes = first_node:first_node+6
    for j in nodes
        product = one(W)
        for k in nodes
            if k != j
                product *= z[j] - z[k]
            end
        end
        weights.taylor[1, j] += slope_factor / product
        weights.taylor[2, j] += half_curvature_factor / product
    end
    return weights
end

# The weights of the Taylor coefficients at knot `i` of the axis `knots` for `kernel`, which
# has `m` derivatives at the knots
function _knot_weights!(weights::KnotWeights{W}, knots::AbstractVector, i::Int,
                        kernel::Symbol, ::Val{m}) where {W,m}
    z = weights.distances
    center = div(length(z) + 1, 2)
    # the local spacing: half the distance between the two neighbouring knots
    next = _knot_distance(W, knots, i, i + 1)
    previous = _knot_distance(W, knots, i, i - 1)
    spacing = (next - previous) / 2
    weights.spacing[] = spacing
    for j in eachindex(z)
        z[j] = _knot_distance(W, knots, i, i + j - center) / spacing
        # that of the knot itself is infinite and never read
        weights.inverses[j] = inv(z[j])
    end

    fill!(weights.taylor, zero(W))
    if kernel === :n5
        outer = W(N5_HALF_CURVATURE_OUTER)
        _add_difference_formulas!(weights, 3, Val(m))
        _add_divided_difference!(weights, 1, -W(N5_SLOPE_OUTER), outer)
        _add_divided_difference!(weights, 2, zero(W), W(N5_HALF_CURVATURE_CENTRAL))
        _add_divided_difference!(weights, 3, W(N5_SLOPE_OUTER), outer)
    else
        # on every knot of the work arrays
        _add_difference_formulas!(weights, center - 1, Val(m))
        if kernel === :c7 || kernel === :c9 || kernel === :c13
            _add_smoothing!(weights, Val(m))
        end
    end
    return weights
end

# The matrix of `_hermite_matrix` for polynomials differentiated `derivative` times in s
function _differentiated_hermite_matrix(::Type{W}, m::Int, derivative::Int) where {W}
    hermite = HERMITE_MATRICES[m]
    n_poly = 2 * m + 2
    matrix = zeros(W, n_poly, n_poly)
    for power in derivative:n_poly-1
        factor = prod(power-derivative+1:power; init = 1)
        for c in 1:n_poly
            matrix[power-derivative+1, c] = factor * hermite[power+1, c]
        end
    end
    return matrix
end

# The weight table of the interval of width `h` between the knots with weights `left` and
# `right`: one row per stencil node and one column per power of s - 1/2, where s in [0, 1]
# is the position within the interval. The left knot is node M
# of the stencil; its weights cover the nodes 1 to 2M - 1 and those of the right knot the
# nodes 2 to 2M. `hermite` is the matrix of `_differentiated_hermite_matrix`.
function _knot_table(::Type{T}, left::KnotWeights{W}, right::KnotWeights{W}, h::W,
                     hermite::Matrix{W}, ::Val{m}) where {T,W,m}
    n_nodes = size(left.taylor, 2) + 1
    M = div(n_nodes, 2)
    n_poly = 2 * m + 2
    table = zeros(T, n_nodes, n_poly)
    # from the units of each knot to those of the interval
    ratio_left = h / left.spacing[]
    ratio_right = h / right.spacing[]
    @inbounds for power in 1:n_poly
        for j in 1:n_nodes
            # the value of node j at the two ends, one at its own knot
            coefficient = zero(W)
            if j == M
                coefficient += hermite[power, 1]
            elseif j == M + 1
                coefficient += hermite[power, m+2]
            end
            # and the derivatives, by Horner's scheme in the ratios
            if j < n_nodes
                sum_left = zero(W)
                for k in m:-1:1
                    sum_left = (sum_left + hermite[power, k+1] * left.taylor[k, j]) *
                               ratio_left
                end
                coefficient += sum_left
            end
            if j > 1
                sum_right = zero(W)
                for k in m:-1:1
                    sum_right = (sum_right + hermite[power, m+k+2] * right.taylor[k, j-1]) *
                                ratio_right
                end
                coefficient += sum_right
            end
            table[j, power] = T(coefficient)
        end
    end
    return table
end

"""
    _knot_weight_tables!(weight_coeffs, knots, kernel, derivative, intervals)

Compute the weight tables of `kernel`, one of `:n4`, `:n5`, `:n7`, `:n9`, `:c7`, `:c9` and
`:c13`, for the intervals listed in `intervals` on the axis `knots` (the original knots,
without ghosts) and store them in `weight_coeffs`; the other entries are left as they are.

The tables have the layout of those of the `b` kernels (see `_b_weight_tables!`), with one
row per stencil node and one column per power, but the powers are those of s - 1/2, where s
in [0, 1] is the position within the interval (see `_table_origin`).
The factor (1/h)^derivative is applied at evaluation. A table depends only on the knots
around its interval.
"""
function _knot_weight_tables!(weight_coeffs::Vector{Matrix{T}}, knots::AbstractVector{T},
                              kernel::Symbol, derivative::Int,
                              intervals::AbstractVector{Int}) where {T<:AbstractFloat}
    # the number of derivatives as a type, so that the loops over them are unrolled
    m = Val(KNOT_DERIVATIVES[kernel])
    return _knot_weight_tables!(weight_coeffs, knots, kernel, derivative, intervals, m)
end

function _knot_weight_tables!(weight_coeffs::Vector{Matrix{T}}, knots::AbstractVector{T},
                              kernel::Symbol, derivative::Int,
                              intervals::AbstractVector{Int},
                              ::Val{m}) where {T<:AbstractFloat,m}
    W = _knot_weight_type(T)
    M, _ = nonuniform_b_params(kernel)
    hermite = _differentiated_hermite_matrix(W, m, derivative)
    left = KnotWeights{W}(M, m)
    right = KnotWeights{W}(M, m)
    # the knot whose weights `right` holds; none yet
    right_knot = 0
    for k in intervals
        if right_knot == k
            # the right end of the previous interval is the left end of this one
            left, right = right, left
        else
            _knot_weights!(left, knots, k, kernel, Val(m))
        end
        _knot_weights!(right, knots, k + 1, kernel, Val(m))
        right_knot = k + 1
        h = W(knots[k+1]) - W(knots[k])
        weight_coeffs[k] = _knot_table(T, left, right, h, hermite, Val(m))
    end
    return weight_coeffs
end

# The weight tables of any kernel in `TABLE_KERNELS`: closed form for the kernels in
# `KNOT_DERIVATIVES`, by projection for the others
function _nonuniform_weight_tables!(weight_coeffs, knots, kernel::Symbol, derivative::Int,
                                    intervals)
    if haskey(KNOT_DERIVATIVES, kernel)
        return _knot_weight_tables!(weight_coeffs, knots, kernel, derivative, intervals)
    end
    return _b_weight_tables!(weight_coeffs, knots, kernel, derivative, intervals)
end