# Weight tables of the nonuniform kernels :n4 and :n5, the forms that :a4 and :b5 take on a
# nonuniform grid. No linear system is solved: every weight is a closed-form expression in
# the distances between knots.
#
# On a uniform grid the interpolant of :a4 is, between two knots, the cubic with the data
# values and the slopes at its ends, and that of :b5 the quintic with the values, the slopes
# and the curvatures. The slopes and curvatures at a knot are finite differences of the data
# around it, whose weights are the derivatives of the kernel at the integers. A nonuniform
# grid keeps this construction and adjusts the finite differences:
#
#   - :n4 takes the slope from the difference formula on 5 knots, exact to degree 4.
#   - :n5 takes slope and curvature from the difference formulas on 7 knots, exact to degree
#     6, and adds multiples of the divided differences on the three groups of 7 consecutive
#     knots among the 9 around the knot. A divided difference on 7 knots is zero for every
#     polynomial of degree 5, so the sum stays exact to degree 5. The multiples are those
#     that make the sum the finite difference of :b5 on a uniform grid.
#
# The two intervals that meet at a knot use the same slope and curvature there, so the
# interpolant is C1 for :n4 and C2 for :n5 on every grid.

# The multiples of the divided differences of :n5, for distances in units of the local
# spacing: the slope takes minus the first, none and plus the first of the left, central and
# right group, the curvature takes the second, the third and the second.
const N5_SLOPE_OUTER = -87//64
const N5_CURVATURE_OUTER = -87//8
const N5_CURVATURE_CENTRAL = 91//4

# The kernels of nonuniform grids whose weights are tabulated per interval
const TABLE_KERNELS = (:n4, :n5, :b7, :b9, :b11, :b13)

# The type the tables are computed in: Float64 for Float32 and Float64 knots, and the type
# of the knots for any other, BigFloat among them
_knot_weight_type(::Type{T}) where {T<:Union{Float32,Float64}} = Float64
_knot_weight_type(::Type{T}) where {T<:AbstractFloat} = T

# Work arrays for one knot of a kernel with stencil half-width M: the distances of the
# 2M - 1 knots around it, in units of the local spacing `spacing[]`, and the weights of
# these knots in the slope and the curvature, in the same units
struct KnotWeights{W<:AbstractFloat}
    distances::Vector{W}
    slope::Vector{W}
    curvature::Vector{W}
    spacing::Base.RefValue{W}
end

function KnotWeights{W}(M::Int) where {W}
    n = 2 * M - 1
    return KnotWeights{W}(zeros(W, n), zeros(W, n), zeros(W, n), Ref(one(W)))
end

# Position of knot `idx` of an axis in the type W. Indices below 1 and above the length are
# the ghost knots, which continue the axis with the spacing of its end interval.
@inline function _knot_position(::Type{W}, knots::AbstractVector, idx::Int) where {W}
    n = length(knots)
    if idx < 1
        first_knot = W(knots[1])
        return first_knot - (1 - idx) * (W(knots[2]) - first_knot)
    elseif idx > n
        last_knot = W(knots[n])
        return last_knot + (idx - n) * (last_knot - W(knots[n-1]))
    end
    return W(knots[idx])
end

# The difference formulas for slope and curvature on the `half` knots on either side of the
# knot and the knot itself, exact to degree 2 half: the first and second derivatives, at the
# knot, of the Lagrange polynomials on these knots
function _add_difference_formulas!(weights::KnotWeights{W}, half::Int) where {W}
    z = weights.distances
    center = div(length(z) + 1, 2)
    nodes = center-half:center+half

    sum_inverse = zero(W)
    sum_inverse_squared = zero(W)
    for k in nodes
        if k != center
            inverse = inv(z[k])
            sum_inverse += inverse
            sum_inverse_squared += inverse * inverse
        end
    end

    for j in nodes
        if j == center
            weights.slope[j] -= sum_inverse
            weights.curvature[j] += sum_inverse * sum_inverse - sum_inverse_squared
        else
            inverse = inv(z[j])
            slope = inverse
            for k in nodes
                if k != center && k != j
                    slope *= z[k] / (z[k] - z[j])
                end
            end
            weights.slope[j] += slope
            weights.curvature[j] -= 2 * slope * (sum_inverse - inverse)
        end
    end
    return weights
end

# Adds `slope_factor` times the divided difference on 7 consecutive knots, the first of them
# `first_node`, to the slope, and `curvature_factor` times it to the curvature
function _add_divided_difference!(weights::KnotWeights{W}, first_node::Int,
                                  slope_factor::W, curvature_factor::W) where {W}
    z = weights.distances
    nodes = first_node:first_node+6
    for j in nodes
        product = one(W)
        for k in nodes
            if k != j
                product *= z[j] - z[k]
            end
        end
        weights.slope[j] += slope_factor / product
        weights.curvature[j] += curvature_factor / product
    end
    return weights
end

# Slope and curvature weights at knot `i` of the axis `knots` for `kernel`, :n4 or :n5
function _knot_weights!(weights::KnotWeights{W}, knots::AbstractVector, i::Int,
                        kernel::Symbol) where {W}
    center = div(length(weights.distances) + 1, 2)
    x_i = _knot_position(W, knots, i)
    # the local spacing: half the distance between the two neighbouring knots
    spacing = (_knot_position(W, knots, i + 1) - _knot_position(W, knots, i - 1)) / 2
    weights.spacing[] = spacing
    for j in eachindex(weights.distances)
        weights.distances[j] = (_knot_position(W, knots, i + j - center) - x_i) / spacing
    end

    fill!(weights.slope, zero(W))
    fill!(weights.curvature, zero(W))
    if kernel === :n4
        _add_difference_formulas!(weights, 2)
    else
        _add_difference_formulas!(weights, 3)
        _add_divided_difference!(weights, 1, -W(N5_SLOPE_OUTER), W(N5_CURVATURE_OUTER))
        _add_divided_difference!(weights, 2, zero(W), W(N5_CURVATURE_CENTRAL))
        _add_divided_difference!(weights, 3, W(N5_SLOPE_OUTER), W(N5_CURVATURE_OUTER))
    end
    return weights
end

# Coefficients, in powers of s in [0, 1], of the cubic with the values f0 and f1, and the
# slopes d0 and d1, at the ends of the interval
@inline function _hermite_cubic(f0::W, d0::W, f1::W, d1::W) where {W}
    rise = f1 - f0
    return (f0, d0, 3 * rise - 2 * d0 - d1, d0 + d1 - 2 * rise)
end

# The same for the quintic that also has the curvatures e0 and e1
@inline function _hermite_quintic(f0::W, d0::W, e0::W, f1::W, d1::W, e1::W) where {W}
    rise = f1 - f0
    return (f0, d0, e0 / 2,
            10 * rise - 6 * d0 - 4 * d1 - (3 * e0 - e1) / 2,
            8 * d0 + 7 * d1 - 15 * rise + (3 * e0 - 2 * e1) / 2,
            6 * rise - 3 * (d0 + d1) - (e0 - e1) / 2)
end

# The weight table of the interval of width `h` between the knots with weights `left` and
# `right`: one row per stencil node, one column per power of s, differentiated `derivative`
# times in s. The left knot is node M of the stencil; its weights cover the nodes 1 to
# 2M - 1 and those of the right knot the nodes 2 to 2M.
function _knot_table(::Type{T}, left::KnotWeights{W}, right::KnotWeights{W}, h::W,
                     kernel::Symbol, derivative::Int) where {T,W}
    M = div(length(left.slope) + 1, 2)
    n_poly = kernel === :n4 ? 4 : 6
    table = zeros(T, 2 * M, n_poly)
    # from the units of each knot to those of the interval
    scale_left = h / left.spacing[]
    scale_right = h / right.spacing[]
    for j in 1:2*M
        f0 = W(j == M)
        f1 = W(j == M + 1)
        d0 = e0 = d1 = e1 = zero(W)
        if j < 2 * M
            d0 = left.slope[j] * scale_left
            e0 = left.curvature[j] * scale_left^2
        end
        if j > 1
            d1 = right.slope[j-1] * scale_right
            e1 = right.curvature[j-1] * scale_right^2
        end
        if kernel === :n4
            _store_derivative!(table, j, _hermite_cubic(f0, d0, f1, d1), derivative)
        else
            _store_derivative!(table, j, _hermite_quintic(f0, d0, e0, f1, d1, e1),
                               derivative)
        end
    end
    return table
end

# Row `j` of `table`: the polynomial with coefficients `c`, differentiated `derivative`
# times
@inline function _store_derivative!(table::Matrix{T}, j::Int, c::NTuple{L,W},
                                    derivative::Int) where {T,L,W}
    for power in derivative:L-1
        factor = 1
        for r in 0:derivative-1
            factor *= power - r
        end
        table[j, power-derivative+1] = T(c[power+1] * factor)
    end
    return table
end

"""
    _knot_weight_tables!(weight_coeffs, knots, kernel, derivative, intervals)

Compute the weight tables of `kernel`, `:n4` or `:n5`, for the intervals listed in
`intervals` on the axis `knots` (the original knots, without ghosts) and store them in
`weight_coeffs`; the other entries are left as they are.

The tables have the layout of those of the `b` kernels (see `_b_weight_tables!`): one row
per stencil node and one column per power of the position s in [0, 1] within the interval.
The factor (1/h)^derivative is applied at evaluation. A table depends only on the knots
around its interval.
"""
function _knot_weight_tables!(weight_coeffs::Vector{Matrix{T}}, knots::AbstractVector{T},
                              kernel::Symbol, derivative::Int,
                              intervals::AbstractVector{Int}) where {T<:AbstractFloat}
    W = _knot_weight_type(T)
    M, _ = nonuniform_b_params(kernel)
    left = KnotWeights{W}(M)
    right = KnotWeights{W}(M)
    # the knot whose weights `right` holds; none yet
    right_knot = 0
    for k in intervals
        if right_knot == k
            # the right end of the previous interval is the left end of this one
            left, right = right, left
        else
            _knot_weights!(left, knots, k, kernel)
        end
        _knot_weights!(right, knots, k + 1, kernel)
        right_knot = k + 1
        h = W(knots[k+1]) - W(knots[k])
        weight_coeffs[k] = _knot_table(T, left, right, h, kernel, derivative)
    end
    return weight_coeffs
end

# The weight tables of any kernel in `TABLE_KERNELS`: closed form for :n4 and :n5, by
# projection for the others
function _nonuniform_weight_tables!(weight_coeffs, knots, kernel::Symbol, derivative::Int,
                                    intervals)
    if kernel === :n4 || kernel === :n5
        return _knot_weight_tables!(weight_coeffs, knots, kernel, derivative, intervals)
    end
    return _b_weight_tables!(weight_coeffs, knots, kernel, derivative, intervals)
end