# The smoothing of :c7 and :c9 on nonuniform grids.
#
# Between two knots, :c7 and :c9 are built like :n7 and :n9: from the data values and the
# first m derivatives at both ends, with m = 3 and 4, where the derivatives are finite
# differences of the data on the 2m + 3 knots centered at the knot. That gives m continuous
# derivatives. The divided difference on these knots is zero for every polynomial of degree
# 2m + 1, the degree of the kernel, so any multiple of it can be added to the derivatives at
# the knot without losing the exactness to that degree. Here the multiples are those that
# make derivative m + 1 of the interpolant continuous as well.
#
# The multiples at a knot follow from three conditions, one for each jump of derivative
# m + 1 that the divided difference of this knot takes part in: at the knot before, at the
# knot itself and at the knot after. For :c7 they determine the three multiples. :c9 has
# four, and its slope is left as it is. The conditions then have a solution for all
# spacings, which is not so if one of the other three is left out instead. The solution is
# written out below, so no linear system is solved, and it depends only on the knots in the
# stencil of the knot.
#
# On a uniform grid the result is the uniform kernel :c7 or :c9.

# The factors of the end derivatives in the Taylor coefficient m + 1 of an interval's
# polynomial at one of its ends, without their signs: those of the derivatives 1 to m at the
# same end and at the other end
@inline _near_factors(::Val{3}) = (20, 10, 4)
@inline _near_factors(::Val{4}) = (70, 35, 15, 5)
@inline _far_factors(::Val{3}) = (15, 5, 1)
@inline _far_factors(::Val{4}) = (56, 21, 6, 1)

# The multiples of the divided difference in the Taylor coefficients 1 to m at a knot, from
# the three sums of `_add_smoothing!`. `l` and `r` are the spacings to the knots before and
# after, in units of the local spacing, where l + r = 2.
@inline function _smoothing_multiples(::Val{3}, l, r, from_left, at_knot, from_right)
    # the slope
    a1 = r^2 / (20 * l) * from_left - (l * r)^3 / 80 * at_knot -
         l^2 / (20 * r) * from_right
    # half the curvature
    a2 = r * (r - 2 * l) / (10 * l^2) * from_left -
         3 * (l * r)^2 * (r - l) / 80 * at_knot +
         l * (l - 2 * r) / (10 * r^2) * from_right
    # the third derivative divided by 6
    a3 = (l - 2 * r) / (4 * l^2) * from_left + 3 * (l * r)^2 / 16 * at_knot +
         (2 * l - r) / (4 * r^2) * from_right
    return (a1, a2, a3)
end

@inline function _smoothing_multiples(::Val{4}, l, r, from_left, at_knot, from_right)
    # half the curvature; the slope is left as it is
    a2 = -r^2 / (28 * l^2) * from_left - (l * r)^3 / 140 * at_knot -
         l^2 / (28 * r^2) * from_right
    # the third derivative divided by 6
    a3 = r * (2 * l - r) / (12 * l^3) * from_left -
         (l * r)^2 * (r - l) / 40 * at_knot +
         l * (l - 2 * r) / (12 * r^3) * from_right
    # the fourth derivative divided by 24
    a4 = (2 * r - l) / (4 * l^3) * from_left + 3 * (l * r)^2 / 20 * at_knot +
         (2 * l - r) / (4 * r^3) * from_right
    return (zero(a2), a2, a3, a4)
end

# Adds the multiples of the divided difference to the Taylor coefficients at a knot. It uses
# all knots of the work arrays `weights`, which hold the difference formulas of :n7 or :n9
# when this is called.
function _add_smoothing!(weights::KnotWeights{W}, ::Val{m}) where {W,m}
    z = weights.distances
    n = length(z)
    center = div(n + 1, 2)
    l = -z[center-1]
    r = z[center+1]

    # the polynomial that is zero at all knots but the two outermost: inner[p + 1] holds
    # its coefficient of x^p, up to p = m + 1
    inner = weights.inner
    fill!(inner, zero(W))
    inner[1] = one(W)
    @inbounds for k in 2:n-1
        for p in m+2:-1:2
            inner[p] = inner[p-1] - z[k] * inner[p]
        end
        inner[1] *= -z[k]
    end

    # the parts of the jumps of derivative m + 1, at the knot before, at this knot and at
    # the knot after, that go with the divided difference of this knot
    near = _near_factors(Val(m))
    far = _far_factors(Val(m))
    from_left = zero(W)
    at_knot = (z[n] - z[1]) * inner[m+2]
    from_right = zero(W)
    @inbounds for k in 1:m
        # Taylor coefficient k of that polynomial times x - z[1], and times x - z[n]
        left = inner[k] - z[1] * inner[k+1]
        right = inner[k] - z[n] * inner[k+1]
        # the signs that come from mirroring the axis
        sign_far = ifelse(isodd(k), -1, 1)
        sign_near = ifelse(isodd(k + m), -1, 1)
        from_left += sign_far * far[k] * l^k * left
        from_right += far[k] * r^k * right
        at_knot -= near[k] * (right / r^(m + 1 - k) + sign_near * left / l^(m + 1 - k))
    end
    multiples = _smoothing_multiples(Val(m), l, r, from_left, at_knot, from_right)

    # the divided difference: the weight of a knot is one over the product of its distances
    # to the others
    @inbounds for j in 1:n
        product = one(W)
        for k in 1:n
            if k != j
                product *= z[j] - z[k]
            end
        end
        for p in 1:m
            weights.taylor[p, j] += multiples[p] / product
        end
    end
    return weights
end