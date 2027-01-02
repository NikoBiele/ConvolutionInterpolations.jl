# The smoothing of :c7, :c9 and :c13 on nonuniform grids.
#
# Between two knots, :c7 and :c9 are built like :n7 and :n9: from the data values and the
# first m derivatives at both ends, with m = 3 and 4, where the derivatives are finite
# differences of the data on the 2m + 3 knots centered at the knot. :c13 is built in the
# same way, with m = 6. That gives m continuous derivatives. The divided difference on these
# knots is zero for every polynomial of degree 2m + 1, the degree of the kernel, so any
# multiple of it can be added to the derivatives at the knot without losing the exactness to
# that degree. Here the multiples are those that make derivative m + 1 of the interpolant
# continuous as well, and for :c13 derivative m + 2 too.
#
# The multiples at a knot follow from three conditions for each of these derivatives, one
# for each of its jumps that the divided difference of this knot takes part in: at the knot
# before, at the knot itself and at the knot after. For :c7 they determine the three
# multiples, and for :c13 the six. :c9 has four, and its slope is left as it is. The
# conditions then have a solution for all spacings, which is not so if one of the other
# three is left out instead. The solution is written out below, so no linear system is
# solved, and it depends only on the knots in the stencil of the knot.
#
# On a uniform grid the result is the uniform kernel :c7, :c9 or :c13.

# The derivatives that the smoothing makes continuous, for m derivatives at the knots
@inline _smoothed_derivatives(::Val{3}) = (Val(4),)
@inline _smoothed_derivatives(::Val{4}) = (Val(5),)
@inline _smoothed_derivatives(::Val{6}) = (Val(7), Val(8))

# The factors of the end derivatives 1 to m in the Taylor coefficient of a smoothed
# derivative, at the left end of an interval of width one: those of the derivatives at the
# same end and of those at the other end
@inline _near_factors(::Val{3}, ::Val{4}) = (-20, -10, -4)
@inline _near_factors(::Val{4}, ::Val{5}) = (-70, -35, -15, -5)
@inline _near_factors(::Val{6}, ::Val{7}) = (-924, -462, -210, -84, -28, -7)
@inline _near_factors(::Val{6}, ::Val{8}) = (4752, 2310, 1008, 378, 112, 21)
@inline _far_factors(::Val{3}, ::Val{4}) = (-15, 5, -1)
@inline _far_factors(::Val{4}, ::Val{5}) = (-56, 21, -6, 1)
@inline _far_factors(::Val{6}, ::Val{7}) = (-792, 330, -120, 36, -8, 1)
@inline _far_factors(::Val{6}, ::Val{8}) = (4257, -1815, 675, -207, 47, -6)

# The multiples of the divided difference in the Taylor coefficients 1 to m at a knot, from
# the sums of `_jump_sums` for every smoothed derivative. `l` and `r` are the spacings to
# the knots before and after, in units of the local spacing, where l + r = 2.
@inline function _smoothing_multiples(::Val{3}, l, r, sums)
    from_left, at_knot, from_right = sums[1]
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

@inline function _smoothing_multiples(::Val{4}, l, r, sums)
    from_left, at_knot, from_right = sums[1]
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

@inline function _smoothing_multiples(::Val{6}, l, r, sums)
    left7, knot7, right7 = sums[1]
    left8, knot8, right8 = sums[2]
    from_left = _multiples_from_side(l, r, left7, left8)
    at_knot = _multiples_at_knot(l, r, knot7, knot8)
    # the knot after is the knot before on the mirrored axis, where the odd derivatives
    # change sign
    from_right = _multiples_from_side(r, l, right7, right8)
    mirror = (-1, 1, -1, 1, -1, 1)
    return from_left .+ at_knot .+ mirror .* from_right
end

# The part of the six multiples of :c13 that comes from the jumps at the knot before, with
# `s7` and `s8` the sums of derivative 7 and 8 there
@inline function _multiples_from_side(l, r, s7, s8)
    a1 = 7 * r^4 * (3 * (4 * l + 3 * r) * s7 + 4 * s8) / (6336 * l)
    a2 = r^3 * (3 * (-64 * l^2 - l * r + 35 * r^2) * s7 +
                16 * (-4 * l + 3 * r) * s8) / (2112 * l^2)
    a3 = r^2 * ((48 * l^3 - 58 * l^2 * r - 47 * l * r^2 + 17 * r^3) * s7 +
                8 * (2 * l^2 - 4 * l * r + r^2) * s8) / (192 * l^3)
    a4 = r * (3 * (-64 * l^4 + 234 * l^3 * r + 26 * l^2 * r^2 - 121 * l * r^3 +
                   11 * r^4) * s7 +
              16 * (-4 * l^3 + 18 * l^2 * r - 12 * l * r^2 + r^3) * s8) / (576 * l^4)
    a5 = -(3 * (-4 * l^4 + 44 * l^3 * r - 34 * l^2 * r^2 - 36 * l * r^3 +
                11 * r^4) * s7 +
           4 * (-l^3 + 12 * l^2 * r - 18 * l * r^2 + 4 * r^3) * s8) / (64 * l^4)
    a6 = ((47 * l^3 - 149 * l^2 * r - 46 * l * r^2 + 66 * r^3) * s7 +
          16 * (l^2 - 4 * l * r + 2 * r^2) * s8) / (32 * l^4)
    return (a1, a2, a3, a4, a5, a6)
end

# The part of the six multiples of :c13 that comes from the jumps at the knot itself, with
# `s7` and `s8` the sums of derivative 7 and 8 there
@inline function _multiples_at_knot(l, r, s7, s8)
    p = l * r
    d = r - l
    a1 = 5 * p^6 * (3 * d * s7 - p * s8) / 25344
    a2 = p^5 * (12 * (36 - 35 * p) * s7 - 35 * p * d * s8) / 29568
    a3 = p^4 * (15 * d * (6 - 7 * p) * s7 - 7 * p * (4 - 5 * p) * s8) / 2688
    a4 = 5 * p^3 * (12 * (16 - 52 * p + 35 * p^2) * s7 -
                    7 * p * d * (2 - 5 * p) * s8) / 8064
    a5 = 5 * p^3 * (-3 * d * (32 - 35 * p) * s7 + 7 * p * (4 - 5 * p) * s8) / 1792
    a6 = 5 * p^3 * (12 * (8 - 7 * p) * s7 - 7 * p * d * s8) / 448
    return (a1, a2, a3, a4, a5, a6)
end

# The parts of the jumps of derivative `order`, at the knot before, at this knot and at the
# knot after, that go with the divided difference of this knot. `inner[p + 1]` is the
# coefficient of x^p in the polynomial that is zero at all knots but the two outermost, at
# the distances `z_first` and `z_last`.
@inline function _jump_sums(inner::Vector{W}, z_first::W, z_last::W, l::W, r::W, ::Val{m},
                            ::Val{order}) where {W,m,order}
    near = _near_factors(Val(m), Val(order))
    far = _far_factors(Val(m), Val(order))
    from_left = zero(W)
    at_knot = (z_last - z_first) * inner[order+1]
    from_right = zero(W)
    @inbounds for k in 1:m
        # Taylor coefficient k of that polynomial times x - z_first, and times x - z_last
        left = inner[k] - z_first * inner[k+1]
        right = inner[k] - z_last * inner[k+1]
        # the signs that come from mirroring the axis
        sign_far = ifelse(isodd(k), -1, 1)
        sign_near = ifelse(isodd(k + order), -1, 1)
        from_left += far[k] * l^k * left
        from_right += sign_far * far[k] * r^k * right
        at_knot += near[k] * (right / r^(order - k) - sign_near * left / l^(order - k))
    end
    return (from_left, at_knot, from_right)
end

# Adds the multiples of the divided difference to the Taylor coefficients at a knot. It uses
# all knots of the work arrays `weights`, which hold the difference formulas on these knots
# when this is called.
function _add_smoothing!(weights::KnotWeights{W}, ::Val{m}) where {W,m}
    z = weights.distances
    n = length(z)
    center = div(n + 1, 2)
    l = -z[center-1]
    r = z[center+1]

    # the polynomial that is zero at all knots but the two outermost: inner[p + 1] holds
    # its coefficient of x^p, up to the highest derivative that is smoothed
    inner = weights.inner
    fill!(inner, zero(W))
    inner[1] = one(W)
    @inbounds for k in 2:n-1
        for p in length(inner):-1:2
            inner[p] = inner[p-1] - z[k] * inner[p]
        end
        inner[1] *= -z[k]
    end

    sums = map(order -> _jump_sums(inner, z[1], z[n], l, r, Val(m), order),
               _smoothed_derivatives(Val(m)))
    multiples = _smoothing_multiples(Val(m), l, r, sums)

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