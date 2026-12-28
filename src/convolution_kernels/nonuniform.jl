# ============================================================
# Grid uniformity check
# ============================================================

"""
    is_uniform_grid(knots::AbstractVector)

Check whether a 1D knot vector is uniformly spaced, to within the rounding of its own
floating-point type.

Each knot carries a rounding error of up to about `eps(F)` times its magnitude, with `F` the
floating-point type of the knots, so on a grid that is as uniform as `F` can express, two
spacings can still differ by a few times `eps(F) * max(|first|, |last|)`. A knot vector is
uniform when every spacing is within 16 times that of the first spacing. The tolerance
therefore follows the type: a `Float32` vector is judged by `Float32` rounding and a
`BigFloat` vector by the precision it was created with. A range is uniform by construction.
A vector with fewer than two knots, or whose first two knots coincide, is not uniform.
"""
function is_uniform_grid(knots::AbstractVector)
    knots isa AbstractRange && return true    # ranges are uniform by construction
    n = length(knots)
    n < 2 && return false                     # no spacing to compare
    F = typeof(float(first(knots)))           # floating-point type of the knots
    # magnitude that sets the rounding
    scale = max(abs(F(first(knots))), abs(F(last(knots))))
    tol = 16 * eps(F) * scale                 # largest spacing difference rounding explains
    h0 = F(knots[2]) - F(knots[1])            # the first spacing, the reference
    abs(h0) <= tol && return false            # coinciding knots
    for i in 2:n-1
        h_i = F(knots[i+1]) - F(knots[i])     # spacing i
        if abs(h_i - h0) > tol
            return false
        end
    end
    return true
end

"""
    _kernels_for_grid(kernels, is_nonuniform)

The kernel that evaluates each axis, chosen by the grid. `:a3`, `:a4`, `:b5`, `:b7` and
`:b9` have a form of their own for nonuniform grids, `:n3`, `:n4`, `:n5`, `:n7` and `:n9`.
Either name may be given: a grid with a nonuniform axis takes the nonuniform form on every
axis, and a grid without one takes the uniform kernel, which has the faster evaluator. Every
other kernel is returned as it is.

On a uniform axis `:n3`, `:n4` and `:n5` equal `:a3`, `:a4` and `:b5`. `:n7` and `:n9` do not
equal `:b7` and `:b9`: they reproduce polynomials to a higher degree.
"""
function _kernels_for_grid(kernels::NTuple{N,Symbol}, is_nonuniform::Bool) where {N}
    if is_nonuniform
        return map(_nonuniform_form, kernels)
    end
    return map(_uniform_form, kernels)
end

# The form of a kernel on a nonuniform grid
function _nonuniform_form(kernel::Symbol)
    if kernel === :a3
        return :n3
    elseif kernel === :a4
        return :n4
    elseif kernel === :b5
        return :n5
    elseif kernel === :b7
        return :n7
    elseif kernel === :b9
        return :n9
    end
    return kernel
end

# The kernel of uniform grids that a nonuniform form belongs to
function _uniform_form(kernel::Symbol)
    if kernel === :n3
        return :a3
    elseif kernel === :n4
        return :a4
    elseif kernel === :n5
        return :b5
    elseif kernel === :n7
        return :b7
    elseif kernel === :n9
        return :b9
    end
    return kernel
end

# Whether a kernel with weight tables takes the tables of its uniform kernel on a uniform
# axis of a grid that also has nonuniform axes. :n7 and :n9 do not: they differ from :b7 and
# :b9 on a uniform axis, so they keep their own tables on every axis.
function _has_uniform_tables(kernel::Symbol)
    return kernel in TABLE_KERNELS && kernel !== :n7 && kernel !== :n9
end

# ============================================================
# Nonuniform cubic weights (Keys-like, Catmull-Rom equivalent)
# ============================================================

"""
    nonuniform_cubic_weights(x_local, h_m1, h_0, h_1)

Compute 4 cubic interpolation weights for nonuniform grid spacing.

# Arguments
- `x_local`: position within interval [0, h_0] (distance from left node)
- `h_m1`: spacing to the left of the interval (x_0 - x_{-1})
- `h_0`: width of the current interval (x_1 - x_0)
- `h_1`: spacing to the right of the interval (x_2 - x_1)

# Returns
Tuple `(w_m1, w_0, w_1, w_2)` of weights for the 4-point stencil
{x_{-1}, x_0, x_1, x_2}.

# Properties
- Cardinal: w_j(0) = δ_{j,0} and w_j(h_0) = δ_{j,1}
- Partition of unity: Σ w_j = 1
- Exact for polynomials up to degree 2 (O(h³) convergence)
- Recovers Keys' kernel (a=-1/2) when h_m1 = h_0 = h_1
"""
@inline function nonuniform_cubic_weights(s::T, hm::T, h0::T, hp::T) where T
    # Precompute common terms
    s_minus_h0 = s - h0           # (x - h_0), negative in [0, h_0)
    s2 = s * s
    
    # w_{-1}: outermost left weight
    w_m1 = -s * s_minus_h0 * s_minus_h0 / (h0 * hm * (h0 + hm))
    
    # w_2: outermost right weight  
    w_2 = s2 * s_minus_h0 / (h0 * hp * (h0 + hp))
    
    # w_0: left interior weight
    numer_0 = -h0*h0*hm - h0*h0*s - h0*hp*hm - h0*hp*s + h0*s2 + hp*s2 + hm*s2
    w_0 = s_minus_h0 * numer_0 / (h0*h0 * hm * (h0 + hp))
    
    # w_1: right interior weight
    numer_1 = -h0*h0*s - h0*hp*hm - 2*h0*hp*s - h0*hm*s + h0*s2 + hp*s2 + hm*s2
    w_1 = -s * numer_1 / (h0*h0 * hp * (h0 + hm))
    
    return (w_m1, w_0, w_1, w_2)
end