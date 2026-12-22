# The value of an interpolant and its first derivatives at one point, for the rules of the
# automatic-differentiation packages. The derivatives are those of the function that the
# extrapolation wrapper evaluates, so outside the grid they follow from the extrapolation
# rule itself: zero along a dimension that `Flat` clamps, the slope of the straight line
# for `Line`. This differs from the calculus operators, which apply the rule to each
# derivative.
#
# The coordinates may be any real numbers. Every evaluation of an interpolant goes through
# `_value_at`, which for plain numbers is the call itself. A package extension gives it a
# method for its own number type (the dual numbers of ForwardDiff), and the functions here
# then run on those numbers as well, which is what gives second derivatives.

"""
    _value_at(itp::ConvolutionInterpolation, c::Tuple)

The interpolant `itp`, without extrapolation wrapper, evaluated at the point `c` inside its
grid. For plain numbers this is `itp(c...)`; package extensions add methods for the number
types of automatic differentiation.
"""
@inline _value_at(itp::ConvolutionInterpolation, c::Tuple) = itp(c...)

# The derivative orders held by a `DerivativeOrder`, each raised by one
_all_raised(::DerivativeOrder{DO}) where {DO} = map(order -> order + 1, DO)

# The interpolant `itp` differentiated once more along each dimension in turn: a tuple with
# one derivative interpolant per dimension. Generated, so that the type of the tuple
# follows from the type of `itp`. Nothing is checked.
@generated function _raised_along_each(itp::ConvolutionInterpolation{T,N}) where {T,N}
    entries = [:(_raise_derivative(itp, Val($d))) for d in 1:N]
    return :(tuple($(entries...)))
end

# The same after one check for all dimensions, since this runs at every evaluation: the
# interpolant can share its coefficients and every raised order is within the range of its
# kernel (see `_check_derivative_change`), an `ArgumentError` otherwise.
function _first_derivatives(itp::ConvolutionInterpolation{T,N}) where {T,N}
    orders = itp.derivative_order
    if orders isa DerivativeOrder
        _check_derivative_change(itp, _all_raised(orders))
    else
        # an antiderivative interpolant: refused for what it is, whatever the orders
        _check_derivative_change(itp, ntuple(_ -> 0, Val(N)))
    end
    return _raised_along_each(itp)
end

# The point `x` with every coordinate moved to the nearest one inside the grid of `etp`
function _clamp_to_grid(etp::ConvolutionExtrapolation{T,N},
                        x::NTuple{N,Real}) where {T,N}
    return ntuple(d -> clamp(x[d], etp.lo[d], etp.hi[d]), Val(N))
end

# Whether the point `x` lies outside the grid of `etp` in dimension `d`
function _is_outside(etp::ConvolutionExtrapolation, x::Tuple, d::Int)
    return x[d] < etp.lo[d] || x[d] > etp.hi[d]
end

"""
    _value_and_gradient(etp::ConvolutionExtrapolation, x::NTuple{N,Real})

The value of `etp` at the point `x` and its first derivative along every dimension there,
as `(value, gradient)` with `gradient` a tuple of one entry per dimension. For data with
components every entry has the type of the value.

Inside the grid the derivatives are those of the interpolant, evaluated on its
coefficients. Outside they are the derivatives of what the extrapolation rule returns:
`Flat` gives zero along every dimension in which the point is outside, `Periodic` the
derivatives at the point moved into the grid, `Line` the derivatives of its straight
continuation, and `Throw` throws its `DomainError`.

An `ArgumentError` is thrown where the derivative interpolants do not exist: on a grid
with a nonuniform axis, for a Gaussian or an antiderivative interpolant, and for a kernel
without a further derivative (see `_check_derivative_change`).
"""
function _value_and_gradient(etp::ConvolutionExtrapolation{T,N},
                             x::NTuple{N,Real}) where {T,N}
    partials = _first_derivatives(etp.itp)
    # inside the grid, with the tolerance of the wrapper's own call
    inside = true
    for d in 1:N
        if x[d] > etp.hi[d] + etp.tol[d] || x[d] < etp.lo[d] - etp.tol[d]
            inside = false
        end
    end
    if inside
        c = _clamp_to_grid(etp, x)
        return _value_at(etp.itp, c), map(partial -> _value_at(partial, c), partials)
    end
    return _value_and_gradient_outside(etp, etp.et, partials, x)
end

# Outside the grid, every rule without a method of its own: the point is refused, as by
# the wrapper's call
function _value_and_gradient_outside(etp::ConvolutionExtrapolation, ::AbstractExtrapolation,
                                     partials::Tuple, x::Tuple)
    throw(DomainError(x, "the point lies outside the grid; set extrap = :line, :flat, " *
                         ":natural or :periodic to extrapolate."))
end

# Outside the grid with `Flat`: the value at the nearest point of the grid. It does not
# change along a dimension in which the point is outside, so the derivative is zero there;
# along the other dimensions it is the derivative at that nearest point.
function _value_and_gradient_outside(etp::ConvolutionExtrapolation{T,N}, ::Flat,
                                     partials::Tuple, x::NTuple{N,Real}) where {T,N}
    c = _clamp_to_grid(etp, x)
    at_c = map(partial -> _value_at(partial, c), partials)
    gradient = ntuple(Val(N)) do d
        if _is_outside(etp, x, d)
            return zero(at_c[d])
        end
        return at_c[d]
    end
    return _value_at(etp.itp, c), gradient
end

# Outside the grid with `Periodic`: value and derivatives at the point moved into the grid
# by whole periods
function _value_and_gradient_outside(etp::ConvolutionExtrapolation{T,N}, ::Periodic,
                                     partials::Tuple, x::NTuple{N,Real}) where {T,N}
    w = ntuple(d -> _wrap_periodic(x[d], etp.lo[d], etp.hi[d], etp.period[d]), Val(N))
    return _value_at(etp.itp, w), map(partial -> _value_at(partial, w), partials)
end

# Outside the grid with `Line`. The wrapper returns f(c) + rise, with c the nearest point of
# the grid, dx the offset from it to the point, and rise = (f(c) - f(p)) / tau taken between
# c and the point p = c - tau * dx just inside (see `_extrapolate_line`). The step tau is
# inversely proportional to dx[m], with m the dimension that `_line_step` returns, and does
# not depend on the other entries of dx. The derivatives are:
#   along a dimension j in which the point is outside (c fixed, dx changes):
#       df/dx_j(p), and for j = m also (rise - along) / dx[m], since tau changes too,
#       with along = the sum over the dimensions of df/dx_d(p) * dx[d]
#   along a dimension j in which it is inside (c and p move with the point):
#       df/dx_j(c) + (df/dx_j(c) - df/dx_j(p)) / tau
function _value_and_gradient_outside(etp::ConvolutionExtrapolation{T,N}, ::Line,
                                     partials::Tuple, x::NTuple{N,Real}) where {T,N}
    itp = etp.itp
    c = _clamp_to_grid(etp, x)
    dx = ntuple(d -> x[d] - c[d], Val(N))
    tau, m = _line_step(itp, dx)
    p = ntuple(d -> c[d] - tau * dx[d], Val(N))
    f_c = _value_at(itp, c)
    rise = (f_c - _value_at(itp, p)) / tau
    at_c = map(partial -> _value_at(partial, c), partials)
    at_p = map(partial -> _value_at(partial, p), partials)
    along = sum(ntuple(d -> at_p[d] * dx[d], Val(N)))
    gradient = ntuple(Val(N)) do d
        if !_is_outside(etp, x, d)
            return at_c[d] + (at_c[d] - at_p[d]) / tau
        elseif d == m
            return at_p[d] + (rise - along) / dx[m]
        end
        return at_p[d]
    end
    return f_c + rise, gradient
end