"""
    extrapolate_point(etp::ConvolutionExtrapolation, x)

The value of `etp` at a point `x` outside its grid, by its extrapolation rule. `x` is a
tuple with one coordinate per dimension, or a number in 1D.

With `c` the nearest point of the grid:
- `Flat` returns the value at `c`.
- `Line` continues the interpolant in a straight line from `c` to `x`, with the slope that
  it has at `c` in that direction, taken as a difference over a small step into the grid
  (see `_line_step`).
- `Periodic` moves the point into the grid by whole periods and evaluates there.
- `Throw` throws a `DomainError`.

A point inside the grid is evaluated as it is.
"""
@inline function extrapolate_point(etp::ConvolutionExtrapolation{T,1,ITPT,ET},
                                   x::Number) where
                        {T<:AbstractFloat,ITPT,ET<:AbstractExtrapolation}
    return extrapolate_point(etp, (x,))
end

# Any number of dimensions
@inline function extrapolate_point(etp::ConvolutionExtrapolation{T,N,ITPT,ET},
                                   x::NTuple{N,Number}) where
                        {T<:AbstractFloat,N,ITPT,ET<:AbstractExtrapolation}
    itp = etp.itp
    # the nearest point of the grid, and the offset from it to x
    c = _clamp_to_grid(etp, x)
    dx = ntuple(d -> x[d] - c[d], Val(N))
    if all(iszero, dx)
        return itp(x...)
    end

    if ET === Line
        return _extrapolate_line(itp, c, dx)
    elseif ET === Flat
        return itp(c...)
    else # Throw
        throw(DomainError(x, "the point lies outside the grid; set extrap = :line, " *
                             ":flat, :natural or :periodic to extrapolate."))
    end
end

# The straight continuation of the interpolant from the point `c` on the boundary of the
# grid to the point c + dx outside it. The slope is taken along dx, between c and the point
# c - tau * dx just inside the grid (see `_line_step`): two evaluations, whatever the
# number of dimensions, and no derivative interpolant, so it serves every kernel.
@inline function _extrapolate_line(itp::ConvolutionInterpolation, c::Tuple, dx::Tuple)
    tau, _ = _line_step(itp, dx)
    p = map((c_d, dx_d) -> c_d - tau * dx_d, c, dx)
    f_c = itp(c...)
    f_p = itp(p...)
    return f_c + (f_c - f_p) / tau
end

"""
    _line_step(itp, dx) -> (tau, m)

The step of the slope that `Line` extrapolation uses for a point at the offset `dx` from the
boundary of the grid. The slope is taken between the boundary and the point `tau * dx`
inside it, with `tau` such that this point is one hundredth of a boundary cell away along
the dimension `m` in which the offset is the largest number of boundary cells, and closer
along every other dimension.

Offsets are measured in cells, so the step follows the spacing of the grid and does not
depend on the units of any axis. At least one entry of `dx` must be nonzero.
"""
@inline function _line_step(itp::ConvolutionInterpolation{T,N}, dx::Tuple) where {T,N}
    # the offset along every dimension in boundary cells
    cells = ntuple(d -> abs(dx[d]) / _boundary_spacing(itp, d, dx[d] < 0), Val(N))
    m = 1
    for d in 2:N
        if cells[d] > cells[m]
            m = d
        end
    end
    return 1 / (100 * cells[m]), m
end

# The width of the first cell (`left = true`) or the last cell of dimension `d`
@inline function _boundary_spacing(itp::ConvolutionInterpolation, d::Int, left::Bool)
    # every axis of a uniform grid has one spacing
    if itp.nonuniform[d] === nothing
        return itp.h[d]
    end
    knots = itp.knots[d]
    # ghost knots on each side of the data
    ghosts = div(length(knots) - itp.domain_size[d], 2)
    if left
        return knots[2 + ghosts] - knots[1 + ghosts]
    end
    return knots[end - ghosts] - knots[end - ghosts - 1]
end

"""
    _wrap_periodic(x::Real, lo::T, hi::T, period::T) where {T}

Move a coordinate outside `[lo, hi]` into it by a whole number of periods, the smallest that
does: a point left of `lo` lands in the first period of the data, a point right of `hi` in
the last one. A coordinate inside is returned unchanged. `period` is at most `hi - lo`. The
coordinate may be of another real type than the bounds, such as the number types of
automatic differentiation; the shift by whole periods leaves its derivatives as they are.
"""
@inline function _wrap_periodic(x::Real, lo::T, hi::T, period::T) where {T}
    if x < lo
        y = x + ceil((lo - x) / period) * period
    elseif x > hi
        y = x - ceil((x - hi) / period) * period
    else
        y = x
    end
    # rounding can leave the moved point a few eps outside
    return clamp(y, lo, hi)
end

# Periodic extrapolation, 1D: the point is moved into the grid by whole periods and
# evaluated there
@inline function extrapolate_point(etp::ConvolutionExtrapolation{T,1,ITPT,Periodic},
                                   x::Number) where {T<:AbstractFloat,ITPT}
    return etp.itp(_wrap_periodic(T(x), etp.lo[1], etp.hi[1], etp.period[1]))
end

# Periodic extrapolation, N-D: every dimension is moved into the grid by its own period
@inline function extrapolate_point(etp::ConvolutionExtrapolation{T,N,ITPT,Periodic},
                                   x::NTuple{N,Number}) where {T<:AbstractFloat,N,ITPT}
    wrapped = ntuple(d -> _wrap_periodic(T(x[d]), etp.lo[d], etp.hi[d], etp.period[d]),
                     Val(N))
    return etp.itp(wrapped...)
end

"""
    _domain_bounds(itp, d) -> (lo, hi)

Return the valid interpolation bounds for dimension `d`: the first and last data knot. The
stored knots hold the same number of ghost knots on each side of the data, and that number
depends on the grid and the mode: none in lazy mode and for `:a0`/`:a1` on a uniform grid,
`eqs - 1` in eager mode on a uniform grid, `eqs` for a `b` kernel on a grid with a
nonuniform axis, and one for the other kernels there. It is therefore counted, from the
length of the knots and the number of data points, and not taken from `eqs`.
"""
@inline function _domain_bounds(itp::ConvolutionInterpolation, d)
    knots = itp.knots[d]
    # ghost knots on each side of the data
    ghosts = div(length(knots) - itp.domain_size[d], 2)
    return knots[1 + ghosts], knots[end - ghosts]
end