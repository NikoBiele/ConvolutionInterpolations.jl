"""
    extrapolate_point(etp::ConvolutionExtrapolation{T,N,ITPT,ET,O},
                      x::NTuple{N,Number}) where {T,N,ITPT,ET,O}

Apply the appropriate extrapolation technique for a point outside the interpolation domain.

# Arguments
- `etp::ConvolutionExtrapolation`: The extrapolation object
- `x::NTuple{N,Number}`: The coordinates outside the interpolation domain

# Returns
- The extrapolated value at the given point

# Details
This function handles extrapolation for points outside the domain using different strategies
based on the extrapolation type. It first determines which dimensions need extrapolation by
comparing each coordinate to the valid interpolation domain boundaries.

For each dimension requiring extrapolation, the function records:
- The clamped coordinate value (at the boundary)
- The direction of extrapolation (-1 for left boundary, 1 for right boundary)

The function then applies one of the following extrapolation techniques:

## Line Extrapolation
For points outside the domain, computes high-order accurate gradients at the nearest
boundary point and performs linear extrapolation using the formula:
```
value = f(boundary_point) + ∑ gradient[d] * (x[d] - boundary_point[d])
```
This provides a first-order continuous extension beyond the boundaries.

## Flat Extrapolation
Returns the value at the nearest boundary point without modification:
```
value = f(boundary_point)
```
This creates a constant extension beyond the boundaries.
"""
@inline function extrapolate_point(etp::ConvolutionExtrapolation{T,1,ITPT,ET},
                                   x::Number) where
                        {T<:AbstractFloat,ITPT,ET<:AbstractExtrapolation}
    itp = etp.itp
    knots = itp.knots

    # Determine which dimensions need extrapolation
    clamped_x = zero(T)
    needs_extrapolation = false
    
    lo = etp.lo[1]; hi = etp.hi[1]
    if x < lo
        clamped_x = lo
        needs_extrapolation = true
    elseif x > hi
        clamped_x = hi
        needs_extrapolation = true
    else
        clamped_x = x
    end
    
    if !needs_extrapolation
        return itp(x)
    end
        
    # Handle different extrapolation types
    if ET === Line
        # 2-point directional derivative: 2 evaluations total regardless of dimension
        dx = x - clamped_x
        dist_sq = dx^2

        if dist_sq < eps(T)
            return itp(clamped_x)
        end

        # Step inward along the extrapolation direction
        h_min = itp.h[1]
        ε = h_min / T(100)
        dist = sqrt(dist_sq)
        x_inward = clamped_x - ε * dx / dist

        f_boundary = itp(clamped_x)
        f_inward = itp(x_inward)
        slope = (f_boundary - f_inward) / ε

        return f_boundary + slope * dist
        
    elseif ET === Flat
        # Simply return the value at the boundary
        return itp(clamped_x)
        
    else # if etp.et == :throw
        throw(DomainError(x, "the point lies outside the grid; set extrap = :line, " *
                             ":flat, :natural or :periodic to extrapolate."))
    end
end

# >1d case
@inline function extrapolate_point(etp::ConvolutionExtrapolation{T,N,ITPT,ET},
                                   x::NTuple{N,Number}) where
                        {T<:AbstractFloat,N,ITPT,ET<:AbstractExtrapolation}
    itp = etp.itp
    knots = itp.knots

    # Determine which dimensions need extrapolation
    needs_extrapolation = false
    
    clamped_x = ntuple(N) do d
        lo = etp.lo[d]; hi = etp.hi[d]
        if x[d] < lo
            lo
        elseif x[d] > hi
            hi
        else
            x[d]
        end
    end
    for d in 1:N
        lo, hi = _domain_bounds(itp, d)
        if x[d] < lo
            needs_extrapolation = true
            break
        elseif x[d] > hi
            needs_extrapolation = true
            break
        end
    end

    if !needs_extrapolation
        return itp(x...)
    end
        
    # Handle different extrapolation types
    if ET === Line
        # 2-point directional derivative: 2 evaluations total regardless of dimension
        dx = ntuple(d -> x[d] - clamped_x[d], N)
        dist_sq = sum(d -> dx[d]^2, 1:N)

        if dist_sq < eps(T)
            return itp(clamped_x...)
        end

        # Step inward along the extrapolation direction
        h_min = minimum(d -> itp.h[d], 1:N)
        ε = h_min / T(100)
        dist = sqrt(dist_sq)
        x_inward = ntuple(d -> clamped_x[d] - ε * dx[d] / dist, N)

        f_boundary = itp(clamped_x...)
        f_inward = itp(x_inward...)
        slope = (f_boundary - f_inward) / ε

        return f_boundary + slope * dist
        
    elseif ET === Flat
        # Simply return the value at the boundary
        return itp(clamped_x...)
        
    else # if etp.et == :throw
        throw(DomainError(x, "the point lies outside the grid; set extrap = :line, :flat " *
                             "or :natural to extrapolate."))
    end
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