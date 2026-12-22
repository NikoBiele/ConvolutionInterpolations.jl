"""
    ConvolutionExtrapolation(itp::ConvolutionInterpolation, et::AbstractExtrapolation)

Wrap an interpolant with an extrapolation rule, so that it can be evaluated outside its
grid.

# Arguments
- `itp`: The `ConvolutionInterpolation` to extend
- `et`: The rule applied outside the grid: `Throw()`, `Flat()`, `Line()`, `Natural()` or
  `Periodic()`

# Returns
- `ConvolutionExtrapolation`: The interpolant with the rule; inside the grid it evaluates
  `itp` unchanged, and the domain bounds are stored with a tolerance of a few `eps` so that
  points on the boundary count as inside. The period of each dimension is stored as a
  length, from the period the interpolant holds in grid spacings

`convolution_interpolation` builds this wrapper from its `extrap` keyword, which is the
recommended way to get one.
"""
function ConvolutionExtrapolation(itp::ConvolutionInterpolation{T,N}, et::ET) where
                                    {T,N,ET<:AbstractExtrapolation}
    lo = ntuple(d -> T(_domain_bounds(itp, d)[1]), N)
    hi = ntuple(d -> T(_domain_bounds(itp, d)[2]), N)
    # a few roundings of the largest knot, so that the test follows the scale of the grid
    tol = ntuple(d -> 8 * eps(T) * max(abs(lo[d]), abs(hi[d])), N)
    period = ntuple(d -> _period_length(itp, d, lo[d], hi[d]), N)
    ConvolutionExtrapolation{T,N,typeof(itp),ET}(itp, et, lo, hi, tol, period)
end

# The period of dimension `d` as a length. The interpolant holds it in grid spacings: the
# data width, from `lo` to `hi`, unless a shorter period was given, which is only possible
# on a uniform grid, where `itp.h[d]` is the spacing.
function _period_length(itp::ConvolutionInterpolation{T}, d::Int, lo::T, hi::T) where {T}
    if itp.period[d] == itp.domain_size[d] - 1
        return hi - lo
    else
        return T(itp.period[d]) * itp.h[d]
    end
end