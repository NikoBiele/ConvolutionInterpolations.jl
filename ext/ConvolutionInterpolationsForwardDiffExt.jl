# ForwardDiff support: an interpolant called with dual numbers as coordinates returns the
# dual number of its value and its derivatives. The derivatives are not computed by passing
# dual numbers through the kernels: they are read from the derivative interpolants, which
# share the coefficients of the interpolant, so a first derivative costs about one more
# evaluation per dimension. Second derivatives come from nested dual numbers, through the
# derivative interpolants of the derivative interpolants.
module ConvolutionInterpolationsForwardDiffExt

using ConvolutionInterpolations: ConvolutionInterpolations, ConvolutionInterpolation,
                                 ConvolutionExtrapolation, _value_at, _evaluate,
                                 _value_and_gradient, _first_derivatives
using ForwardDiff: Dual, value, partials
using StaticArrays: StaticArray

# The dual number with the value `v` and the derivatives `gradient` (one per dimension) of
# a function at the dual coordinates `x`: its partials are the chain rule over the
# dimensions, the sum of each derivative times the partials of that coordinate
function _pack(::Type{Tag}, v::Real, gradient::Tuple, x::Tuple) where {Tag}
    return Dual{Tag}(v, sum(map((slope, coordinate) -> slope * partials(coordinate),
                                gradient, x)))
end

# The same for a value with components: one dual number per component, in the static array
# type of the value
function _pack(::Type{Tag}, v::StaticArray, gradient::Tuple, x::Tuple) where {Tag}
    return map((component, slopes...) -> _pack(Tag, component, slopes, x), v, gradient...)
end

# An interpolant without extrapolation wrapper at dual coordinates inside its grid: value
# and derivatives at the numbers inside the dual numbers. If those are dual numbers
# themselves, these calls come back here, one level down.
function ConvolutionInterpolations._value_at(itp::ConvolutionInterpolation{T,N},
                                             c::NTuple{N,Dual{Tag}}) where {T,N,Tag}
    inner = map(value, c)
    v = _value_at(itp, inner)
    gradient = map(partial -> _value_at(partial, inner), _first_derivatives(itp))
    return _pack(Tag, v, gradient, c)
end

# The extrapolation object at dual coordinates: value and derivatives of what it evaluates,
# inside the grid and outside, at the numbers inside the dual numbers
function ConvolutionInterpolations._evaluate(etp::ConvolutionExtrapolation{T,N},
                                             x::NTuple{N,Dual{Tag}}) where {T,N,Tag}
    v, gradient = _value_and_gradient(etp, map(value, x))
    return _pack(Tag, v, gradient, x)
end

end