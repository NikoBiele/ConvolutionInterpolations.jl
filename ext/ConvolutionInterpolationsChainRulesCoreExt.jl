# ChainRules support: forward and reverse rules for calling an interpolant, with respect to
# its coordinates. Value and derivatives come from one evaluation of the interpolant and of
# its derivative interpolants, which share its coefficients. The derivative with respect to
# the data of the interpolant is not implemented: the forward rule refuses a tangent of the
# interpolant, and the reverse rule returns the marker for a missing derivative in its
# place.
module ConvolutionInterpolationsChainRulesCoreExt

using ConvolutionInterpolations: ConvolutionExtrapolation, _value_and_gradient
using ChainRulesCore: ChainRulesCore, AbstractZero, ZeroTangent, unthunk, @not_implemented
using StaticArrays: StaticArray

# What the rules say about the derivative with respect to the data
const DATA_DERIVATIVE_MESSAGE = "derivatives with respect to the data of a convolution " *
                                "interpolant are not implemented: the rule covers the " *
                                "coordinates only."

# The marker that the reverse rule returns for the interpolant itself. Built once, so that
# the rule does not build it at every call.
const DATA_DERIVATIVE_MISSING = @not_implemented(DATA_DERIVATIVE_MESSAGE)

# Forward rule: the tangent of the value is the sum over the dimensions of each derivative
# times the tangent of that coordinate
function ChainRulesCore.frule((d_etp, d_x...)::Tuple, etp::ConvolutionExtrapolation{T,N},
                              x::Vararg{Real,N}) where {T,N}
    if !(d_etp isa AbstractZero)
        throw(ArgumentError(DATA_DERIVATIVE_MESSAGE))
    end
    v, gradient = _value_and_gradient(etp, x)
    return v, sum(map((slope, tangent) -> slope * tangent, gradient, d_x))
end

# The part of the cotangent `d_v` of the value that goes to one coordinate, whose
# derivative is `slope`: their product, summed over the components for data with components
_pull_back(slope::Real, d_v) = slope * d_v
_pull_back(slope::StaticArray, d_v) = sum(slope .* d_v)

# Reverse rule: the cotangent of each coordinate is the derivative along its dimension
# times the cotangent of the value
function ChainRulesCore.rrule(etp::ConvolutionExtrapolation{T,N},
                              x::Vararg{Real,N}) where {T,N}
    v, gradient = _value_and_gradient(etp, x)
    function convolution_pullback(d_v_thunk)
        d_v = unthunk(d_v_thunk)
        if d_v isa AbstractZero
            return DATA_DERIVATIVE_MISSING, map(_ -> ZeroTangent(), gradient)...
        end
        return DATA_DERIVATIVE_MISSING, map(slope -> _pull_back(slope, d_v), gradient)...
    end
    return v, convolution_pullback
end

end