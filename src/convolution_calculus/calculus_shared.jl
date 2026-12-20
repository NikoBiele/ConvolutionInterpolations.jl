# Vector calculus on interpolants. Each operator holds the derivative interpolants it needs.
# They are taken from the interpolant it is built from with `_raise_derivative`, so they
# share its coefficients, and each carries its extrapolation rule. This file holds what the
# operators have in common.

# The orders held by a `Val`
_orders_of(::Val{DV}) where {DV} = DV

# The interpolant `itp` differentiated once more along dimension `d`, sharing its
# coefficients. Throws an `ArgumentError` when `itp` cannot share them (see
# `_check_derivative_change`) or the raised order is beyond the range of its kernel.
function _differentiated(itp::ConvolutionInterpolation{T,N}, ::Val{d}) where {T,N,d}
    # the conditions on the interpolant itself, which its present orders always meet
    _check_derivative_change(itp, ntuple(_ -> 0, N))
    raised = _raised_orders(itp.derivative_order, Val(d))
    # the raised order against the limit of the kernel
    _check_derivative_change(itp, _orders_of(raised))
    return _set_derivative(itp, raised)
end

# The same for an interpolant with its extrapolation wrapper: the result carries the
# extrapolation rule of `etp`
function _differentiated(etp::ConvolutionExtrapolation, ::Val{d}) where {d}
    return ConvolutionExtrapolation(_differentiated(etp.itp, Val(d)), etp.et)
end

# Throw an `ArgumentError` unless the data of `etp` are scalars. `operator` is the function
# that was called and `instead` the one that takes data with components.
function _check_scalar_data(etp::ConvolutionExtrapolation, operator::String,
                            instead::String)
    E = eltype(etp.itp.coefs)
    if !(E <: Number)
        throw(ArgumentError("$operator takes an interpolant of scalar data, got " *
                            "elements of type $E. Use $instead for data with " *
                            "components."))
    end
    return nothing
end

# The interpolant `etp` differentiated once more along each dimension in turn: a tuple with
# one derivative interpolant per dimension. Generated, so that the dimension is a literal in
# every entry and the type of the tuple follows from the type of `etp`.
@generated function _first_derivatives(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    entries = [:(_differentiated(etp, Val($d))) for d in 1:N]
    return :(tuple($(entries...)))
end

# The number of components of the data of `etp`, which must be static vectors: an
# `ArgumentError` is thrown otherwise. `operator` is the function that was called.
function _vector_components(etp::ConvolutionExtrapolation, operator::String)
    E = eltype(etp.itp.coefs)
    if E <: Number
        throw(ArgumentError("$operator takes an interpolant of vector data, got scalar " *
                            "data of type $E. Use convolution_gradient for scalar data."))
    end
    if !(E <: StaticArray{<:Tuple,<:Any,1})
        throw(ArgumentError("$operator takes an interpolant of vector data (static " *
                            "vectors), got elements of type $E."))
    end
    return length(E)
end