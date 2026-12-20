# An existing interpolant at another derivative order, or with another extrapolation rule.
# On a uniform grid the coefficients and the knots do not depend on the derivative order, so
# the new interpolant shares them with the old one: nothing is copied or computed again.

"""
    convolution_interpolation(itp; derivative, extrap)

The interpolant `itp` with another derivative order, another extrapolation rule, or both.
The result shares the coefficients of `itp`, so nothing is copied or computed again. This is
the way to get several derivatives of the same data: building each with
`convolution_interpolation(knots, values; derivative = k)` would compute the same
coefficients every time.

# Arguments
- `itp`: an interpolant from `convolution_interpolation` on a uniform grid, with a
  derivative order of zero or above in every dimension.

# Keyword Arguments
- `derivative`: the derivative order of the result, an `Int` for all dimensions or a tuple
  with one per dimension, within the range of the kernel. It is the order with respect to
  the data, not an increase of the order of `itp`. `nothing`, the default, keeps the order
  of `itp`.
- `extrap`: the extrapolation rule of the result: `:throw`, `:flat`, `:line` or `:periodic`.
  `nothing`, the default, keeps the rule of `itp`.

An `ArgumentError` is thrown for an interpolant on a grid with a nonuniform axis, for a
Gaussian or an antiderivative interpolant, for an order outside the range of the kernel, and
for `extrap = :natural`, which extends the data at construction.

# Examples
```julia
x = range(0.0, 1.0, length = 101)                     # uniform grid
itp = convolution_interpolation(x, sin.(x))           # the values, coefficients built once
d1 = convolution_interpolation(itp; derivative = 1)   # first derivative, same coefficients
d2 = convolution_interpolation(itp; derivative = 2)   # second derivative, same coefficients
d1(0.3)                                               # close to cos(0.3)
```

See also: [`convolution_interpolation`](@ref).
"""
function convolution_interpolation(etp::ConvolutionExtrapolation{T,N};
                                   derivative::Union{Nothing,Int,NTuple{N,Int}}=nothing,
                                   extrap::Union{Nothing,Symbol,
                                                 AbstractExtrapolation}=nothing
                                   ) where {T,N}
    rule = etp.et
    if extrap !== nothing
        rule = _extrap_type(extrap)
        if rule isa Natural
            throw(ArgumentError("extrap = :natural cannot be set on an existing " *
                                "interpolant: it extends the data when the interpolant " *
                                "is built. Use :throw, :flat, :line or :periodic."))
        end
    end
    if derivative === nothing
        return ConvolutionExtrapolation(etp.itp, rule)
    end
    return ConvolutionExtrapolation(
        convolution_interpolation(etp.itp; derivative = derivative), rule)
end

# The same for an interpolant without the extrapolation wrapper
function convolution_interpolation(itp::ConvolutionInterpolation{T,N};
                                   derivative::Union{Int,NTuple{N,Int}}) where {T,N}
    orders = derivative isa Int ? ntuple(_ -> derivative, N) : derivative
    _check_derivative_change(itp, orders)
    return _set_derivative(itp, Val(orders))
end

# Throw an `ArgumentError` unless `itp` can take the derivative orders `orders` by sharing
# its coefficients: a uniform grid, polynomial kernels, no antiderivative on either side,
# and every order within the range of its kernel
function _check_derivative_change(itp::ConvolutionInterpolation{T,N},
                                  orders::NTuple{N,Int}) where {T,N}
    if !all(isnothing, itp.nonuniform)
        throw(ArgumentError("the derivative order of an interpolant on a grid with a " *
                            "nonuniform axis is fixed when it is built: its kernel " *
                            "weights are tabulated per order. Build it with " *
                            "convolution_interpolation(knots, values; derivative = ...)."))
    end
    if !(itp.kernel isa NTuple{N,Nothing})
        throw(ArgumentError("a Gaussian smoothing interpolant has no derivative orders."))
    end
    if !(itp.derivative_order isa DerivativeOrder)
        throw(ArgumentError("the derivative order of an antiderivative interpolant " *
                            "cannot be changed: its coefficients come with tables for " *
                            "its own order. Build the new order with " *
                            "convolution_interpolation(knots, values; derivative = ...)."))
    end
    kernels = _kernel_sym(itp.kernel_sym)
    for d in 1:N
        if orders[d] < 0
            throw(ArgumentError("antiderivatives (derivative < 0) cannot be taken from " *
                                "an existing interpolant: they need tables that are " *
                                "built with the coefficients. Use " *
                                "convolution_interpolation(knots, values; " *
                                "derivative = ...)."))
        end
        max_order = _max_derivative_order(kernels[d], false)
        if orders[d] > max_order
            throw(ArgumentError("Kernel :$(kernels[d]) supports derivatives up to order " *
                                "$max_order on a uniform grid (dimension $d). Got " *
                                "derivative = $(orders[d])."))
        end
    end
    return nothing
end

"""
    _set_derivative(itp::ConvolutionInterpolation, ::Val{DV})

The interpolant `itp` with the derivative orders `DV` (a tuple with one order per
dimension), sharing every field of `itp`: only the type tags of the derivative order and of
the kernel are new. Nothing is checked, see `_check_derivative_change` for the conditions
under which the result is a valid interpolant.
"""
function _set_derivative(itp::ConvolutionInterpolation{T,N}, ::Val{DV}) where {T,N,DV}
    do_type = _build_do_type(Val{DV}())
    kernels = _build_kernel_sym(Val(_kernel_sym(itp.kernel_sym)), Val{DV}())
    return ConvolutionInterpolation{T,N,0,typeof(itp.coefs),typeof(itp.knots),
                                    typeof(itp.kernel),typeof(itp.dimension),
                                    typeof(kernels),typeof(itp.eqs),
                                    typeof(itp.bc),typeof(do_type),
                                    typeof(itp.lazy),typeof(itp.dim_integral),
                                    typeof(itp.domain_size),typeof(itp.nonuniform),
                                    typeof(itp.integral_tails)}(
        itp.coefs, itp.domain_size, itp.knots, itp.h, itp.x0, itp.kernel, itp.dimension,
        kernels, itp.eqs, itp.bc, do_type, itp.lazy, itp.anchor, itp.dim_integral,
        itp.integral_taylor, itp.integral_entries, itp.integral_tails, itp.nonuniform,
        itp.period,
    )
end

# The derivative orders `DO` with the order of dimension `d` raised by one, as a `Val`, so
# that the raised orders are known at compile time
@generated function _raised_orders(::DerivativeOrder{DO}, ::Val{d}) where {DO,d}
    raised = Base.setindex(DO, DO[d] + 1, d)
    return :(Val{$raised}())
end

"""
    _raise_derivative(itp::ConvolutionInterpolation, ::Val{d})

The interpolant `itp` differentiated once more along dimension `d`: its derivative order in
that dimension raised by one, sharing every field of `itp`. The result's type follows from
the type of `itp`, so the call is type stable. Nothing is checked, see
`_check_derivative_change` for the conditions under which the result is a valid interpolant.
"""
function _raise_derivative(itp::ConvolutionInterpolation, ::Val{d}) where {d}
    return _set_derivative(itp, _raised_orders(itp.derivative_order, Val(d)))
end