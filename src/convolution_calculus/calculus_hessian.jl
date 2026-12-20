"""
    ConvolutionHessian{N,P}

The Hessian of an `N`-dimensional interpolant of scalar data, built by
`convolution_hessian`. Calling it at a point returns the symmetric `SMatrix{N,N}` of second
derivatives. `partials` holds the derivative interpolants of the upper triangle, column by
column: (1,1), (1,2), (2,2), (1,3), (2,3), (3,3), ...
"""
struct ConvolutionHessian{N,P<:Tuple}
    partials::P
end

# The interpolant `etp` differentiated along dimensions i and j, for every pair i <= j,
# column by column: the upper triangle of its Hessian. Generated, so that the dimensions are
# literals in every entry and the type of the tuple follows from the type of `etp`.
@generated function _second_derivatives(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    entries = [:(_differentiated(_differentiated(etp, Val($i)), Val($j)))
               for j in 1:N for i in 1:j]
    return :(tuple($(entries...)))
end

"""
    convolution_hessian(itp)

The Hessian of the interpolant `itp` of scalar data, as an object that is called like the
interpolant and returns the symmetric `SMatrix` of its second derivatives: entry `(i, j)` is
the derivative along dimensions `i` and `j`.

The derivatives are exact derivatives of the interpolant, evaluated on its coefficients, so
building the Hessian computes nothing. Only the upper triangle is evaluated, `N(N+1)/2`
derivatives in `N` dimensions, and the matrix is filled symmetrically from it.

# Arguments
- `itp`: an interpolant from `convolution_interpolation` on a uniform grid, of scalar data,
  with a kernel that has a second derivative: the `b` kernels. The `a` kernels, which are
  the default from four dimensions up, do not. If `itp` is itself a derivative, the result
  is the Hessian of that derivative, as long as the orders stay within the range of the
  kernel.

Outside the grid the extrapolation rule of `itp` is applied to each second derivative, as
for `convolution_gradient`.

An `ArgumentError` is thrown for data with components, for a grid with a nonuniform axis,
for a Gaussian or an antiderivative interpolant, and for a kernel without the derivatives.

# Examples
```julia
x = range(-1.0, 1.0, length = 101)                 # uniform grid
vals = [exp(-a^2 - 2 * b^2) for a in x, b in x]    # scalar data on the grid
itp = convolution_interpolation((x, x), vals)      # the interpolant, kernel :b7 in 2D
hess = convolution_hessian(itp)                    # shares the coefficients of itp
hess(0.3, -0.2)                                    # 2x2 SMatrix of second derivatives
```

See also: [`convolution_gradient`](@ref), [`convolution_interpolation`](@ref).
"""
function convolution_hessian(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    E = eltype(etp.itp.coefs)
    if !(E <: Number)
        throw(ArgumentError("convolution_hessian takes an interpolant of scalar data, " *
                            "got elements of type $E."))
    end
    partials = _second_derivatives(etp)
    return ConvolutionHessian{N,typeof(partials)}(partials)
end

# Evaluate the upper triangle and fill the matrix symmetrically. Entry (i, j) with i <= j is
# number j(j-1)/2 + i of the stored derivatives; the matrix is written column by column.
@generated function (hess::ConvolutionHessian{N})(x::Vararg{Number,N}) where {N}
    count = div(N * (N + 1), 2)
    upper = [:(hess.partials[$k](x...)) for k in 1:count]
    full = [:(u[$(div(max(i, j) * (max(i, j) - 1), 2) + min(i, j))])
            for j in 1:N for i in 1:N]
    return quote
        u = tuple($(upper...))
        return SMatrix{$N,$N}($(full...))
    end
end

function Base.show(io::IO, hess::ConvolutionHessian{N}) where {N}
    print(io, "ConvolutionHessian of a ", N, "D convolution interpolant")
end