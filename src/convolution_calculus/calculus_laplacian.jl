"""
    ConvolutionLaplacian{N,P}

The Laplacian of an `N`-dimensional interpolant, built by `convolution_laplacian`. Calling
it at a point returns the sum of the second derivatives along every dimension, in the type
of the data. `partials` holds one second-derivative interpolant per dimension.
"""
struct ConvolutionLaplacian{N,P<:NTuple{N,ConvolutionExtrapolation}}
    partials::P
end

# The interpolant `etp` differentiated twice along each dimension in turn: a tuple with one
# second-derivative interpolant per dimension. Generated, so that the dimension is a literal
# in every entry and the type of the tuple follows from the type of `etp`.
@generated function _pure_second_derivatives(etp::ConvolutionExtrapolation{T,N}
                                             ) where {T,N}
    entries = [:(_differentiated(_differentiated(etp, Val($d)), Val($d))) for d in 1:N]
    return :(tuple($(entries...)))
end

"""
    convolution_laplacian(itp)

The Laplacian of the interpolant `itp`, as an object that is called like the interpolant and
returns the sum of its second derivatives along every dimension.

The derivatives are exact derivatives of the interpolant, evaluated on its coefficients, so
building the Laplacian computes nothing, and calling it costs one evaluation per dimension.
It is the trace of `convolution_hessian` without the mixed derivatives.

# Arguments
- `itp`: an interpolant from `convolution_interpolation` on a uniform grid, with a kernel
  that has a second derivative: the `b` kernels. The data may be scalars, or static vectors
  or matrices, whose Laplacian is taken component by component and returned in the same
  type. If `itp` is itself a derivative, the result is the Laplacian of that derivative, as
  long as the orders stay within the range of the kernel.

Outside the grid the extrapolation rule of `itp` is applied to each second derivative, as
for `convolution_gradient`.

An `ArgumentError` is thrown for a grid with a nonuniform axis, for a Gaussian or an
antiderivative interpolant, and for a kernel without the derivatives.

# Examples
```julia
x = range(-1.0, 1.0, length = 101)                 # uniform grid
vals = [exp(-a^2 - 2 * b^2) for a in x, b in x]    # scalar data on the grid
itp = convolution_interpolation((x, x), vals)      # the interpolant, kernel :b7 in 2D
lap = convolution_laplacian(itp)                   # shares the coefficients of itp
lap(0.3, -0.2)                                     # d2/dx2 + d2/dy2 at the point
```

See also: [`convolution_hessian`](@ref), [`convolution_gradient`](@ref).
"""
function convolution_laplacian(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    partials = _pure_second_derivatives(etp)
    return ConvolutionLaplacian{N,typeof(partials)}(partials)
end

@inline function (lap::ConvolutionLaplacian{N})(x::Vararg{Number,N}) where {N}
    return sum(map(partial -> partial(x...), lap.partials))
end

function Base.show(io::IO, lap::ConvolutionLaplacian{N}) where {N}
    print(io, "ConvolutionLaplacian of a ", N, "D convolution interpolant")
end