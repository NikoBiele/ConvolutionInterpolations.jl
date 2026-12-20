"""
    ConvolutionGradient{N,P}

The gradient of an `N`-dimensional interpolant of scalar data, built by
`convolution_gradient`. Calling it at a point returns an `SVector{N}` with the derivative
along every dimension. `partials` holds one derivative interpolant per dimension.
"""
struct ConvolutionGradient{N,P<:NTuple{N,ConvolutionExtrapolation}}
    partials::P
end

"""
    convolution_gradient(itp)

The gradient of the interpolant `itp` of scalar data, as an object that is called like the
interpolant and returns an `SVector` with the derivative along every dimension.

The derivatives are exact derivatives of the interpolant: each is the interpolant with its
kernel differentiated once along one dimension, evaluated on the same coefficients. Building
the gradient therefore computes nothing, and calling it costs one evaluation per dimension.

# Arguments
- `itp`: an interpolant from `convolution_interpolation` on a uniform grid, of scalar data,
  with a kernel that has a first derivative (every kernel except `:a0` and `:a1`). If `itp`
  is itself a derivative, the result is the gradient of that derivative, as long as the
  orders stay within the range of the kernel.

Outside the grid the extrapolation rule of `itp` is applied to each derivative: `:flat`
holds the gradient at its boundary value, `:line` continues it linearly, `:periodic` wraps
and `:throw` throws.

An `ArgumentError` is thrown for data with components (use `convolution_jacobian`), for a
grid with a nonuniform axis, for a Gaussian or an antiderivative interpolant, and for a
kernel without the derivative.

# Examples
```julia
x = range(-1.0, 1.0, length = 101)                 # uniform grid
vals = [exp(-a^2 - 2 * b^2) for a in x, b in x]    # scalar data on the grid
itp = convolution_interpolation((x, x), vals)      # the interpolant
grad = convolution_gradient(itp)                   # shares the coefficients of itp
grad(0.3, -0.2)                                    # SVector with d/dx and d/dy at the point
```

See also: [`convolution_interpolation`](@ref).
"""
function convolution_gradient(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    _check_scalar_data(etp, "convolution_gradient", "convolution_jacobian")
    partials = _first_derivatives(etp)
    return ConvolutionGradient{N,typeof(partials)}(partials)
end

@inline function (grad::ConvolutionGradient{N})(x::Vararg{Number,N}) where {N}
    return SVector(map(partial -> partial(x...), grad.partials))
end

function Base.show(io::IO, grad::ConvolutionGradient{N}) where {N}
    print(io, "ConvolutionGradient of a ", N, "D convolution interpolant")
end