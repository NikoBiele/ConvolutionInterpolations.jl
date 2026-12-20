"""
    ConvolutionDivergence{N,P}

The divergence of an `N`-dimensional interpolant of a vector field with `N` components,
built by `convolution_divergence`. Calling it at a point returns a scalar. `partials` holds
one derivative interpolant per dimension.
"""
struct ConvolutionDivergence{N,P<:NTuple{N,ConvolutionExtrapolation}}
    partials::P
end

"""
    convolution_divergence(itp)

The divergence of the vector field interpolated by `itp`, as an object that is called like
the interpolant and returns a scalar: the sum over the dimensions of the derivative of
component `d` along dimension `d`.

The derivatives are exact derivatives of the interpolant, evaluated on its coefficients, so
building the divergence computes nothing. Calling it costs one evaluation of the whole field
per dimension, the same as `convolution_jacobian`, whose trace it is.

# Arguments
- `itp`: an interpolant from `convolution_interpolation` on a uniform grid, of static-vector
  data with as many components as the grid has dimensions, with a kernel that has a first
  derivative (every kernel except `:a0` and `:a1`). If `itp` is itself a derivative, the
  result is the divergence of that derivative, as long as the orders stay within the range
  of the kernel.

Outside the grid the extrapolation rule of `itp` is applied to each derivative, as for
`convolution_gradient`.

An `ArgumentError` is thrown for scalar data, for a field whose number of components
differs from the number of dimensions, for a grid with a nonuniform axis, for a Gaussian or
an antiderivative interpolant, and for a kernel without the derivative.

# Examples
```julia
using StaticArrays
x = range(-1.0, 1.0, length = 101)                      # uniform grid
field = [SVector(a * b, a - b^2) for a in x, b in x]    # two components on a 2D grid
itp = convolution_interpolation((x, x), field)          # the interpolant of the field
dvg = convolution_divergence(itp)                       # shares the coefficients of itp
dvg(0.3, -0.2)                                          # d(a*b)/da + d(a - b^2)/db
```

See also: [`convolution_jacobian`](@ref), [`convolution_curl`](@ref).
"""
function convolution_divergence(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    components = _vector_components(etp, "convolution_divergence")
    if components != N
        throw(ArgumentError("convolution_divergence takes a field with as many " *
                            "components as dimensions, got $components components in " *
                            "$N dimensions."))
    end
    partials = _first_derivatives(etp)
    return ConvolutionDivergence{N,typeof(partials)}(partials)
end

# Component d of the derivative along dimension d, summed over the dimensions
@generated function (dvg::ConvolutionDivergence{N})(x::Vararg{Number,N}) where {N}
    terms = [:(dvg.partials[$d](x...)[$d]) for d in 1:N]
    return :(+($(terms...)))
end

function Base.show(io::IO, dvg::ConvolutionDivergence{N}) where {N}
    print(io, "ConvolutionDivergence of a ", N, "D convolution interpolant")
end