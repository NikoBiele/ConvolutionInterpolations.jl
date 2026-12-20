"""
    ConvolutionCurl{N,P}

The curl of an interpolant of a vector field in two or three dimensions, built by
`convolution_curl`. Calling it at a point returns an `SVector{3}` in 3D and a scalar in 2D.
`partials` holds one derivative interpolant per dimension.
"""
struct ConvolutionCurl{N,P<:NTuple{N,ConvolutionExtrapolation}}
    partials::P
end

"""
    convolution_curl(itp)

The curl of the vector field interpolated by `itp`, as an object that is called like the
interpolant.

- In 3D, for a field `v` with three components, it returns the `SVector`
  `(d3v/d2 - d2v/d3, d1v/d3 - d3v/d1, d2v/d1 - d1v/d2)`, where `dmv/dd` is the derivative
  of component `m` along dimension `d`.
- In 2D, for a field with two components, it returns the scalar `d2v/d1 - d1v/d2`, the
  component of the curl out of the plane.

The derivatives are exact derivatives of the interpolant, evaluated on its coefficients, so
building the curl computes nothing. Calling it costs one evaluation of the whole field per
dimension, the same as `convolution_jacobian`, from whose entries it is formed.

# Arguments
- `itp`: an interpolant from `convolution_interpolation` on a uniform grid in two or three
  dimensions, of static-vector data with as many components as dimensions, with a kernel
  that has a first derivative (every kernel except `:a0` and `:a1`). If `itp` is itself a
  derivative, the result is the curl of that derivative, as long as the orders stay within
  the range of the kernel.

Outside the grid the extrapolation rule of `itp` is applied to each derivative, as for
`convolution_gradient`.

An `ArgumentError` is thrown for scalar data, for a grid that is not 2D or 3D, for a field
whose number of components differs from the number of dimensions, for a grid with a
nonuniform axis, for a Gaussian or an antiderivative interpolant, and for a kernel without
the derivative.

# Examples
```julia
using StaticArrays
x = range(-1.0, 1.0, length = 41)                                  # uniform grid
field = [SVector(-b, a, 0.0) for a in x, b in x, c in x]           # rotation about axis 3
itp = convolution_interpolation((x, x, x), field; kernel = :b5)    # the interpolant
curl = convolution_curl(itp)                                       # shares its coefficients
curl(0.3, -0.2, 0.1)                                               # close to (0, 0, 2)
```

See also: [`convolution_jacobian`](@ref), [`convolution_divergence`](@ref).
"""
function convolution_curl(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    components = _vector_components(etp, "convolution_curl")
    if N != 2 && N != 3
        throw(ArgumentError("convolution_curl is defined in 2 and 3 dimensions, got an " *
                            "interpolant in $N."))
    end
    if components != N
        throw(ArgumentError("convolution_curl takes a field with as many components as " *
                            "dimensions, got $components components in $N dimensions."))
    end
    partials = _first_derivatives(etp)
    return ConvolutionCurl{N,typeof(partials)}(partials)
end

# 3D: the derivative of the field along each dimension, then the three differences
@inline function (curl::ConvolutionCurl{3})(x::Number, y::Number, z::Number)
    d1 = curl.partials[1](x, y, z)
    d2 = curl.partials[2](x, y, z)
    d3 = curl.partials[3](x, y, z)
    return SVector(d2[3] - d3[2], d3[1] - d1[3], d1[2] - d2[1])
end

# 2D: the component out of the plane
@inline function (curl::ConvolutionCurl{2})(x::Number, y::Number)
    d1 = curl.partials[1](x, y)
    d2 = curl.partials[2](x, y)
    return d1[2] - d2[1]
end

function Base.show(io::IO, curl::ConvolutionCurl{N}) where {N}
    print(io, "ConvolutionCurl of a ", N, "D convolution interpolant")
end