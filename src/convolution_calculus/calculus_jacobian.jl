"""
    ConvolutionJacobian{N,P}

The Jacobian of an `N`-dimensional interpolant of vector data, built by
`convolution_jacobian`. Calling it at a point returns an `SMatrix{M,N}` for data with `M`
components: column `d` is the derivative of the field along dimension `d`. `partials` holds
one derivative interpolant per dimension.
"""
struct ConvolutionJacobian{N,P<:NTuple{N,ConvolutionExtrapolation}}
    partials::P
end

"""
    convolution_jacobian(itp)

The Jacobian of the interpolant `itp` of vector data, as an object that is called like the
interpolant and returns an `SMatrix`: entry `(m, d)` is the derivative of component `m` of
the field along dimension `d`. For data with `M` components in `N` dimensions the matrix has
`M` rows and `N` columns.

The derivatives are exact derivatives of the interpolant, evaluated on its coefficients, so
building the Jacobian computes nothing, and calling it costs one evaluation of the whole
field per dimension. Row `m` is the gradient of component `m`.

# Arguments
- `itp`: an interpolant from `convolution_interpolation` on a uniform grid, of static-vector
  data, with a kernel that has a first derivative (every kernel except `:a0` and `:a1`). If
  `itp` is itself a derivative, the result is the Jacobian of that derivative, as long as
  the orders stay within the range of the kernel.

Outside the grid the extrapolation rule of `itp` is applied to each derivative, as for
`convolution_gradient`.

An `ArgumentError` is thrown for scalar data (use `convolution_gradient`), for matrix data,
for a grid with a nonuniform axis, for a Gaussian or an antiderivative interpolant, and for
a kernel without the derivative.

# Examples
```julia
using StaticArrays
x = range(-1.0, 1.0, length = 101)                      # uniform grid
field = [SVector(a * b, a - b^2) for a in x, b in x]    # two components on a 2D grid
itp = convolution_interpolation((x, x), field)          # the interpolant of the field
jac = convolution_jacobian(itp)                         # shares the coefficients of itp
jac(0.3, -0.2)                                          # 2x2 SMatrix of derivatives
```

See also: [`convolution_gradient`](@ref), [`convolution_interpolation`](@ref).
"""
function convolution_jacobian(etp::ConvolutionExtrapolation{T,N}) where {T,N}
    _vector_components(etp, "convolution_jacobian")
    partials = _first_derivatives(etp)
    return ConvolutionJacobian{N,typeof(partials)}(partials)
end

# The derivative of the field along each dimension is a static vector: these are the columns
@inline function (jac::ConvolutionJacobian{N})(x::Vararg{Number,N}) where {N}
    return hcat(map(partial -> partial(x...), jac.partials)...)
end

function Base.show(io::IO, jac::ConvolutionJacobian{N}) where {N}
    print(io, "ConvolutionJacobian of a ", N, "D convolution interpolant")
end