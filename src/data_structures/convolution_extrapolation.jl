"""
    ConvolutionExtrapolation{T,N,ITPT<:ConvolutionInterpolation,ET<:AbstractExtrapolation}

A structure that combines a convolution interpolation with boundary condition extrapolation
techniques.

# Type Parameters
- `T`: The data type of the interpolated values
- `N`: The dimensionality of the data (number of dimensions)
- `ITPT`: The specific type of convolution interpolation being used
- `ET`: The boundary condition extrapolation technique

# Fields
- `itp::ITPT`: The underlying interpolation object
- `et::ET`: The extrapolation technique (boundary condition)
- `lo::NTuple{N,T}`: First data knot of each dimension
- `hi::NTuple{N,T}`: Last data knot of each dimension
- `tol::NTuple{N,T}`: Tolerance per dimension within which a point counts as inside the grid
- `period::NTuple{N,T}`: Period of each dimension as a length, the width of the data unless
  a shorter period was given; read by periodic extrapolation only

# Details
This structure extends the functionality of convolution interpolation objects by defining
behavior for points outside the domain of the original data through various extrapolation
techniques.

When called as a function, the object automatically determines whether the requested point
is within the interpolation domain. If so, it uses direct interpolation; if not, it applies
the specified boundary condition to handle the extrapolation.

This struct is not simple to use manually, so it is recommended to use the
`convolution_interpolation` function.
"""
struct ConvolutionExtrapolation{T,N,ITPT<:ConvolutionInterpolation,
                                ET<:AbstractExtrapolation}
    itp::ITPT
    et::ET
    lo::NTuple{N,T}
    hi::NTuple{N,T}
    tol::NTuple{N,T}
    period::NTuple{N,T}
end