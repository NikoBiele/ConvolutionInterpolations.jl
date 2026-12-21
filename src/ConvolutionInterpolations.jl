module ConvolutionInterpolations

using LinearAlgebra
using SparseArrays
using StaticArrays: StaticArray, SVector, SMatrix, similar_type

include("data_structures/data_structures.jl")
include("extended_precision/extended_precision.jl")
include("convolution/convolution.jl")
include("convolution_extrapolate/convolution_extrapolate.jl")
include("convolution_kernels/convolution_kernels.jl")
include("convolution_interpolation/convolution_interpolation.jl")
include("convolution_coefs/convolution_coefs.jl")
include("convolution_fit_scattered/convolution_fit_scattered.jl")
include("convolution_calculus/convolution_calculus.jl")

export 
    # Main convenience functions
    convolution_interpolation,
    convolution_gaussian,
    convolution_smooth,
    convolution_resample,
    convolution_refine,
    convolution_suggest,
    fit_scattered,

    # Vector calculus on interpolants
    convolution_gradient,
    convolution_hessian,
    convolution_laplacian,
    convolution_jacobian,
    convolution_divergence,
    convolution_curl,
    
    # Core interpolation type for advanced users
    ConvolutionInterpolation,
    
    # Core Extrapolation type for advanced users
    ConvolutionExtrapolation,

    # Extrapolation methods
    Throw, Line, Flat, Natural, Periodic

end