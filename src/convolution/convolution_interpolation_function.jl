"""
    convolution_interpolation(knots, values::AbstractArray{E,N}; kwargs...) where {E,N}

Create a convolution-based interpolation object with automatic optimization and boundary
handling.

# Arguments
- `knots`: Vector or range (1D) or tuple of vectors/ranges (N-D) of grid coordinates.
- `values`: Array of values at the grid points. The elements are numbers, or static vectors
  or matrices of numbers (`SVector`, `SMatrix` from StaticArrays.jl). With static arrays the
  interpolant returns that type, and every component is interpolated exactly as its own
  scalar array would be, boundary handling included.

# Keyword Arguments
- `kernel::Symbol=:auto`: Convolution kernel to use. The default depends on the dimension,
  to reflect the tensor-product cost: `:b7` in 1-2D, `:b5` in 3D, `:a4` in 4-5D and `:a3`
  above. On a grid with a nonuniform axis it is `:b5` in 1-3D, `:a4` in 4-5D and `:a3`
  above, or a wider kernel where the highest derivative order needs one: `:a4` for order
  1, `:b5` for order 2, `:b7` for order 3, `:b9` for order 4 and `:c9` for order 5.
  - `a`-series: `:a0` (nearest), `:a1` (linear), `:a3` (cubic), `:a4` (cubic, 4th order),
    `:a5` (quintic), `:a7` (septic)
  - `b`-series: `:b5`, `:b7`, `:b9`, `:b11`, `:b13`
  - `c`-series: `:c7` (8th order), `:c9` (10th order), `:c13` (14th order). They have the
    same order and the same number of continuous derivatives on every grid, four for `:c7`,
    five for `:c9` and eight for `:c13`.
  - `:n3`, `:n4`, `:n5`, `:n7`, `:n9`: the forms of `:a3`, `:a4`, `:b5`, `:b7` and `:b9` on
    a nonuniform grid, with weights in closed form that follow the local spacing. The two
    names of a kernel are interchangeable: the grid picks the form, whichever name is
    given. A grid with a nonuniform axis takes these forms on every axis.
  Every kernel works on a nonuniform grid except `:a5` and `:a7`, which raise an error
  there. The interpolant is then C¹ with `:a3` and `:a4`, C² with `:b5`, C³ with `:b7`, C⁴
  with `:b9` and `:c7`, C⁵ with `:c9` and C⁸ with `:c13`. On fine nonuniform grids `:b7` and
  `:b9` usually give more accurate values than `:c7` and `:c9`, which are smoother.
  `:b11` and `:b13` are still accepted there, but `:c13` is the better choice: it is more
  accurate and faster to construct, and its derivatives are continuous.
- `fast::Bool=true`: Store the integral tails of antiderivatives at construction, so that
  every evaluation stays O(1). With `fast=false`, antiderivatives are summed over all
  coefficients at every evaluation (O(data) per evaluation, no stored tails), which avoids
  the tail arrays for a few integrals of a large dataset. With the coefficients, the tails
  take as many arrays of the size of the data as the product of `1 + m` over the integrated
  axes, with `m` the order of each: 27 for the twofold integral along three axes. An error
  is raised if that exceeds the memory of the machine. Only affects `derivative < 0`.
- `extrap=:throw`: Behavior outside the grid domain.
  Options: `:throw`, `:flat`, `:line`, `:natural` (uniform grids only) or `:periodic`. With
  `:periodic` a point outside the grid is moved into it by a whole number of periods, in
  every dimension (see `period`). The rule does not change the interpolant inside the grid:
  combine it with `bc=:periodic` for a result that is smooth where the periods meet.
  Antiderivatives can use `:throw`, `:flat` and `:line`, not `:natural` or `:periodic`.
- `bc=nothing`: Boundary condition for the ghost values at the domain edges. `nothing` lets
  the grid decide: `:detect` on a uniform grid, and on a nonuniform grid `:kernel`, the
  kernel's own extrapolation, which is the only rule there. The options on uniform grids
  are below; giving one on a nonuniform grid is an error.
  - `:detect` chooses between three rules for every line of data, at each end: a polynomial
    of a higher degree than the kernel reproduces, `:quadratic` and `:linear`. It estimates
    the error of each rule from differences of the data and takes the smallest. Smooth data
    get the polynomial, so the error at the ends approaches that of the interior as the
    grid is refined. Where the data are noisy, or jump, it takes one of the other two, which
    amplify noise less. An axis too short for the polynomial takes one of these two as well,
    and always `:linear` with fewer than four points. Edges and corners in two or more
    dimensions follow the lines of data that they are extrapolated from.
  - `:poly` always extrapolates a polynomial, for `:a4` and the `b` kernels of a lower
    degree than `:detect` does. It keeps the order of the kernel up to the ends, but for
    these kernels usually with a larger error there.
  - `:linear` and `:quadratic` extrapolate a polynomial of degree 1 or 2.
  - `:periodic` copies the data one period away (see `period`), so the kernel keeps its
    full accuracy up to the ends of periodic data. It is given for both sides of a
    dimension, and can be combined with other rules in other dimensions.
  A grid from `fit_scattered` belongs with the rule it was fitted with, by default `:poly`.
  With another rule, the interpolant of an `:exact` fit no longer passes exactly through
  the fitted points.
- `period=nothing`: The period of periodic data, read by `bc=:periodic` and
  `extrap=:periodic`: a length in the units of the knots, one for every dimension or a tuple
  with a length or `nothing` per dimension. `nothing` means the width of the data: the data
  cover exactly one period, the first value repeated as the last. A shorter period is for
  data that cover more than one period, not necessarily a whole number of them. It must be
  a whole number of grid spacings and at most the width of the data, on a uniform grid.
- `derivative::Union{Int,NTuple{N,Int}}=0`: Derivative order to evaluate, one value for all
  dimensions or one per dimension, up to each kernel's limit on the grid of that axis (the
  kernel tables in the README): on a uniform grid 1 for the `a` kernels, 3 for `:b5` and 5
  for `:b7`-`:b13`; on a nonuniform grid none for `:a3`, 1 for `:a4`, and 2, 3, 4, 5 and 7
  for `:b5`-`:b13`; on every grid 4 for `:c7`, 5 for `:c9` and 8 for `:c13`. As a rule,
  derivative `k` of a kernel of order `n` converges at order `n - k`. On a uniform grid `n`
  is 6 for `:b5`, whose limit is its last continuous derivative, and 7 for `:b7`-`:b13`,
  where orders above 5 are excluded as sub-second-order. On a nonuniform grid a `b` kernel
  of degree `p` has order `p + 1`. The limits of `:a4` to `:b9` are their last continuous
  derivatives there. The derivatives of `:b11` and `:b13` jump at the knots, and their
  limits leave out the orders that first get worse as a coarse grid is refined. On every
  grid `n` is 8 for `:c7`, 10 for `:c9` and 14 for `:c13`, and their limits are their last
  continuous derivatives. The highest orders need fine grids to reach the rule, and converge
  more slowly on coarser ones. Rounding in the data is amplified by `h^-k` on every grid, so
  high orders on fine grids need `BigFloat` data. `derivative=-m` evaluates the m-fold
  antiderivative, anchored at zero (with its first `m - 1` derivatives) at the leftmost
  interior knot of each integrated axis, on uniform grids only, up to order 2 for
  `:a0`/`:a1`, 4 for the other `a`-series kernels, 6 for `:b5`, 8 for `:b7`-`:b13` and
  `:c7`, 10 for `:c9` and 14 for `:c13`. Orders may be mixed per dimension, e.g. `(-2, 0)`
  or `(-1, 1)`, with or without stored tails (see `fast`).
- `lazy::Union{Nothing,Bool}=nothing`: When `true`, skip ghost point expansion at
  construction time. Ghost values are computed on the fly only when evaluating near
  boundaries, with exactly the values eager expansion would store, saving memory and
  construction time. When `false`, all ghost points are expanded at construction. The
  default, `nothing`, chooses lazy mode on uniform grids (no antiderivatives) when eager
  expansion would build more than 2²⁷ coefficients (1 GiB in `Float64`) or compute more than
  2²⁴ ghost points (a fraction of a second of construction), and eager mode otherwise.
  Nonuniform grids compute their ghost values at construction, so `lazy=true` is an error
  there.

# Returns
A `ConvolutionExtrapolation` object callable at arbitrary points within (or, depending on
`extrap`, outside) the grid domain.

# Performance
- Construction is dominated by the ghost values on a uniform grid, which `lazy=true` defers
  to evaluation, and by the per-interval weight tables of the `b` kernels on a nonuniform
  grid.
- Evaluation is allocation-free and independent of the grid size on a uniform axis; a
  nonuniform axis adds a binary search for the cell. Boundary cells are slightly slower in
  lazy mode. The benchmark pages on convinterp.org give timings.

# Examples
```julia
# 1D interpolation
x = range(0, 2π, length=50)
itp = convolution_interpolation(x, sin.(x))
itp(1.0)

# 2D with lazy construction
x = range(0, 1, length=100)
y = range(0, 1, length=100)
vals = [sin(2π*xi)*cos(2π*yi) for xi in x, yi in y]
itp = convolution_interpolation((x, y), vals, lazy=true)
itp(0.3, 0.7)

# First derivative
itp_d = convolution_interpolation(x, sin.(x), derivative=1)
itp_d(1.0)  # ≈ cos(1.0)

# High-dimensional with lazy mode (recommended)
knots_5d = ntuple(_ -> range(0, 1, length=20), 5)
vals_5d = rand(20,20,20,20,20)
itp = convolution_interpolation(knots_5d, vals_5d, lazy=true)
itp(0.5, 0.5, 0.5, 0.5, 0.5)
```

See also: [`ConvolutionInterpolation`](@ref), [`ConvolutionExtrapolation`](@ref).
"""
function convolution_interpolation(knots::Union{AbstractVector,NTuple{N,AbstractVector}},
        values::AbstractArray{E,N};
        kernel::Union{Symbol,NTuple{N,Symbol}}=:auto, fast::Bool=true,
        extrap::Union{Symbol,AbstractExtrapolation}=Throw(),
        bc::Union{Nothing,Symbol,Tuple{Symbol,Symbol},
                  NTuple{N,Tuple{Symbol,Symbol}}}=nothing,
        derivative::Union{Int,NTuple{N,Int}}=0,
        lazy::Union{Nothing,Bool}=nothing,
        period::Union{Nothing,Real,Tuple}=nothing) where {E,N}

    # the coordinate type: the data's element type, or the type of its components
    T = _coordinate_type(E)
    # check and normalize inputs
    knots_tuple = knots isa AbstractVector ?
                    (eltype(knots) === T ? knots : T.(knots),) :
                    knots isa NTuple{N,AbstractVector} ?
                    ntuple(d -> eltype(knots[d]) === T ? knots[d] : T.(knots[d]), N) :
                    throw(ArgumentError("Invalid knots specification: $knots."))
    # the default kernel depends on the dimension, on whether any axis is nonuniform and,
    # if so, on the highest derivative order
    uniform_dims = ntuple(d -> is_uniform_grid(knots_tuple[d]), N)
    is_nonuniform = !all(uniform_dims)
    if kernel === :auto
        kernel = _default_kernel(N, is_nonuniform, maximum(derivative))
    end
    kernels_tuple = kernel isa NTuple{N,Symbol} ? kernel :
                    kernel isa Symbol ? ntuple(_ -> kernel, N) :
                    kernel isa NTuple{1,Symbol} ? ntuple(_ -> kernel[1], N) :
                    throw(ArgumentError("Invalid kernel specification: $kernel."))
    # the grid picks the form of the kernel (:a3 or :n3, :a4 or :n4, :b5 or :n5, :b7 or
    # :n7, :b9 or :n9)
    kernels_tuple = _kernels_for_grid(kernels_tuple, is_nonuniform)
    derivatives_tuple = derivative isa NTuple{N,Int} ? derivative :
                    derivative isa Int ? ntuple(_ -> derivative, N) :
                    derivative isa NTuple{1,Int} ? ntuple(_ -> derivative[1], N) :
                    throw(ArgumentError("Invalid derivative specification: $derivative."))
    is_integral = any(d -> derivatives_tuple[d] < 0, 1:N)

    # the boundary condition: `nothing` lets the grid decide — `:detect` on a uniform grid,
    # and on a nonuniform grid `:kernel`, the kernel's own ghost extrapolation (the
    # Vandermonde ghosts of the b-kernels, the three-knot rule of :n3), which is the only
    # rule there
    bc = bc === nothing ? (is_nonuniform ? :kernel : :detect) : bc
    bcs_tuple = bc isa NTuple{N,Tuple{Symbol,Symbol}} ? bc :
                    bc isa Tuple{Symbol,Symbol} ? ntuple(_ -> bc, N) :
                    bc isa NTuple{1,Tuple{Symbol,Symbol}} ? ntuple(_ -> bc[1], N) :
                    bc isa Symbol ? ntuple(_ -> (bc, bc), N) :
                    throw(ArgumentError("Invalid bc specification: $bc."))
    if is_nonuniform && any(d -> bcs_tuple[d] != (:kernel, :kernel), 1:N)
        throw(ArgumentError("bc = $bc is not supported on nonuniform grids: the ghost " *
                            "values are the kernel's own extrapolation there " *
                            "(bc = :kernel). Leave bc at its default."))
    elseif !is_nonuniform && any(d -> :kernel in bcs_tuple[d], 1:N)
        throw(ArgumentError("bc = :kernel is the ghost rule of nonuniform grids; on a " *
                            "uniform grid use :detect, :poly, :quadratic, :linear or " *
                            ":periodic."))
    end

    # periodic extrapolation wraps every dimension by its period
    is_periodic_extrap = extrap == :periodic || extrap == Periodic()
    # a period needs something periodic to read it: the boundary condition of its dimension
    # or the extrapolation
    if !is_periodic_extrap
        for d in 1:N
            if _period_given(period, d) && bcs_tuple[d] != (:periodic, :periodic)
                throw(ArgumentError("period is given for dimension $d, but nothing is " *
                                    "periodic there. Set bc = :periodic for that " *
                                    "dimension, or extrap = :periodic."))
            end
        end
    end

    # lazy by default when eager expansion would build a large coefficient array (uniform
    # grids, no antiderivatives; see `_default_lazy`). Lazy ghosts and stored integral tails
    # (`fast`) are independent choices.
    lazy = lazy === nothing ?
           (!is_nonuniform &&
            _default_lazy(size(values), kernels_tuple, derivatives_tuple)) :
           lazy

    if is_nonuniform && (extrap == :natural || extrap == Natural())
      throw(ArgumentError("Natural extrapolation (extrap = :natural) is not supported on " *
                          "nonuniform grids: it continues the uniform ghost polynomial " *
                          "linearly beyond the data. Use :flat, :line, :periodic or " *
                          ":throw."))
    elseif is_integral && is_nonuniform
      throw(ArgumentError("Antiderivatives (derivative < 0) are not supported on " *
                          "nonuniform grids."))
    elseif is_integral && lazy
      throw(ArgumentError("Antiderivatives (derivative < 0) are not supported in lazy " *
                          "mode."))
    elseif is_integral && is_periodic_extrap
      throw(ArgumentError("Antiderivatives (derivative < 0) are not supported with " *
                          "extrap = :periodic: an antiderivative does not repeat. " *
                          "Inside the grid it can still use bc = :periodic."))
    elseif is_integral && (extrap == :natural || extrap == Natural())
      throw(ArgumentError("Antiderivatives (derivative < 0) are not supported with " *
                          "extrap = :natural: it extends the grid by its ghost points, " *
                          "so the antiderivative would be zero at the outermost ghost " *
                          "point instead of at the first knot. Use extrap = :line, " *
                          "which continues it in a straight line."))
    end

    # Check sufficiency per dimension (uniform grids: the polynomial ghost tables need
    # enough knots)
    bcs_tuple = ntuple(N) do d
        if !is_nonuniform && :poly in bcs_tuple[d] &&
           size(values, d) < minimum_polynomial_bc_points[kernels_tuple[d]]
            # replace :poly with :linear
            bcs_tuple[d] == (:poly,:poly) ? (:linear,:linear) :
                    bcs_tuple[d][1] == :poly ? (:linear, bcs_tuple[d][2]) :
                                               (bcs_tuple[d][1], :linear)
        else
            bcs_tuple[d]
        end
    end

    if extrap == :natural || extrap == Natural()
        return _build_natural(knots_tuple, values, kernels_tuple, fast,
                              bcs_tuple, derivatives_tuple, lazy, period)
    end
    return _build_interpolant(knots_tuple, values, kernels_tuple, bcs_tuple,
                       derivatives_tuple, extrap, lazy, fast, period)
end

# Whether the `period` keyword names a period for dimension `d`: one length holds for every
# dimension, a tuple entry for its own
function _period_given(period, d::Int)
    if period isa Real
        return true
    elseif period isa Tuple
        return d <= length(period) && period[d] !== nothing
    else
        return false
    end
end

function _build_interpolant(knots::NTuple{N,AbstractVector}, values::AbstractArray{T,N},
                    kernel::NTuple{N,Symbol},
                    bc::NTuple{N,Tuple{Symbol,Symbol}},
                    derivative::NTuple{N,Int},
                    extrap::Union{Symbol,AbstractExtrapolation},
                    lazy::Bool, fast::Bool, period) where {T,N}
    itp = ConvolutionInterpolation(knots, values;
                                  kernel, bc, derivative, lazy, fast, period)
    return ConvolutionExtrapolation(itp, _extrap_type(extrap))
end

function _build_natural(knots::NTuple{N,AbstractVector}, values::AbstractArray{T,N},
                        kernel::NTuple{N,Symbol}, fast::Bool,
                        bc::NTuple{N,Tuple{Symbol,Symbol}},
                        derivative::NTuple{N,Int},
                        lazy::Bool, period) where {T,N}
    # Natural extrapolation extends the data by its ghost values once (eager, with the
    # requested bc and, for a periodic bc, its period), then interpolates the extended data
    # with linear ghosts beyond them
    itp = ConvolutionInterpolation(knots, values; kernel, bc, derivative, lazy=false, fast,
                                   period)
    bc = ntuple(_ -> (:linear,:linear), N) # overwrites
    itp = ConvolutionInterpolation(itp.knots, itp.coefs; kernel, bc, derivative, lazy, fast)
    return ConvolutionExtrapolation(itp, Line())
end

const minimum_polynomial_bc_points = Dict(
    :a0 => 2,
    :a1 => 2,
    :a3 => 4,
    :a4 => 4,
    :a5 => 4,
    :a7 => 4,
    :b5 => 6,
    :b7 => 8,
    :b9 => 8,
    :b11 => 8,
    :b13 => 8,
    :c7 => 8,
    :c9 => 10,
    :c13 => 14
)

function _extrap_type(s::AbstractExtrapolation)
    return s
end

function _extrap_type(s::Symbol)
    if s == :throw
        return Throw()
    elseif s == :line
        return Line()
    elseif s == :flat
        return Flat()
    elseif s == :natural
        return Natural()
    elseif s == :periodic
        return Periodic()
    else
        throw(ArgumentError("Unknown extrapolation type: $s, must be :throw, :line, " *
                            ":flat, :natural or :periodic."))
    end
end