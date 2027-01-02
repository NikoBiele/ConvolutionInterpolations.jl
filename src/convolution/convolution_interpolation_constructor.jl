"""
    ConvolutionInterpolation(knots, vs::AbstractArray{E,N}; kwargs...) where {E,N}

Construct a convolution interpolation object with exact kernel weights. Evaluation is
independent of the grid size on a uniform axis; a nonuniform axis adds a search for the
cell, and antiderivatives built with `fast = false` sum over the data. This is the
lower-level constructor — most users should prefer `convolution_interpolation`, which wraps
this with extrapolation handling and the default choices of kernel and mode.

On a uniform grid every kernel, derivative and antiderivative order is available. On a grid
with a nonuniform axis `:a4` and the `b` and `c` kernels, whose weights are tabulated for
the knots at construction, can be combined freely across the axes, while `:a0`, `:a1` and
`:a3` must be used on every axis; `:a5`, `:a7`, antiderivatives and lazy ghosts are not
available there.

# Arguments
- `knots`: Vector or range (1D) or tuple of vectors/ranges (N-D) of grid coordinates.
- `vs`: Array of values at the grid points. The elements may be static vectors or matrices,
  each component treated as its own scalar array (see `convolution_interpolation`).

# Keyword Arguments
- `kernel::Symbol=:auto`: Convolution kernel to use. The default depends on the dimension,
  to reflect the tensor-product cost: `:b7` in 1-2D, `:b5` in 3D, `:a4` in 4-5D and `:a3`
  above. On a grid with a nonuniform axis it is `:b5` in 1-3D, `:a4` in 4-5D and `:a3`
  above, or a wider kernel where the highest derivative order needs one: `:a4` for order
  1, `:b5` for order 2, `:b7` for order 3, `:b9` for order 4 and `:c9` for order 5.
  - `a`-series: `:a0` (nearest), `:a1` (linear), `:a3` (cubic), `:a4` (cubic, 4th order),
    `:a5` (quintic), `:a7` (septic)
  - `b`-series: `:b5`, `:b7`, `:b9`, `:b11`, `:b13`
  - `c`-series: `:c7` (8th order), `:c9` (10th order), `:c13` (14th order), with the same
    order and smoothness on every grid
  - `:n3`, `:n4`, `:n5`, `:n7`, `:n9`: the forms of `:a3`, `:a4`, `:b5`, `:b7` and `:b9` on
    a grid with a nonuniform axis; the grid picks the form, whichever name is given
- `bc=nothing`: Boundary condition for the ghost values at the domain edges: `:detect`,
  `:poly`, `:linear`, `:quadratic` or `:periodic`, as a Symbol, a `(left, right)` pair or
  one pair per dimension. `nothing` means `:detect` on a uniform grid and `:kernel` on a
  nonuniform grid, where the ghost values are the kernel's own extrapolation and `:kernel`
  is the only rule. With `:periodic`, which is given for both sides of a dimension, the
  ghost values are copies of the data one period away (see `period`).
- `period=nothing`: The period of periodic data: a length in the units of the knots, one for
  every dimension or a tuple with a length or `nothing` per dimension. `nothing` means the
  width of the data: the data cover exactly one period, the first value repeated as the
  last. A shorter period is for data that cover more than one period, not necessarily a
  whole number of them; it must be a whole number of grid spacings and at most the width of
  the data, on a uniform grid. The interpolant stores it in grid spacings, for the periodic
  boundary condition and for periodic extrapolation by `ConvolutionExtrapolation`.
- `derivative::Union{Int,NTuple{N,Int}}=0`: Derivative order to evaluate, one value for all
  dimensions or one per dimension, on a uniform grid up to 1 for the `a` kernels, 3 for
  `:b5` and 5 for `:b7`–`:b13` (see `convolution_interpolation` for the reasons, and the
  README kernel tables). On a nonuniform axis `:a3` supports none, `:a4` the first, and
  `:b5`, `:b7`, `:b9`, `:b11` and `:b13` up to 2, 3, 4, 5 and 7; those of `:b11` and `:b13`
  jump at the knots there. On every grid the limit is 4 for `:c7`, 5 for `:c9` and 8 for
  `:c13`.
  `derivative=-m` evaluates the m-fold antiderivative, anchored at zero at the leftmost
  interior knot, up to order 2 for `:a0`/`:a1`, 4 for the other `a`-series kernels, 6 for
  `:b5`, 8 for `:b7`–`:b13` and `:c7`, 10 for `:c9` and 14 for `:c13`. Orders may be mixed
  per dimension, e.g. `(-2, 0)` or `(-1, 1)`.
- `lazy::Union{Nothing,Bool}=nothing`: When `true`, skip ghost point expansion at
  construction time. The raw values are stored directly and ghost points are computed on the
  fly during evaluation near boundaries, with exactly the values eager expansion would
  store. When `false`, all ghost points are expanded at construction. The default,
  `nothing`, chooses lazy mode when eager expansion would build more than 2²⁷ coefficients
  (1 GiB in `Float64`) or compute more than 2²⁴ ghost points (a fraction of a second of
  construction) and there are no antiderivatives, and eager mode otherwise. Automatically
  disabled for `:a0` and `:a1`, and not available on nonuniform grids.
- `fast::Bool=true`: Whether antiderivatives store their region tails at construction (the
  left-of-stencil sums of every region), which makes every evaluation independent of the
  grid size. Together with the coefficients they take as many arrays of the size of the data
  as the product of `1 + m` over the integrated axes, with `m` the order of each. An error
  is raised if that exceeds the memory of the machine. With `fast = false` nothing beyond the
  coefficients is stored and each antiderivative evaluation sums over the coefficients up to
  the stencil instead: O(data) per query, no extra memory. Interpolation and derivatives are
  identical either way.

# Returns
A `ConvolutionInterpolation` object callable at arbitrary points within the grid domain.
Does not handle extrapolation — use `convolution_interpolation` or wrap in
`ConvolutionExtrapolation` for that.

See also: [`convolution_interpolation`](@ref), [`ConvolutionInterpolation`](@ref),
[`ConvolutionExtrapolation`](@ref).
"""
function ConvolutionInterpolation(knots::Union{AbstractVector,NTuple{N,AbstractVector}},
                                  vs::AbstractArray{E,N};
                                  kernel::Union{Symbol,NTuple{N,Symbol}}=:auto,
                                  bc::Union{Nothing,Symbol,Tuple{Symbol,Symbol},
                                            NTuple{N,Tuple{Symbol,Symbol}}}=nothing,
                                  derivative::Union{Int,NTuple{N,Int}}=0,
                                  lazy::Union{Nothing,Bool}=nothing,
                                  fast::Bool=true,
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
    derivatives_tuple = derivative isa NTuple{N,Int} ? derivative :
                    derivative isa Int ? ntuple(_ -> derivative, N) :
                    derivative isa NTuple{1,Int} ? ntuple(_ -> derivative[1], N) : 
                    throw(ArgumentError("Invalid derivative specification: $derivative."))

    # the grid picks the form of the kernel: :a3, :a4, :b5, :b7 and :b9 on a uniform grid
    # are :n3, :n4, :n5, :n7 and :n9 on a nonuniform one, whichever name is given
    kernels_tuple = _kernels_for_grid(kernels_tuple, is_nonuniform)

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
    # a periodic dimension is periodic at both ends
    if any(d -> :periodic in bcs_tuple[d] && bcs_tuple[d] != (:periodic, :periodic), 1:N)
        throw(ArgumentError("bc = :periodic must be given for both sides of a " *
                            "dimension: the ghost values of each end are copies from " *
                            "the other. Got bc = $bc."))
    end

    # the period per dimension in grid spacings (the data width when none is given). A grid
    # with a nonuniform axis takes no period on any axis, so every axis counts as
    # nonuniform there.
    periods_tuple = _periods_in_spacings(period, knots_tuple,
                                         ntuple(_ -> !is_nonuniform, N))

    if is_nonuniform
        # kernels with weight tables can be mixed freely; the others need one on every axis
        all_table_kernels = all(k -> k in TABLE_KERNELS, kernels_tuple)
        all_the_same = allequal(kernels_tuple) && kernels_tuple[1] in (:n3, :a0, :a1)
        if !all_table_kernels && !all_the_same
            throw(ArgumentError("Nonuniform interpolation requires all kernels in all " *
                                "dimensions to be either:\n" *
                                "          - all from :a4 (:n4), :b5 (:n5), " *
                                ":b7 (:n7), :b9 (:n9), :b11, :b13, :c7, :c9 and " *
                                ":c13,\n" *
                                "          - all :a3 (:n3) kernels,\n" *
                                "          - all :a0 kernels or\n" *
                                "          - all :a1 kernels.\n" *
                                "Got: $kernel."))
        end
        if any(d -> derivatives_tuple[d] < 0, 1:N)
            throw(ArgumentError("Antiderivatives (derivative < 0) are not supported on " *
                                "nonuniform grids."))
        end
        if lazy === true
            throw(ArgumentError("Lazy mode is not supported on nonuniform grids: their " *
                                "ghost values are computed at construction."))
        end
        # derivatives: up to each kernel's highest order on the grid of its own axis. Most
        # kernels with weight tables evaluate a uniform axis as their uniform kernel. :n7
        # and :n9 have their nonuniform form on every axis, and so do the kernels without
        # tables, which have no derivatives there.
        for d in 1:N
            derivatives_tuple[d] > 0 || continue
            k = kernels_tuple[d]
            as_uniform = uniform_dims[d] && _has_uniform_tables(k)
            if as_uniform
                max_order = _max_derivative_order(_uniform_form(k), false)
                grid = "along a uniform axis"
            else
                max_order = _max_derivative_order(k, true)
                grid = "on a grid with a nonuniform axis"
            end
            derivatives_tuple[d] <= max_order ||
                throw(ArgumentError("Kernel :$k supports derivatives up to order " *
                                    "$max_order $grid (dimension $d). Got derivative = " *
                                    "$(derivatives_tuple[d]). A wider kernel supports " *
                                    "higher orders, up to 5 with the default kernel."))
        end
        return _build_nonuniform_convolution(knots_tuple, vs, bcs_tuple, uniform_dims,
                                             Val(kernels_tuple), Val(derivatives_tuple))
    end

    # the boundary rules: known by name, and with enough values to read. :linear reads two
    # values and :quadratic three; the others fall back to :linear on a short axis. A
    # kernel without ghost points (:a0, :a1) reads none.
    for d in 1:N
        for rule in bcs_tuple[d]
            rule in (:detect, :poly, :linear, :quadratic, :periodic) ||
                throw(ArgumentError("Unknown boundary condition :$rule (dimension $d). " *
                                    "Use :detect, :poly, :quadratic, :linear or " *
                                    ":periodic."))
        end
        has_ghosts = get_equations_for_degree(kernels_tuple[d]) > 1
        if has_ghosts && :quadratic in bcs_tuple[d] && size(vs, d) < 3
            throw(ArgumentError("bc = :quadratic needs at least 3 knots, got " *
                                "$(size(vs, d)) along dimension $d. Use :linear."))
        end
    end

    # lazy by default when eager expansion would build a large coefficient array (no
    # antiderivatives; see `_default_lazy`)
    lazy = lazy === nothing ? _default_lazy(size(vs), kernels_tuple, derivatives_tuple) :
                              lazy

    # lazy mode deliberately skips, so the two cannot be combined
    if lazy && any(d -> derivatives_tuple[d] < 0, 1:N)
        throw(ArgumentError("Antiderivatives (derivative < 0) are not supported in lazy " *
                            "mode."))
    end
    # an antiderivative sums over every knot, so a single NaN would spoil all of it
    if any(<(0), derivatives_tuple) && _scattered_has_nan(vs)
        throw(ArgumentError("Antiderivatives (derivative < 0) need a value at every " *
                            "knot, but the data contain NaN. A scattered fit with " *
                            "support = :data leaves knots out in this way; use " *
                            "support = :box there."))
    end

    # antiderivatives of order 2 and higher (derivative = -M, M ≥ 2): up to each kernel's
    # highest integral order, in every dimension
    for d in 1:N
        derivatives_tuple[d] < -1 || continue
        M = -derivatives_tuple[d]
        max_order = _max_integral_order[kernels_tuple[d]]
        M <= max_order ||
            throw(ArgumentError("Kernel :$(kernels_tuple[d]) supports antiderivatives up " *
                                "to order $max_order (derivative = -$max_order). Got " *
                                "derivative = -$M."))
    end

    # derivatives: up to each kernel's highest order on a uniform grid (second-order
    # convergence or better, and a continuous derivative), in every dimension
    for d in 1:N
        derivatives_tuple[d] > 0 || continue
        max_order = _max_derivative_order(kernels_tuple[d], false)
        derivatives_tuple[d] <= max_order ||
            throw(ArgumentError("Kernel :$(kernels_tuple[d]) supports derivatives up to " *
                                "order $max_order on a uniform grid. Higher ones are " *
                                "not continuous or converge below second order. Got " *
                                "derivative = $(derivatives_tuple[d])."))
    end

    return _build_uniform_convolution(knots_tuple, vs, bcs_tuple,
                                      Val(kernels_tuple), Val(lazy),
                                      Val(derivatives_tuple), Val(fast);
                                      periods = periods_tuple)
end

"""
    _periods_in_spacings(period, knots::NTuple{N,AbstractVector},
                         uniform_dims::NTuple{N,Bool}) where {N}

The `period` keyword as a whole number of grid spacings per dimension, checked.

`period` is `nothing` (every dimension repeats after its data width), one length for every
dimension, or a tuple with a length or `nothing` per dimension. A length is in the units of
the knots. It must be positive, a whole number of grid spacings to within the rounding of
the knots (the tolerance of `is_uniform_grid`) and at most the data width; a nonuniform
dimension accepts only `nothing`. Throws an `ArgumentError` otherwise.
"""
function _periods_in_spacings(period, knots::NTuple{N,AbstractVector},
                              uniform_dims::NTuple{N,Bool}) where {N}
    if period === nothing || period isa Real
        lengths = ntuple(_ -> period, N)
    elseif period isa Tuple && length(period) == N &&
           all(p -> p === nothing || p isa Real, period)
        lengths = period
    else
        throw(ArgumentError("Invalid period specification: $period. Give one length, " *
                            "or a tuple with a length or `nothing` per dimension."))
    end
    return ntuple(d -> _period_in_spacings(lengths[d], knots[d], uniform_dims[d], d), N)
end

# One dimension of `_periods_in_spacings`: the period `len` of dimension `d`, whose knots
# are `knots`, as a whole number of grid spacings
function _period_in_spacings(len, knots::AbstractVector, uniform::Bool, d::Int)
    # the data width in grid spacings: the period when none is given
    width_spacings = length(knots) - 1
    if len === nothing
        return width_spacings
    end
    if !uniform
        throw(ArgumentError("period = $len is not supported on a nonuniform grid " *
                            "(dimension $d): a period is a whole number of grid " *
                            "spacings. Leave it at `nothing`, the data width."))
    end
    F = typeof(float(first(knots)))           # floating-point type of the knots
    lo = F(first(knots))
    hi = F(last(knots))
    p = F(len)
    if !(isfinite(p) && p > 0)
        throw(ArgumentError("period must be a positive length (dimension $d). Got " *
                            "period = $len."))
    end
    # largest difference the rounding of the knots and of the period explains, as in
    # `is_uniform_grid`
    tol = 16 * eps(F) * max(abs(lo), abs(hi), p)
    h = (hi - lo) / width_spacings            # grid spacing
    m = round(Int, p / h)                     # the period in grid spacings
    if p > (hi - lo) + tol || m > width_spacings
        throw(ArgumentError("period = $len is longer than the data (dimension $d), " *
                            "which span $(hi - lo). The data must cover at least one " *
                            "period."))
    end
    if m < 1 || abs(p - m * h) > tol
        throw(ArgumentError("period = $len is not a whole number of grid spacings " *
                            "(dimension $d): the spacing is $h, so period / spacing = " *
                            "$(p / h)."))
    end
    return m
end

"""
    _check_grid(knots, values)

Validate the grid of an interpolant, throwing an `ArgumentError` otherwise: along every
dimension the knots match the data in number, there are at least two of them, and they are
finite and strictly increasing. The evaluators find the cell of a point from the knots and
read the coefficients there without a bounds check, so a grid that fails any of these would
give wrong values without an error.
"""
function _check_grid(knots::NTuple{N,AbstractVector},
                     values::AbstractArray{E,N}) where {E,N}
    for d in 1:N
        x = knots[d]
        n = length(x)
        # the evaluators count from 1 without a bounds check
        if firstindex(x) != 1 || firstindex(values, d) != 1
            throw(ArgumentError("knots and values must have indices that start at 1 " *
                                "(dimension $d). For an offset array, pass " *
                                "collect(values)."))
        end
        if n != size(values, d)
            throw(ArgumentError("knots has $n knots along dimension $d, but values has " *
                                "$(size(values, d)) entries there."))
        end
        if n < 2
            throw(ArgumentError("at least 2 knots are needed along dimension $d, got $n."))
        end
        # a NaN fails every comparison, and an infinite knot can only be the first or last
        if !_strictly_increasing(x) || !isfinite(x[1]) || !isfinite(x[n])
            throw(ArgumentError("knots must be finite and strictly increasing along " *
                                "dimension $d."))
        end
    end
    return nothing
end

"""
    _strictly_increasing(x::AbstractVector)

Whether every element of `x` is larger than the one before it. A range computes each element
when it is read, which would take as long as the rest of the construction in 1D, so its step
decides where it can: the elements of a range cannot coincide when the step is clear of the
rounding at its larger end. A range with a smaller step is read like any other vector.
"""
_strictly_increasing(x::AbstractVector) = all(i -> x[i] < x[i+1], 1:length(x)-1)
function _strictly_increasing(x::AbstractRange)
    largest = float(max(abs(first(x)), abs(last(x))))
    if step(x) > 4 * eps(largest)
        return true
    end
    return invoke(_strictly_increasing, Tuple{AbstractVector}, x)
end

# Interpolant on a grid whose axes are all uniform. `periods` is the period per axis in grid
# spacings (the data width by default): the periodic boundary rule copies its ghost values
# that far, and the interpolant stores it for lazy ghosts and periodic extrapolation.
function _build_uniform_convolution(knots::NTuple{N,AbstractVector},
                                    vs::AbstractArray{E,N},
                                    bc::BCT,
                                    ::Val{KS},
                                    ::Val{LZ},
                                    ::Val{DV},
                                    ::Val{FAST}=Val(true);
                                    periods::NTuple{N,Int}=ntuple(d -> size(vs, d) - 1, N)
                                    ) where {E,N,BCT<:Tuple,KS,LZ,DV,FAST}
    _check_grid(knots, vs)
    # integer data are converted once, and the interpolant built from the result
    if _component_type(E) <: Integer
        return _build_uniform_convolution(knots, _float_data(vs), bc, Val(KS), Val(LZ),
                                          Val(DV), Val(FAST); periods)
    end

    # the coordinate type: the data's element type, or the type of its components
    T = _coordinate_type(E)
    kernel = KS
    derivative = DV

    eqs = ntuple(d -> get_equations_for_degree(kernel[d]), N)
    n_integral = _count_integrals(Val{DV}())

    h = ntuple(d -> (last(knots[d]) - first(knots[d]))/(length(knots[d]) - 1), N)

    all_kernels_low_order = all(d -> kernel[d] == :a0 || kernel[d] == :a1, 1:N)
    without_ghosts = LZ || all_kernels_low_order

    # antiderivatives store their region tails only when asked for (fast = true) and for at
    # most 3 integral dimensions; without them every evaluation sums over the coefficients
    # directly
    stores_tails = FAST && 1 <= n_integral <= 3
    if stores_tails
        # refused here, before anything is built
        n_ghosts = without_ghosts ? ntuple(_ -> 0, N) : ntuple(d -> 2 * (eqs[d] - 1), N)
        _check_integral_memory(E, size(vs) .+ n_ghosts, derivative)
    end

    coefs, knots_new = if without_ghosts
        _build_lazy_coefs(knots, vs)
    else
        _build_eager_coefs(knots, vs, eqs, bc, kernel, h, Val(false); periods)
    end
    x0 = ntuple(d -> T(first(knots_new[d])), N)

    anchor = ntuple(d -> derivative[d] < 0 ? knots_new[d][eqs[d]] : zero(T), N)

    kernel_type = ntuple(d -> nothing, N)
    dimension = N <= 3 ? Val(N) : HigherDimension(Val(N))
    integral_dimension = n_integral <= 3 ? Val(n_integral) :
                                           HigherDimension(Val(n_integral))

    do_type = _build_do_type(Val{DV}())

    kernels = _build_kernel_sym(Val{KS}(), Val{DV}())

    domain_size = ntuple(d -> size(vs, d), N)

    # integrals of any order in any dimension: exact anchoring and entry tables per integral
    # dimension, and the left tails of every region (tails only for at most 3 integral
    # dimensions)
    if any(<(0), derivative)
        integral_taylor = ntuple(
            d -> derivative[d] < 0 ?
                 _anchor_taylor_table(T, kernel[d], -derivative[d], eqs[d]) :
                 Matrix{T}(undef, 0, 0), N)
        integral_entries = ntuple(
            d -> derivative[d] < 0 ?
                 _near_anchor_entries(T, kernel[d], -derivative[d], eqs[d]) :
                 Matrix{T}(undef, 0, 0), N)
        if stores_tails
            integral_tails = _build_region_tails(coefs, kernel, derivative, eqs)
        else
            integral_tails = Vector{Array{E,N}}[]
        end
    else
        integral_taylor = ntuple(_ -> Matrix{T}(undef, 0, 0), N)
        integral_entries = ntuple(_ -> Matrix{T}(undef, 0, 0), N)
        integral_tails = Vector{Array{E,N}}[]
    end

    # every axis is uniform: no nonuniform data
    nonuniform = ntuple(_ -> nothing, N)

    return ConvolutionInterpolation{T,N,n_integral,typeof(coefs),typeof(knots_new),
                                    typeof(kernel_type),typeof(dimension),
                                    typeof(kernels),typeof(eqs),
                                    typeof(bc),typeof(do_type),
                                    typeof(Val{LZ}()),typeof(integral_dimension),
                                    typeof(domain_size),typeof(nonuniform),
                                    typeof(integral_tails)}(
        coefs, domain_size, knots_new, h, x0, kernel_type, dimension, kernels, eqs,
        bc, do_type, Val{LZ}(), anchor, integral_dimension,
        integral_taylor, integral_entries, integral_tails, nonuniform, periods,
    )
end

# Interpolant on a grid with nonuniform axes (no antiderivatives, no lazy ghosts). The
# kernels are all from `TABLE_KERNELS` (uniform axes among them get the tables of their own
# spacing, so one ghost rule holds on every axis), all :n3, all :a0 or all :a1; the keyword
# constructor has checked this. Each axis stores what `_axis_stencil` needs in `nonuniform`.
function _build_nonuniform_convolution(knots::NTuple{N,AbstractVector},
                                       vs::AbstractArray{E,N},
                                       bc::BCT,
                                       uniform_dims::NTuple{N,Bool},
                                       ::Val{KS},
                                       ::Val{DV}) where {E,N,BCT<:Tuple,KS,DV}
    _check_grid(knots, vs)
    # integer data are converted once, and the interpolant built from the result
    if _component_type(E) <: Integer
        return _build_nonuniform_convolution(knots, _float_data(vs), bc, uniform_dims,
                                             Val(KS), Val(DV))
    end

    # the ghost values are extrapolated from a fixed number of knots at each end: the degree
    # of a kernel with weight tables plus one, and three for :n3
    for d in 1:N
        k = KS[d]
        if k in TABLE_KERNELS
            needed = nonuniform_b_params(k)[2] + 1
        elseif k === :n3
            needed = 3
        else
            needed = 2
        end
        if size(vs, d) < needed
            throw(ArgumentError("Kernel :$k needs at least $needed knots along every " *
                                "dimension of a grid with a nonuniform axis, got " *
                                "$(size(vs, d)) along dimension $d. A kernel with a " *
                                "smaller number needs fewer: :b5 needs 6, :a4 needs 4, " *
                                ":a3 needs 3 and :a1 needs 2."))
        end
    end

    # the coordinate type: the data's element type, or the type of its components
    T = _coordinate_type(E)
    kernel = KS
    derivative = DV
    domain_size = ntuple(d -> size(vs, d), N)
    knots_t = ntuple(d -> eltype(knots[d]) === T ? knots[d] : collect(T, knots[d]), N)
    h = ntuple(_ -> one(T), N)                      # derivatives scale by the local spacing

    if all(k -> k in TABLE_KERNELS, kernel)
        # per-interval weight tables and M_eqs ghost knots per side on every axis
        nb = ntuple(N) do d
            if uniform_dims[d] && _has_uniform_tables(kernel[d])
                precompute_uniform_b_all(knots_t[d], kernel[d], derivative[d])
            else
                precompute_nonuniform_b_all(knots_t[d], kernel[d], derivative[d])
            end
        end
        nonuniform = ntuple(d -> nb[d][1], N)
        knots_new = ntuple(d -> nb[d][2], N)
        eqs = ntuple(d -> nonuniform_b_params(kernel[d])[1], N)
        coefs = create_nonuniform_b_coefs_perdim(vs, knots_t, kernel)
    elseif kernel[1] === :n3
        # closed-form cubic weights from the local spacing, one ghost per side
        nonuniform = ntuple(_ -> Val(:nonuniform), N)
        eqs = ntuple(_ -> 2, N)
        coefs, knots_new = create_nonuniform_coefs(vs, knots_t, degree = :n3)
    else
        # :a0 / :a1 read the raw values; the knots get one ghost per side for the cell
        # search
        nonuniform = ntuple(_ -> Val(:nonuniform), N)
        eqs = ntuple(_ -> 1, N)
        coefs = vs
        knots_new = ntuple(N) do d
            k = knots_t[d]
            vcat(k[1] - (k[2] - k[1]), k, k[end] + (k[end] - k[end-1]))
        end
    end

    x0 = ntuple(d -> T(first(knots_new[d])), N)
    anchor = ntuple(_ -> zero(T), N)
    kernel_type = ntuple(_ -> nothing, N)
    dimension = N <= 3 ? Val(N) : HigherDimension(Val(N))
    integral_dimension = Val(0)
    do_type = _build_do_type(Val{DV}())
    kernels = NonUniformMixedOrderKernel(Val(KS))
    integral_taylor = ntuple(_ -> Matrix{T}(undef, 0, 0), N)
    integral_entries = ntuple(_ -> Matrix{T}(undef, 0, 0), N)
    integral_tails = Vector{Array{E,N}}[]
    # the period per axis in grid spacings: on a nonuniform grid always the data width
    periods = ntuple(d -> domain_size[d] - 1, N)

    return ConvolutionInterpolation{T,N,0,typeof(coefs),typeof(knots_new),
                                    typeof(kernel_type),typeof(dimension),
                                    typeof(kernels),typeof(eqs),
                                    typeof(bc),typeof(do_type),
                                    typeof(Val(false)),typeof(integral_dimension),
                                    typeof(domain_size),typeof(nonuniform),
                                    typeof(integral_tails)}(
        coefs, domain_size, knots_new, h, x0, kernel_type, dimension, kernels, eqs,
        bc, do_type, Val(false), anchor, integral_dimension,
        integral_taylor, integral_entries, integral_tails, nonuniform, periods,
    )
end

@generated function _build_do_type(::Val{D}) where D
    if any(<(0), D)
        # every integral: any orders, possibly mixed with interpolation or derivatives
        return :(IntegralOrders{$D}())
    else
        return :(DerivativeOrder(Val($D)))
    end
end

# Number of integral dimensions (negative derivative orders), as a compile-time constant
@generated function _count_integrals(::Val{D}) where D
    return :($(count(<(0), D)))
end

# Lazy ghosts: the raw values and knots are stored as they are
function _build_lazy_coefs(knots::NTuple{N,AbstractVector},
                           vs::AbstractArray{T,N}) where {T,N}
    return vs, knots
end

# Eager ghosts: the knots extended by eqs − 1 per side and the coefficients with the ghost
# values of the boundary rule `bc` (see `create_convolutional_coefs`). `periods` is the
# period per axis in grid spacings, read on the axes whose rule is :periodic.
function _build_eager_coefs(knots::NTuple{N,AbstractVector}, vs::AbstractArray{T,N},
                            eqs, bc, kernel, h, ::Val{UG};
                            periods::NTuple{N,Int}=ntuple(d -> size(vs, d) - 1, N)
                            ) where {T,N,UG}
    knots_new = expand_knots(knots, ntuple(d -> eqs[d]-1, N))
    coefs = create_convolutional_coefs(vs, h, eqs, bc, kernel, Val(UG); periods)
    return coefs, knots_new
end

@generated function _build_kernel_sym(::Val{KS}, ::Val{DV}) where {KS, DV}
    N = length(KS)
    high = any(k -> k in (:a3, :a4, :a5, :a7, :b5, :b7, :b9, :b11, :b13, :c7, :c9, :c13),
               KS)
    low  = any(k -> k in (:a0,:a1), KS)
    keq  = allequal(KS)
    deq  = allequal(DV)
    T = if deq
        if high && low;        :(FullMixedOrderKernel(Val{$KS}()))
        elseif high && keq;    :(HigherOrderKernel(Val{$KS}()))
        elseif high;           :(HigherOrderMixedKernel(Val{$KS}()))
        elseif low && keq;     :(LowerOrderKernel(Val{$KS}()))
        else;                  :(LowerOrderMixedKernel(Val{$KS}()))
        end
    else
        if high && low;        :(FullMixedOrderKernel(Val{$KS}()))
        elseif high;           :(HigherOrderMixedKernel(Val{$KS}()))
        else;                  :(LowerOrderMixedKernel(Val{$KS}()))
        end
    end
    return T
end