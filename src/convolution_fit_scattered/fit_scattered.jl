"""
    fit_scattered(points, values; kwargs...)

Fit scattered data with a convolution interpolant on a grid over the data's bounding box.

The tensor-product kernel basis lives on a grid covering the data's bounding
box: uniform by default, or, with `grid = :adaptive`, with per-axis knots that
follow the density of the points. Ghost coefficients are eliminated before the
solve using the package's polynomial boundary condition (the Vandermonde ghost
extrapolation of the nonuniform kernels on nonuniform grids), so the solution
is a completed grid consistent with `bc = :poly`. Because the kernels are
cardinal on the grid, the fitted interior coefficients are the interpolant's
values at the interior knots. The result is therefore ordinary gridded data, and
`convolution_interpolation` turns it into an interpolant with derivatives and,
on a uniform grid, integrals.

Two modes:
- `:exact` (default) interpolates: the fit passes through every data point to
  machine precision, and among the admissible grids the one minimizing a q-th
  order roughness seminorm is selected. For data that can be trusted: noise is
  reproduced like the rest of the data, and it is amplified in derivatives.
- `:smooth` smooths, for noisy data: it minimizes
  `(1/n)·‖A c − f‖² + lambda·Σ_d ∫|∂_d^q s|²`,
  the mean squared misfit plus `lambda` times the roughness (in coordinates
  normalized to the bounding box, so `lambda` does not depend on the grid or the
  units of each axis). By default `lambda` is chosen by generalized
  cross-validation, so no smoothing parameter needs to be tuned. On noise-free
  data it approaches interpolation, less accurately than `:exact`. Needs more
  data points than the penalty's null space has dimensions: `q^D`, i.e. 125 in 3D
  with the default `q = 5`.

# Examples
    # 500 scattered points in 2D, one per column
    pts = rand(2, 500)
    # the signal at the points
    vals = [sin(3p[1]) * cos(2p[2]) for p in eachcol(pts)]
    # fit a grid that reproduces the data
    fit = fit_scattered(pts, vals)
    # interpolate it with the kernel and the boundary condition of the fit
    itp = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc)
    # evaluate anywhere inside the data's box
    itp(0.4, 0.6)
    # the derivative along the first axis, from the same fit
    itp_dx = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc,
                                       derivative = (1, 0))

    # the same signal, measured with noise
    noisy = vals .+ 0.05 .* randn(500)
    # the smoothing is chosen automatically
    fit = fit_scattered(pts, noisy; mode = :smooth)
    # the smoothing parameter and the estimated noise level
    fit.info

    # knots that follow the density of the points
    fit = fit_scattered(pts, vals; grid = :adaptive)

    # a vector field at the points, one static vector per point: a rotation
    using StaticArrays
    field = [SVector(p[2], -p[1]) for p in eachcol(pts)]
    # all components are fitted at once
    fit = fit_scattered(pts, field)
    # the interpolant returns a static vector
    rotation = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc)
    # the curl of the field, as a function; its exact value here is -2
    curl = convolution_curl(rotation)
    curl(0.4, 0.6)

# Arguments
- `points::AbstractMatrix`: `D x Np` matrix; each column is one data point.
- `values::AbstractVector`: `Np` data values. The values are numbers or, with
  `mode = :exact`, static vectors or matrices of numbers (`SVector`, `SMatrix` from
  StaticArrays.jl): a vector field sampled at the points. Every component is then fitted
  exactly as its own values would be, on the same grid, and the components share the
  factorization, which depends on the points alone. With the sparse solvers the fit costs
  little more than that of one component; with `:dual` each component adds its own
  iteration.

# Keyword Arguments
- `kernel::Union{Symbol,NTuple{D,Symbol}}=:auto`: leave it at the default unless
  you need a derivative that the default kernel does not have; `:b5` on a uniform
  grid is then the usual choice. From 2D up the grid is mostly gaps between the data
  points, where the roughness order sets the accuracy and the kernel order hardly
  matters. Unlike on gridded data, a wider kernel therefore gains little; it makes
  the fit slower and its system ill-conditioned. `:b9` and wider are not
  recommended. On a nonuniform grid this shows earlier: from 2D an exact fit with
  any `:b` kernel can fail or be far off between the points. The interpolant must
  use the kernel of the fit, which the result returns.
  - `:auto` for `:exact`: `:b5` in 1D, where it is the fastest and most accurate
    choice; on a uniform grid `:a4` in 2-3D and `:a3` from 4D, on a nonuniform grid
    `:a4` in 2D and `:a3` from 3D.
  - `:auto` for `:smooth`, which coarsens its grid and so keeps wider kernels cheap:
    `:b5` in 1-3D; from 4D `:a4` in 4-5D and `:a3` above on a uniform grid, and
    `:a3` on a nonuniform one.
  - Uniform grids take every kernel from `:a3` up, and `:exact` also `:a1`. `:a1` has
    no ghost points and a data point touches only two knots per axis, which keeps the
    memory of the fit small in many dimensions; its accuracy is that of linear
    interpolation between the fitted knots, and it needs at least `q + 1` knots per
    axis.
  - Nonuniform grids (`grid = :adaptive` or user axes) take `:a3`, `:a4` and the `:b`
    kernels. `:a3` has no derivatives there, `:a4` the first and `:b5` the first two.
- `mode::Symbol=:exact`: `:exact` or `:smooth` (see above).
- `grid::Union{Symbol,Tuple}=:uniform`: the knot axes. `:uniform` is the uniform
  grid over the bounding box. `:adaptive` places the knots of each axis where
  they are needed, blended with the uniform knots by `alpha` and with the ratio
  of adjacent spacings capped at `ratio`. For `:exact` the need is the points: the
  knots sit at the quantiles of the coordinates along each axis, so a dense band
  of points gets a dense band of knots, which is what lets `:exact` interpolate
  clustered points at all. For `:smooth` the need is the signal: the uniform fit
  is made first, and its curvature along each axis places the knots — dense in a
  boundary layer, a step or a fast oscillation, sparse where the fit is flat — and
  the fit is repeated on them, with half the uniform fit's knot count unless
  `gridsize` says otherwise. The grid is still a tensor product, so it helps when
  the need is roughly separable along the axes, not for isolated features; in two
  or more dimensions points can still share a cell of an `:exact` grid where the
  clusters of several axes overlap, and `oversample` is the remedy. A tuple of
  strictly increasing knot vectors, one per axis, is used as given; the vectors
  must cover the data. If the knots are evenly spaced on every axis, the fit is that
  of a uniform grid: the knots are returned as ranges, and the interpolant of the
  fitted grid needs the same `bc` as the fit, `:poly` by default. Nonuniform grids
  give a nonuniform interpolant: no antiderivatives (`derivative = -1`) and
  no lazy construction. With `:b11` and `:b13` construction costs one
  extended-precision projection per interval, so keep their knot counts modest;
  the other kernels have closed-form weights and no such cost.
- `alpha::Real=1.0`, `ratio::Real=2.0` (`grid = :adaptive` only): the blend
  between uniform (`0`) and quantile (`1`) knots, and the largest allowed ratio
  of adjacent knot spacings. The cap keeps the nonuniform kernels and their ghost
  extrapolation well conditioned; raise it for strongly graded data.
- `gridsize::Union{Symbol,Int,NTuple{D,Int}}=:auto`: interior knots per
  dimension. An `Int` or tuple is used as given in both modes. With `:auto`,
  both modes size the grid from `oversample` and the data count. `:smooth`
  fits on that grid first — a coarser grid could absorb part of the signal
  into the residual, where nothing in the fit reveals it — and then, when the
  fitted smoothing needs far fewer knots, refits on the grid that resolves its
  cutoff (about eight knots per cycle), warm-started from `lambda`. The
  returned grid is therefore as coarse as the fit allows; a grid much finer
  than the fit is ill-conditioned and would hold the smoothing short of its
  optimum. With user axes the knot counts are those of the axes, and
  `gridsize` must be `:auto`.
- `oversample::Real=0.0`: grid knots per data spacing when `gridsize=:auto`.
  `0.0` selects the mode default: 0.8 for `:smooth`; for `:exact` 1.6 in 1D,
  2.5 in 2D and 2.0 in 3D and above, since random points in two or more
  dimensions share a grid cell often enough at the 1D density that the fit
  goes least-squares. Points closer together than the local knot spacing
  cannot be interpolated separately on any grid; if `:exact` warns, raise
  `oversample`. `:smooth` warns when the fitted smoothing would need a finer
  grid than this allows (about eight knots per cycle of its cutoff): the fit
  may then be under-resolved, and a larger `oversample` helps.
- `q::Union{Int,Symbol}=:auto`: order of the roughness seminorm. `:smooth`
  penalises the q-th differences along each axis; `:exact` the full isotropic
  `H^q` seminorm from 2D up, every mixed difference of total order `q` included
  (in 1D the two coincide). The isotropic seminorm is the one the polyharmonic
  splines minimise, and it decides what the completion does in the gaps between
  the data points, where from 2D up most of the grid lies: the axis-wise
  differences leave the mixed modes to the data alone, which costs accuracy
  from 3D up, most of all away from the data's centre. It favours features
  without a preferred direction; for a separable signal (a product of
  one-dimensional factors) the axis-wise differences would be the natural
  prior, and the fit is somewhat less accurate there. `:auto` uses, for
  `:smooth`, 5 for every kernel (higher orders make the smoothing system
  ill-conditioned, lower orders are less accurate); for `:exact` in 1D the
  ghost extrapolation's stencil width minus one, at least 5 on uniform grids
  (so 5 for `:b5`, 7 for the `:b7`-class tables); from 2D one order for all
  axes, independent of the kernel: 5, the order that completed the gaps best
  over a range of test functions in two to four dimensions, with 6 a little
  better in 3D and higher orders showing in the constraint violation. On
  nonuniform grids the differences are divided differences scaled to plain
  differences on the local spacing, and `:n3` keeps `q = 4`, the highest order
  whose completion stays bounded where the data thin out towards the bounds
  (the `:b` kernels' full-degree ghost extrapolation oscillates there at any
  `q`, so on such data prefer `:n3`). For data that oscillate everywhere (a
  chirp) no `q` smooths without biasing the signal, and GCV then leaves
  `lambda` near zero: the knot count is the regulariser in that case.
- `lambda::Union{Symbol,Real}=:gcv` (`:smooth` only): the smoothing parameter,
  or `:gcv` to choose it by generalized cross-validation. The `lambda` returned
  by a fit reproduces that fit when passed back.
- `bc::Union{Symbol,Tuple}=:poly` (`:smooth` on uniform grids only): the ghost
  rule at the ends of the grid, `:poly` (the kernel's full-degree extrapolation,
  as in `:exact`), `:quadratic` or `:linear`, as a Symbol for every end, a
  `(left, right)` pair for every axis, or one pair per axis, as in
  `convolution_interpolation`. A lower degree amplifies the noise less at an
  end but biases the fit where the signal is steep there; the right choice
  depends on the data, so `:poly` is the default and a fit that is noisy at a
  flat end is worth repeating with `:linear` there. Interpolate the fitted
  grid with the same `bc`. On nonuniform grids the ghosts are the basis's own.
- `solver::Symbol=:auto` (`:exact` only): how the exact fit is solved. `:auto`
  uses `:cholesky` in 1D and 2D and `:dual` from 3D, where `:dual` applies.
  Before it uses `:dual` it checks that the dense system of that solver fits
  in the machine's memory, and raises an error if it does not. A solver given
  explicitly is used as given.
  - `:cholesky` factors the Jacobi-equilibrated SPD normal system in the grid
    unknowns with CHOLMOD. With the narrow kernels its error is set by the
    fit, not by roundoff. It is the cheapest choice in 1D and 2D; from 3D on
    the memory and time of the factorization grow steeply with the grid. Wide
    kernels and very fine grids make the system ill-conditioned: the fit still
    reproduces the data, but roundoff lowers its accuracy between the points.
    The solver estimates this and uses `:qr` instead while that is affordable.
    Where it is not, it warns if the loss can be large, and raises an error if
    the system cannot be factorized at all.
  - `:qr` solves each multiplier iteration as a sparse least-squares problem
    via SPQR without forming normal equations; it is several times slower but
    lowers the roundoff floor of the wide kernels, which rises with the
    kernel's width. Its memory grows as the rows times the unknowns of the
    least-squares system, which limits it to small grids from 3D up.
  - `:dual` finds the grid of `:cholesky` without factorizing in the grid
    unknowns: it solves a dense system with one unknown per data point and
    then refines the result by a short iteration on the roughness measure.
    Its cost follows the point count and not the grid (memory: 8 bytes times
    the square of the point count), which makes it the faster and lighter
    choice from 3D and makes exact fits practical in 4D and above. It
    reproduces the data to rounding. It can be chosen in any dimension, and
    needs a uniform grid, `Float64` data, and more data points than there are
    polynomials of total degree below `q` in `D` variables (with `q = 5`: 35
    in 3D, 70 in 4D, 126 in 5D). It runs on the available threads.
- `support::Symbol=:box` (`:exact` on a uniform grid, from 2D): which knots of
  the grid the fit solves for. `:box` solves for every knot over the bounding
  box of the data. `:data` solves only for the knots near the data and returns
  `NaN` at the others. It is meant for data that leave part of their bounding
  box empty: an L-shaped or ring-shaped region, a domain with a hole. There
  the knots far from every data point are held by the roughness measure alone,
  which makes the `:cholesky` system lose positive definiteness on fine grids
  and lowers the accuracy near the data when it does not. With `:data` those
  knots are left out, and the completion is free at the edge of the kept
  knots. The interpolant of the fitted grid is then `NaN` away from the data
  and finite at and around every data point, derivatives included;
  antiderivatives (`derivative < 0`) are not available. A gap inside the data
  that is wider than the margin is left out as well. Data in separate regions
  are fitted region by region, each from its own points, so every region must
  determine its own fit: it needs at least as many points as there are
  polynomials of total degree below `q` (with `q = 5`: 15 in 2D, 35 in 3D),
  and they must not all lie on a line or a plane. A region that does not is
  an `ArgumentError` that says where it is; a larger `margin` joins it to its
  neighbours. `:data` is solved by `:cholesky` in every dimension, so with
  `solver = :auto` it takes the place of `:dual` from 3D. If the kept knots
  are the whole grid, the fit is that of `:box`.
- `margin::Real=1.5` (`support = :data` only): how far from a data point a knot
  is still kept, in local spacings of the data: the spacing of a uniform set
  of points with the density found around the point. A kernel that reaches
  further than `:a4` adds its extra reach, and the margin is never smaller
  than the kernel's reach. Raise it if the interpolant returns `NaN` between
  data points, which can happen where the density of the data changes
  abruptly; a wide margin brings back unknowns that no data hold, and with
  them the loss of accuracy.
- `weight::Real=1e6` (`:exact` with `:cholesky` or `:qr`): the weight of the data
  against the roughness in each iteration of the solver (the penalty parameter of
  an augmented Lagrangian). It sets how fast the iteration reaches the data, not how
  closely the fit follows them: a larger weight needs fewer iterations, but makes
  the system of `:cholesky` more ill-conditioned. It rarely needs changing.
- `iters::Int=20`, `tol::Real=1e-11` (`:exact` with `:cholesky` or `:qr`):
  multiplier iteration controls; convergence typically takes 1-2 iterations.
  `:dual` solves directly and does not iterate.
- `verbose::Bool=false`: `:exact` prints the constraint violation per
  iteration, or per solve with `:dual`; `:smooth` prints the grid, `lambda`,
  cutoff, effective degrees of freedom and estimated noise of the fit.

# Returns
A named tuple `(; knots, values, info, kernel, bc)`:
- `knots`: the tuple of interior knot axes, ranges for a uniform grid and vectors
  otherwise.
- `values`: the array of fitted interior grid values, in the element type of the
  data (static vectors or matrices for such values).
- `info`: for `:exact` the largest misfit at a data point, for values with
  components the largest over the components. For `:smooth` the named tuple
  `(lambda, noise)`: the smoothing parameter used and the estimated standard
  deviation of the data about the fit, `√(‖A c − f‖² / (n − edf))` with `edf` the
  fit's effective degrees of freedom.
- `kernel`: the kernel of the fit, as given or as chosen by `:auto`.
- `bc`: the boundary condition of the fit, `:kernel` on a nonuniform grid.

Interpolate the grid with
`convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc)`, where
`derivative` and `extrap` can be added. With another kernel or boundary condition
the interpolant does not reproduce the fit exactly.

Notes: by default `:exact` solves a sparse SPD system in 1D and 2D (CHOLMOD for
`Float64`, dense Cholesky otherwise) and a dense system in the data points
from 3D; see `solver`. Exact interpolation requires distinct data points with
consistent values. With `:cholesky` and `:qr`, duplicated points with
conflicting values are resolved in the least-squares sense and reported
through `info`. `:dual` cannot solve data with duplicated points: it warns,
and `info` shows that the data were not reproduced. `:smooth` always solves in
`Float64` (its accuracy is limited by the noise) and casts the fitted grid back
to the element type of the data. On nonuniform grids the kernel weights are
Float64, as in the nonuniform interpolant itself.
"""
function fit_scattered(points::AbstractMatrix, values::AbstractVector;
                       kernel::Union{Symbol,Tuple{Vararg{Symbol}}}=:auto,
                       mode::Symbol=:exact,
                       grid::Union{Symbol,Tuple}=:uniform,
                       alpha::Real=1.0, ratio::Real=2.0,
                       gridsize::Union{Symbol,Int,Tuple{Vararg{Int}}}=:auto,
                       oversample::Real=0.0,
                       q::Union{Int,Symbol}=:auto,
                       lambda::Union{Symbol,Real}=:gcv,
                       bc::Union{Symbol,Tuple}=:poly,
                       solver::Symbol=:auto,
                       support::Symbol=:box, margin::Real=1.5,
                       weight::Real=1e6, iters::Int=20, tol::Real=1e-11,
                       verbose::Bool=false)

    solver in (:auto, :cholesky, :qr, :dual) ||
        throw(ArgumentError("solver must be :auto, :cholesky, :qr or :dual, got $solver."))
    support in (:box, :data) ||
        throw(ArgumentError("support must be :box or :data, got $support."))
    margin > 0 || throw(ArgumentError("margin must be positive, got $margin."))
    weight > 0 || throw(ArgumentError("weight must be positive, got $weight."))
    if support === :data
        # the support is a fit on a subset of the knots of a uniform grid, which only the
        # sparse :cholesky solver can leave out
        mode === :exact ||
            throw(ArgumentError("support = :data is supported with mode = :exact only."))
        grid === :uniform ||
            throw(ArgumentError("support = :data needs the uniform grid " *
                                "(grid = :uniform)."))
        size(points, 1) >= 2 ||
            throw(ArgumentError("support = :data needs data in two or more dimensions; " *
                                "in 1D the data fill their interval."))
        solver in (:auto, :cholesky) ||
            throw(ArgumentError("support = :data is solved by solver = :cholesky, got " *
                                "solver = :$solver."))
    end
    # the ghost rule per axis and end, normalised to ((left, right), …): a Symbol applies
    # everywhere, a pair of Symbols to both ends of every axis, a tuple of pairs per axis
    D_bc = size(points, 1)
    bcs = bc isa Symbol ? ntuple(_ -> (bc, bc), D_bc) :
          bc isa Tuple{Symbol,Symbol} ? ntuple(_ -> bc, D_bc) :
          length(bc) == D_bc && all(b -> b isa Tuple{Symbol,Symbol}, bc) ?
              NTuple{D_bc,Tuple{Symbol,Symbol}}(bc) :
          throw(ArgumentError("bc must be a Symbol, a (left, right) pair of Symbols, or " *
                              "one pair per axis; got $bc."))
    for (l, r) in bcs, b in (l, r)
        b in (:poly, :quadratic, :linear) ||
            throw(ArgumentError("bc must be :poly, :quadratic or :linear, got :$b."))
    end
    D  = size(points, 1)
    Np = size(points, 2)
    Np == length(values) ||
        throw(ArgumentError("points has $Np columns but values has $(length(values)) " *
                            "entries."))
    Np >= 2 || throw(ArgumentError("need at least 2 data points."))
    mode === :lsq &&
        throw(ArgumentError("mode = :lsq has been replaced by mode = :smooth, which fits " *
                            "noisy data with a smoothing parameter chosen automatically."))
    mode in (:exact, :smooth) ||
        throw(ArgumentError("mode must be :exact or :smooth, got $mode."))
    (grid === :uniform || grid === :adaptive || grid isa Tuple) ||
        throw(ArgumentError("grid must be :uniform, :adaptive or a tuple of knot " *
                            "vectors, got $grid."))
    (grid isa Tuple && gridsize !== :auto) &&
        throw(ArgumentError("gridsize cannot be combined with user-supplied grid axes; " *
                            "the knot counts are those of the axes."))
    (lambda === :gcv || (lambda isa Real && lambda > 0)) ||
        throw(ArgumentError("lambda must be :gcv or a positive number, got $lambda."))
    if mode === :exact && (lambda !== :gcv || bc !== :poly)
        throw(ArgumentError("lambda and bc are options of the smoothing fit; pass " *
                            "mode = :smooth with them. An exact fit smooths nothing and " *
                            "always uses bc = :poly."))
    end
    Np >= D ||
        throw(ArgumentError("points is $(D)x$(Np): fewer points than dimensions. " *
            "Points are COLUMNS (D x Np); for 1D scattered data use " *
            "reshape(x, 1, :). For gridded/nonuniform data at known knots, " *
            "pass knots as a Vector, not a Matrix."))

    # ---- :smooth on an adaptive grid: the knots follow the signal ---------------
    # The uniform fit first (coarsened by the package to the grid its smoothing needs);
    # its curvature places the knots, and the fit is repeated on them. The uniform pass
    # uses the uniform default kernel; the adaptive passes use `kernel` (default :b5).
    if mode === :smooth && grid === :adaptive
        fit = fit_scattered(points, values; mode = :smooth, grid = :uniform,
                            gridsize, oversample, q, lambda, bc, verbose)
        # the adaptive knot count per axis: a fraction of the uniform fit's, but at least
        # the 1D floor where the uniform fit has that many, and never more than the uniform
        # fit
        g  = gridsize isa Int ? ntuple(_ -> gridsize, D) :
             gridsize isa Tuple ? NTuple{D,Int}(gridsize) :
             ntuple(d -> max(min(_SMOOTH_MIN_KNOTS, length(fit.knots[d])),
                             round(Int, _SIGNAL_BUDGET * length(fit.knots[d]))), D)
        lo = ntuple(d -> minimum(view(points, d, :)), D)
        hi = ntuple(d -> maximum(view(points, d, :)), D)
        for pass in 1:_SIGNAL_PASSES
            # the knots follow the curvature of the previous fit
            s = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc)
            axes = _signal_axes(s, g, lo, hi; alpha, ratio)
            fit = fit_scattered(points, values; kernel, mode = :smooth, grid = axes,
                                q, lambda, bc, verbose)
        end
        return fit
    end

    # the scalar type of the values: their own for numbers, that of the components for
    # static arrays; every other element type is refused here
    E = eltype(values)
    F = float(promote_type(eltype(points), _component_type(E)))
    if mode === :smooth && !(E <: Number)
        throw(ArgumentError("values with components (static vectors or matrices) are " *
                            "fitted with mode = :exact only, where the components share " *
                            "one factorization; got mode = :smooth, whose smoothing is " *
                            "chosen for one data vector. Pass mode = :exact, or fit " *
                            "each component on its own."))
    end
    # Solve eltype: Float16/Float32 are promoted to Float64 internally: the
    # weighted system spans about `weight` in scale, which single precision cannot
    # factor reliably (and the result's accuracy is data-limited anyway).
    # The fitted grid is cast back to F. BigFloat and friends solve natively
    # via the dense generic path (:exact; :smooth always solves in Float64).
    Fs = F <: Union{Float16,Float32} ? Float64 : F
    pts = Fs.(points)
    # decided as the interpolant of the fitted grid decides it: user axes that are all
    # uniform are a uniform grid. The knots are returned in F, so F sets the tolerance
    nonuniform = _is_nonuniform_fit(grid, F)
    # one data vector per component of the values (fit_components.jl); the smoothing fit
    # has a single one
    fs = _scattered_data_vectors(Fs, values)
    f  = fs[1]

    # ---- kernels, ghost stencils, roughness orders ----------------------------
    kern = kernel === :auto ? _default_scattered_kernel(D, mode, nonuniform) : kernel
    kernels = kern isa Symbol ? ntuple(_ -> kern, D) :
              length(kern) == D ? NTuple{D,Symbol}(kern) :
              throw(ArgumentError("kernel must be a Symbol or an NTuple{$D,Symbol}."))
    # the grid picks the form of the kernel, as it does for an interpolant
    kernels = _kernels_for_grid(kernels, nonuniform)
    if nonuniform
        for k in kernels
            k === :n3 || k in TABLE_KERNELS ||
                throw(ArgumentError("nonuniform grids (grid = :adaptive or user axes) " *
                                    "require :a3 (:n3), :a4 (:n4), a :b kernel " *
                                    "(:b5 … :b13) or a :c kernel (:c7, :c9, :c13) on " *
                                    "every axis; :$k is not supported."))
        end
        # ghost extrapolation degree
        pdeg = ntuple(d -> kernels[d] === :n3 ? 2 : nonuniform_b_params(kernels[d])[2], D)
        ns   = ntuple(d -> pdeg[d] + 1, D)                           # knots per ghost
        qv   = ntuple(d -> q !== :auto ? q::Int :                    # roughness orders
                          _default_roughness_order(mode, kernels[d], ns[d], true, D), D)
    else
        for k in kernels
            if k === :a1
                # no ghost points: the fit has nothing to hold the ends of a smoothed grid
                mode === :exact ||
                    throw(ArgumentError("kernel = :a1 is supported with mode = :exact " *
                                        "only."))
            elseif !haskey(POLYNOMIAL_GHOST_COEFFS, k) || k === :n3
                throw(ArgumentError("fit_scattered requires :a1 or a kernel with a " *
                                    "polynomial boundary-condition table; :$k is not " *
                                    "supported."))
            end
        end
        G  = ntuple(d -> _scattered_ghost_rule(:poly, kernels[d]), D)
        # BC stencil width (:poly is the widest rule); zero for a kernel without ghosts
        width = ntuple(d -> size(G[d], 2), D)
        qv = ntuple(d -> q !== :auto ? q::Int :                      # roughness orders
                        _default_roughness_order(mode, kernels[d], width[d], false, D), D)
        # fewest knots per axis: the stencil of the ghost rule, or without ghosts the
        # knots that one roughness difference spans
        ns = ntuple(D) do d
            if width[d] == 0
                return qv[d] + 1
            end
            return width[d]
        end
    end

    # ---- bounding box ---------------------------------------------------------
    lo = ntuple(d -> minimum(view(pts, d, :)), D)
    hi = ntuple(d -> maximum(view(pts, d, :)), D)
    for d in 1:D
        hi[d] > lo[d] ||
            throw(ArgumentError("data has zero extent in dimension $d."))
    end

    # ---- a given grid (both modes), validated against the stencil width ------
    n_given = gridsize isa Int ? ntuple(_ -> gridsize, D) :
              gridsize isa Tuple ? (length(gridsize) == D ? NTuple{D,Int}(gridsize) :
                  throw(ArgumentError("gridsize must have $D entries."))) :
              grid isa Tuple ? (length(grid) == D ? ntuple(d -> length(grid[d]), D) :
                  throw(ArgumentError("grid must have $D knot vectors, got " *
                                      "$(length(grid))."))) :
              nothing
    if n_given !== nothing
        for d in 1:D
            n_given[d] >= ns[d] ||
                throw(ArgumentError("gridsize[$d] = $(n_given[d]) is below the " *
                                    "$(ns[d]) knots that :$(kernels[d]) needs on an " *
                                    "axis: the stencil of its boundary condition, or " *
                                    "q + 1 knots for a kernel without ghost points."))
        end
    end

    # ---- :smooth: penalised fit with GCV-chosen smoothing (fit_smooth.jl) ----
    if mode === :smooth
        n_null = prod(qv)                             # polynomials the penalty does not see
        Np > n_null ||
            throw(ArgumentError("mode = :smooth needs more than $n_null data points in " *
                                "$(D)D with q = $(join(unique(qv), "/")) (the penalty's " *
                                "null space); got $Np. Use mode = :exact, or a lower q."))
        os    = oversample > 0 ? Float64(oversample) : 0.8
        # largest :auto grid
        g_cap = ntuple(d -> max(ns[d], ceil(Int, os * Np^(1 / D)) + 1), D)
        pts64 = Float64.(pts)
        lo64  = ntuple(d -> Float64(lo[d]), D)
        hi64  = ntuple(d -> Float64(hi[d]), D)
        make_axes = n_int -> _fit_axes(pts64, n_int, lo64, hi64, grid;
                                       alpha, ratio, nonuniform)
        axes, c_int, info = _fit_smooth(pts64, Float64.(f), kernels, qv, make_axes,
                                        n_given, g_cap, lambda, verbose; bc = bcs)
        n_int = ntuple(d -> length(axes[d]), D)
        # on the package's own uniform grid the ends are the data's bounds, exactly
        knots = grid === :uniform ?
                ntuple(d -> range(lo[d], hi[d], length = n_int[d]), D) :
                ntuple(d -> F.(axes[d]), D)
        return (; knots, values = F.(reshape(c_int, n_int)), info, kernel = kern,
                bc = nonuniform ? :kernel : bc)
    end

    # ---- :exact: grid ---------------------------------------------------------
    # default knot density per data spacing: 1.6 in 1D, where quantile-like spacing already
    # separates the points; higher in 2D and 3D, where random points share a cell often
    # enough at 1.6 that the fit goes least-squares; moderated in 3D and above, where the
    # unknowns grow as os^D and large uniform systems with few data rows lose positive
    # definiteness numerically
    os = oversample > 0 ? Fs(oversample) : Fs(D == 1 ? 1.6 : D == 2 ? 2.5 : 2.0)
    n_int = n_given !== nothing ? n_given :
            ntuple(d -> max(ns[d], ceil(Int, os * Np^(1 / D)) + 1), D)
    axes = _fit_axes(pts, n_int, lo, hi, grid; alpha, ratio, nonuniform)
    if grid === :adaptive && !_is_nonuniform_fit(axes, F)
        # evenly spaced points, or alpha = 0: the adaptive knots came out uniform, and the
        # fit is the one on that uniform grid
        return fit_scattered(points, values; kernel, mode, grid = axes, q, solver, weight,
                             iters, tol, verbose)
    end

    # ---- solver ---------------------------------------------------------------
    q_iso = _isotropic_order(qv)
    if support === :data
        # the fit on the knots near the data exists for the sparse solver only
        solver_used = :cholesky
    elseif solver === :auto
        solver_used = _default_scattered_solver(D, nonuniform, Fs, Np, q_iso)
        if solver_used === :dual
            # the default must not exhaust the machine's memory: the dense system of :dual
            # holds 8 bytes times the square of the point count; a solver chosen explicitly
            # is honoured without this check
            dual_bytes = 8.0 * Np^2
            dual_bytes <= Sys.total_memory() ||
                error("fit_scattered (:exact): the dense system of solver = :dual for " *
                      "$Np data points needs about " *
                      "$(round(dual_bytes / 2^30; digits = 1)) GB, more than the " *
                      "$(round(Sys.total_memory() / 2^30; digits = 1)) GB of this " *
                      "machine. Fit fewer points; solver = :dual forces the fit.")
        end
    else
        solver_used = solver
    end

    # the solvers take every data vector at once and share their factorization between
    # them
    if solver_used === :dual
        # dense system in the data points (fit_dual.jl): the grid of the sparse solvers,
        # found by an iteration whose cost follows the point count and not the grid
        nonuniform &&
            throw(ArgumentError("solver = :dual needs a uniform grid; use :cholesky or " *
                                ":qr with grid = :adaptive or nonuniform user axes."))
        Fs === Float64 ||
            throw(ArgumentError("solver = :dual solves in Float64; use :cholesky for $Fs " *
                                "data."))
        cs, viols = _scattered_dual(pts, fs, kernels, axes, q_iso, verbose)
    elseif solver_used === :cholesky
        # sparse normal equations on the interior unknowns (fit_exact.jl), with
        # the isotropic H^q seminorm: in 1D the axis-wise differences, from 2D up every
        # mixed difference of total order q as well, which the scattered data alone pin too
        # loosely
        if support === :data
            # the knots near the data as the only unknowns (fit_support.jl)
            cs, viols = _scattered_exact_support(pts, fs, kernels, axes, qv, margin,
                                                 Fs(weight), iters, Fs(tol), verbose)
        else
            cs, viols = _scattered_exact_cholesky(pts, fs, kernels, axes, qv, Fs(weight),
                                                  iters, Fs(tol), verbose)
        end
    else
        # solver = :qr: the stacked least-squares system on the interior unknowns, with
        # the same seminorm
        A_eff, R_eff = _scattered_operators(pts, kernels, axes, qv; isotropic = true)
        cs, viols = _scattered_auglag(A_eff, fs, R_eff, Fs(weight), iters, Fs(tol),
                                      verbose, Val(:qr))
    end

    # every data vector is held to its own magnitude
    for m in eachindex(fs)
        viol_m = viols[m]
        if viol_m > max(Fs(tol), sqrt(eps(Fs))) * max(one(Fs), maximum(abs, fs[m]))
            which = ""
            if length(fs) > 1
                which = " of component $m"
            end
            if solver_used === :dual
                @warn "fit_scattered (:exact, solver = :dual): constraint violation " *
                      "$viol_m$which did not reach machine precision, so the result " *
                      "does not reproduce the data. The dense system in the data points " *
                      "is singular or ill-conditioned: the data may contain duplicated " *
                      "or nearly coincident points, or the grid may be too fine for " *
                      "this solver (try a smaller gridsize/oversample, or " *
                      "solver = :cholesky)."
            else
                hint = ""
                if !nonuniform
                    hint = " If the points are clustered, `grid = :adaptive` places " *
                           "the knots where the points are, so that each point gets " *
                           "its own knot spacing."
                end
                @warn "fit_scattered (:exact): constraint violation $viol_m$which did " *
                      "not reach machine precision. The system may be overdetermined " *
                      "for this grid (try a larger gridsize/oversample) or the data " *
                      "may contain duplicated points with conflicting values. Result " *
                      "is the least-squares fit." * hint
            end
        end
    end

    # the grid in the element type of the data, its components joined (fit_components.jl)
    vals_grid = _scattered_grid_values(E, F, cs, n_int)
    knots = F === Fs ? axes : ntuple(d -> F.(axes[d]), D)
    # the misfit is the largest over the data vectors
    return (; knots, values = vals_grid, info = F(maximum(viols)), kernel = kern,
            bc = nonuniform ? :kernel : :poly)
end

# =============================================================================
# internals
# =============================================================================

"""Default roughness order of the fit on one axis. `:smooth` uses 5 for every kernel:
higher orders make the smoothing system ill-conditioned, lower orders are less accurate.
`:exact` fills the gaps between the data points with the minimum-roughness completion. In
1D the order is the ghost extrapolation's stencil width minus one (5 for `:b5`, 7 for the
`:b7`-class tables), at least 5 on uniform grids and at most 7 on nonuniform ones. From 2D
up the penalty is the isotropic `H^q` seminorm, whose order is one for all axes and does
not depend on the kernel: 5, the order that completed the gaps best over a range of test
functions in two to four dimensions; `:n3` on nonuniform grids keeps 4, the highest order
whose completion stays bounded where the data thin out towards the bounds."""
function _default_roughness_order(mode::Symbol, kernel::Symbol, ns::Int, nonuniform::Bool,
                                  D::Int)
    mode === :smooth && return 5
    if D == 1
        if nonuniform
            return min(ns - 1, 7)
        end
        return max(ns - 1, 5)
    end
    if nonuniform && kernel === :n3
        return 4
    end
    return 5
end

"""Default kernel of a scattered fit in `D` dimensions. `:smooth` coarsens to the grid its
smoothing needs, so the wide `:b5` stays cheap in 1-3D; above that `:a4` in 4-5D on uniform
grids, and `:a3` otherwise. `:exact` uses `:b5` in 1D, where it is the fastest and most
accurate choice. From 2D up its grid is mostly gaps between the data points, where the
roughness order rather than the kernel order sets the accuracy, and the narrow kernels
match the `:b` kernels at a fraction of the cost: `:a4` in 2-3D on uniform grids and in 2D
on nonuniform ones, and `:a3` otherwise. On nonuniform grids `:a4` is more accurate than
`:a3` in 2D; from 3D it gains nothing and makes the system ill-conditioned."""
function _default_scattered_kernel(D::Int, mode::Symbol, nonuniform::Bool)
    if mode === :smooth
        if D <= 3
            return :b5
        elseif D <= 5 && !nonuniform
            return :a4
        end
        return :a3
    end
    # :exact
    if D == 1
        return :b5
    elseif D == 2 || (D == 3 && !nonuniform)
        return :a4
    end
    return :a3
end

"""Whether `solver = :dual` can solve this fit: it needs a uniform grid, Float64, and more
data points than there are polynomials of total degree below `q` in `D` variables, which its
penalty does not see and which it determines from the data."""
function _scattered_dual_applies(D::Int, nonuniform::Bool, ::Type{F}, Np::Int,
                                 q::Int) where {F}
    return !nonuniform && F === Float64 && Np > binomial(q - 1 + D, D)
end

"""Default solver of the `:exact` fit. `:cholesky` in 1D and 2D, where the sparse
factorization is cheap. From 3D `:dual` where it applies (`_scattered_dual_applies`): it
finds the same grid, while the fill of the factorization makes `:cholesky` slow and heavy on
memory there."""
function _default_scattered_solver(D::Int, nonuniform::Bool, ::Type{F}, Np::Int,
                                   q::Int) where {F}
    if D >= 3 && _scattered_dual_applies(D, nonuniform, F, Np, q)
        return :dual
    end
    return :cholesky
end
