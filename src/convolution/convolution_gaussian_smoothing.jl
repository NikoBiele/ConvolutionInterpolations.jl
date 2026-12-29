"""
    convolution_smooth(knots, values, B)

Apply separable Gaussian smoothing to `values` on the uniform grid `knots`.
Returns an array of the same size as `values` with noise reduced.

# Arguments
- `knots`: grid — an `AbstractVector` (1D) or `NTuple{N,AbstractVector}` (ND). Every axis
  must be increasing and uniformly spaced.
- `values`: array of values to smooth, must have `size(values, d) == length(knots[d])`. The
  elements may be static vectors or matrices, each component treated as its own scalar
  array (see `convolution_interpolation`).
- `B`: Gaussian width parameter. Larger `B` means a narrower kernel (less smoothing),
  smaller `B` means a wider kernel (more smoothing). **B ≤ 0.1 recommended** for
  effective noise reduction.

An `ArgumentError` is thrown when the knots do not match the data or are not uniform. For
noisy data that are scattered or on a nonuniform grid, use
`fit_scattered(points, values; mode = :smooth)` instead.

# Returns
Array of smoothed values, same size and element type as `values`.

# Performance
Smoothing is separable and allocation-free in the inner loop. The Gaussian kernel
weights are precomputed once per call — `exp` is evaluated only `2*eqs+1` times
regardless of grid size or dimension. The benchmark pages on convinterp.org give timings.

# Examples
```julia
# 1D smoothing
x = range(0.0, 2π, length=500)
y_noisy = sin.(x) .+ 0.1.*randn(500)
y_smooth = convolution_smooth(x, y_noisy, 0.05)

# 2D smoothing
x = range(0.0, 2π, length=200)
y = range(0.0, 2π, length=200)
z_noisy  = [cos(xi)*sin(yi) for xi in x, yi in y] .+ 0.1.*randn(200,200)
z_smooth = convolution_smooth((x,y), z_noisy, 0.02)
```

See also: [`convolution_gaussian`](@ref), [`convolution_interpolation`](@ref)
"""
function convolution_smooth(knots::NTuple{N,AbstractVector}, values::AbstractArray{T,N},
                            B::P) where {T,N,P}
    # integer data are converted once, and the result smoothed
    if T <: Integer
        return convolution_smooth(knots, _float_data(values), B)
    end
    B = T(B)
    eqs_d = ceil(Int, sqrt(-log(T(10_000)*eps(T)/T(2)) / B))
    NT    = eqs_d

    # check the grid of every axis: it must match the data and be uniform, since the passes
    # below use one spacing per axis, and the stencil must fit within it
    for d in 1:N
        n = length(knots[d])
        if n != size(values, d)
            throw(ArgumentError("convolution_smooth: knots has $n knots along dimension " *
                                "$d, but values has $(size(values, d)) entries there."))
        end
        if n < 2 || !(last(knots[d]) > first(knots[d])) || !is_uniform_grid(knots[d])
            throw(ArgumentError("convolution_smooth: knots must be increasing and " *
                                "uniformly spaced along dimension $d. For noisy data " *
                                "that are scattered or on a nonuniform grid, use " *
                                "fit_scattered(points, values; mode = :smooth)."))
        end
        if eqs_d >= n
            throw(ArgumentError("Gaussian stencil half-width ($eqs_d points) exceeds " *
                                "grid size (n=$n) in dimension $d. Use a larger B " *
                                "(currently B=$B) or more grid points (need n > $eqs_d)."))
        end
    end

    # precompute normalized kernel weights once — reused for all dims, all slices, all
    # points
    norm  = θ(NT, B)
    kw    = zeros(T, 2*eqs_d+1)
    for l in -eqs_d:eqs_d
        kw[l + eqs_d + 1] = exp(-B * T(l)^2) * norm
    end
    l_range = -eqs_d:eqs_d

    buf_in  = Array{T,N}(undef, size(values))
    copyto!(buf_in, values)
    current_ref = Ref{Array{T,N}}(buf_in)

    for d in 1:N
        current = current_ref[]
        n       = size(current, d)
        h_d     = T(knots[d][2] - knots[d][1])
        n_coef  = n + 2*eqs_d

        coef_buf  = zeros(T, n_coef)
        out_buf   = zeros(T, n)
        workspace = BoundaryWorkspace(T, Val(1), eqs_d + 1, n)
        vs_1d     = view(coef_buf, (eqs_d+1):(eqs_d + n))

        next         = zeros(T, size(current))
        strides_in   = strides(current)
        strides_out  = strides(next)
        other_dims   = ntuple(i -> i < d ? i : i + 1, Val(N-1))
        other_ranges = ntuple(i -> 1:size(current, other_dims[i]), Val(N-1))

        for outer_idx in CartesianIndices(other_ranges)
            offset_in  = 0
            offset_out = 0
            for j in 1:N-1
                dim_j       = other_dims[j]
                offset_in  += (outer_idx[j] - 1) * strides_in[dim_j]
                offset_out += (outer_idx[j] - 1) * strides_out[dim_j]
            end

            # extract slice
            fill!(coef_buf, zero(T))
            for k in 1:n
                coef_buf[k + eqs_d] = current[offset_in + (k-1)*strides_in[d] + 1]
            end

            # apply BCs in-place (the period, n - 1, is not read: the rule is not periodic)
            apply_boundary_conditions_for_dim!(coef_buf, vs_1d, 1, (h_d,), eqs_d + 1,
                                               ((:detect,:detect),), :gauss,
                                               workspace, (n,), n - 1, Val(true))
                                               
            # evaluate — kernel weights precomputed, just multiply-accumulate
            @inbounds for k in 1:n
                result = zero(T)
                i_base = k + eqs_d
                for l in l_range
                    result += coef_buf[i_base + l] * kw[l + eqs_d + 1]
                end
                out_buf[k] = result
            end

            # write back
            for k in 1:n
                next[offset_out + (k-1)*strides_out[d] + 1] = out_buf[k]
            end
        end

        current_ref[] = next
    end
    return current_ref[]
end

# 1D convenience wrapper
function convolution_smooth(knots::AbstractVector, values::AbstractArray{T,1},
                            B::P) where {T,P}
    return convolution_smooth((knots,), values, B)
end

"""
    convolution_gaussian(knots, values, B)
    convolution_gaussian(knots, values, B; extrap)

Construct a Gaussian smoothing interpolant from `values` on the uniform grid `knots`.
Unlike `convolution_smooth` which returns an array, this returns an interpolant that
can be evaluated at arbitrary locations.

Unlike polynomial convolution kernels which interpolate exactly through data points,
the Gaussian kernel smooths: it produces a weighted average of nearby values controlled
by `B`. Useful for noisy data where exact interpolation is undesirable.

# Arguments
- `knots`: grid — an `AbstractVector` (1D) or `NTuple{N,AbstractVector}` (ND)
- `values`: array of values, must have `size(values, d) == length(knots[d])`. The elements
  may be static vectors or matrices, each component treated as its own scalar array (see
  `convolution_interpolation`).
- `B`: Gaussian width parameter. Larger `B` means narrower kernel (less smoothing),
  smaller `B` means wider kernel (more smoothing): the standard deviation is `1/sqrt(2B)`
  grid spacings. `B` up to 0.5 is accepted, where it is one grid spacing; a narrower
  kernel is not accurate between the knots. `B ≈ 0.1` is the usual choice.
  `convolution_smooth`, which evaluates on the knots only, takes any `B`.

# Keyword Arguments
- `extrap`: extrapolation behavior, default `Throw()`; `:line`, `:flat` and `:periodic`
  work as in [`convolution_interpolation`](@ref). `:natural` is not available here.

# Returns
A `ConvolutionExtrapolation` interpolant supporting evaluation at arbitrary locations.

# Examples
```julia
x = range(0.0, 2π, length=100)
y_noisy = sin.(x) .+ 0.1.*randn(100)

itp = convolution_gaussian(x, y_noisy, 0.05)
itp(1.5)         # evaluate at arbitrary point
itp.(x)          # evaluate on original grid — smoothed values

# 2D
xs = range(0.0, 2π, length=50)
ys = range(0.0, 2π, length=50)
z_noisy = [sin(x)*cos(y) for x in xs, y in ys] .+ 0.1.*randn(50,50)
itp2 = convolution_gaussian((xs,ys), z_noisy, 0.05)
itp2(1.0, 2.0)   # evaluate at arbitrary 2D point
```

See also: [`convolution_smooth`](@ref), [`convolution_interpolation`](@ref)
"""
function convolution_gaussian(knots::AbstractVector, values::AbstractArray{T,1},
                              B::P; extrap::EXT=Throw()
                              ) where {T,P,EXT<:Union{Symbol,AbstractExtrapolation}}
    return convolution_gaussian((knots,), values, B; extrap)
end

# any number of dimensions, with the knots as a tuple
function convolution_gaussian(knots::NTuple{N,AbstractVector}, values::AbstractArray{T,N},
                              B::P; extrap::EXT=Throw()
                              ) where {T,N,P,EXT<:Union{Symbol,AbstractExtrapolation}}
    rule = _extrap_type(extrap)
    if rule isa Natural
        throw(ArgumentError("extrap = :natural continues the data with a piecewise " *
                            "polynomial kernel and is not available for " *
                            "convolution_gaussian. Use :line, :flat or :periodic."))
    end
    itp = convolution_gaussian_itp(knots, values, B)
    return ConvolutionExtrapolation(itp, rule)
end

@inline function θ(terms::Int, B::G) where G
    sum, expB = one(G), exp(-B)
    for n in 1:terms
        term = 2 * expB^(n^2)
        sum += term
    end
    return one(G) / sum
end

# internal function
function convolution_gaussian_itp(knots::NTuple{N,AbstractVector},
                                  values::AbstractArray{E,N}, B::P) where {E,N,P}
    _check_grid(knots, values)
    # integer data are converted once, and the interpolant built from the result
    if _component_type(E) <: Integer
        return convolution_gaussian_itp(knots, _float_data(values), B)
    end

    # the coordinate type: the data's element type, or the type of its components
    T = _coordinate_type(E)
    uniform_dims = ntuple(d -> is_uniform_grid(knots[d]), N)
    if !all(uniform_dims)
        throw(ArgumentError("Gaussian kernel not supported for non-uniform grids."))
    end
    B = T(B)
    # The evaluator divides the weights by their sum, so constant data are reproduced at
    # every point and for every B. Straight lines are not: between the knots the weighted
    # mean of the knot positions differs from the point itself. By Poisson summation the
    # difference, at a fraction t of a cell, is
    #     (2*pi*q/B) * sin(2*pi*t) cells, to leading order in q = exp(-pi^2/B)
    # The standard deviation of the kernel is 1/sqrt(2B) cells. The limit B = 1/2, where it
    # is one cell, keeps the difference far below the smoothing itself; above it the
    # difference grows quickly.
    if B > T(1//2)
        shift = 2 * pi * exp(-pi^2 / B) / B
        throw(ArgumentError("B = $B is too large for convolution_gaussian: the kernel is " *
                            "narrower than the grid spacing, and evaluation between the " *
                            "knots would be shifted by up to about " *
                            "$(round(shift, sigdigits=3)) grid spacings. Use B <= 0.5 " *
                            "(B ~ 0.1 is the usual choice). If you only need values ON " *
                            "the knots, convolution_smooth takes any B."))
    end
    eqs_for_gaussian = ceil(Int, sqrt(-log(T(10_000)*eps(T)/T(2)) / B))
    if eqs_for_gaussian > 50
        @warn "Gaussian kernel stencil-width with B=$B yielded $(2*eqs_for_gaussian) " *
              "points. Consider using a higher B."
    end

    # the knots in the coordinate type, and their mean spacing: the difference of two
    # neighbouring knots carries their rounding, which would add up along the axis
    knots_t = ntuple(d -> _to_eltype(E, knots[d]), N)
    h = ntuple(d -> T((last(knots_t[d]) - first(knots_t[d])) / (length(knots_t[d]) - 1)), N)
    domain_size = ntuple(d -> size(values, d), N)
    eqs = ntuple(_ -> eqs_for_gaussian + 1, N)
    bc = ntuple(_ -> (:linear, :linear), N)
    DV = ntuple(_ -> 0, N)
    KS = ntuple(_ -> :gauss, N)
    coefs, knots_new = _build_eager_coefs(knots_t, values, eqs, bc, KS, h, Val(true))
    x0 = ntuple(d -> T(first(knots_new[d])), N)
    # the Gaussian kernel of every axis; the evaluator dispatches on this field
    kernel_type = ntuple(_ -> GaussianConvolutionKernel(Val(B),
                            Val(eqs_for_gaussian), Val(θ(eqs_for_gaussian, B))), N)
    dimension = N <= 3 ? Val(N) : HigherDimension(Val(N))
    do_type = _build_do_type(Val{DV}())
    anchor = ntuple(d -> zero(T), N)
    integral_dimension = Val(0)
    integral_taylor = ntuple(_ -> Matrix{T}(undef, 0, 0), N)
    integral_entries = ntuple(_ -> Matrix{T}(undef, 0, 0), N)
    integral_tails = Vector{Array{E,N}}[]
    nonuniform = ntuple(_ -> nothing, N)
    # the period per axis in grid spacings: the Gaussian smoother is not periodic, so the
    # data width
    periods = ntuple(d -> domain_size[d] - 1, N)

    return ConvolutionInterpolation{T,N,0,typeof(coefs),typeof(knots_new),
                                    typeof(kernel_type),typeof(dimension),
                                    typeof(Val{KS}()),typeof(eqs),
                                    typeof(bc),typeof(do_type),
                                    typeof(Val{false}()),typeof(integral_dimension),
                                    typeof(domain_size),typeof(nonuniform),
                                    typeof(integral_tails)}(
        coefs, domain_size, knots_new, h, x0, kernel_type, dimension, Val{KS}(), eqs,
        bc, do_type, Val{false}(), anchor, integral_dimension,
        integral_taylor, integral_entries, integral_tails, nonuniform, periods,
    )
end