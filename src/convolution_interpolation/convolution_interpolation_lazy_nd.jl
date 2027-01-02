# The narrow and the wide polynomial ghost matrix of a kernel (`GHOST_WIDTHS`) as
# compile-time constants, so evaluation does no Dict lookup. Kernels without ghost points
# (:a0, :a1, eqs = 1) get the linear matrix, which is never read: their stencil never
# reaches past the domain.
@generated function _poly_ghost_matrices(::Val{kernel}) where {kernel}
    if !haskey(GHOST_WIDTHS, kernel)
        return :(($LINEAR_GHOST_MATRIX, $LINEAR_GHOST_MATRIX))
    end
    narrow = GHOST_MATRICES[GHOST_WIDTHS[kernel].narrow]
    wide = GHOST_MATRICES[GHOST_WIDTHS[kernel].wide]
    return :(($narrow, $wide))
end

# Eager's ghost rule for one side of one axis (`_candidate_rule`), always as
# (matrix, detect, reach) so that tuples of rules have one concrete type: the ghost matrix,
# with detect = true where every line still has to choose its rule; and how many interior
# values along the axis, from the boundary inward, the rule reads.
# `narrow` and `wide` are the kernel's polynomial ghost matrices (`_poly_ghost_matrices`).
function _lazy_candidate_rule(bc::Symbol, narrow::Matrix{Int}, wide::Matrix{Int},
                              n::Int, eqs::Int)
    # no ghost points on this axis: never used
    eqs == 1 && return LINEAR_GHOST_MATRIX, false, 0
    width = size(narrow, 2)
    if bc === :linear
        return LINEAR_GHOST_MATRIX, false, size(LINEAR_GHOST_MATRIX, 2)
    elseif bc === :quadratic
        return QUADRATIC_GHOST_MATRIX, false, size(QUADRATIC_GHOST_MATRIX, 2)
    # too few values for the polynomial, or for the choice of :detect
    elseif (bc === :poly && n < width) || (bc === :detect && n < MIN_DETECT_VALUES)
        return LINEAR_GHOST_MATRIX, false, size(LINEAR_GHOST_MATRIX, 2)
    elseif bc === :poly
        return narrow, false, width
    # decided per line; eager reads m values
    elseif bc === :detect
        m = min(n, max(width + 3, eqs))
        if n < width + 1
            # too few values for the difference that the polynomial rule needs
            return QUADRATIC_GHOST_MATRIX, true, m
        end
        return detect_ghost_matrix(narrow, wide, n), true, m
    else
        throw(ArgumentError("unsupported boundary condition: $bc"))
    end
end

# The constants of the `:detect` choice as compile-time constants, so evaluation does no
# Dict lookup. A kernel without ghost points has none, and gets those of `:a3`, which are
# never used.
@generated function _lazy_detect_test(::Val{kernel}, ::Type{T}) where {kernel,T}
    known = haskey(GHOST_WIDTHS, kernel) ? kernel : :a3
    weights = DETECT_WEIGHTS[known]
    growth = 1 << min(length(weights) - 1, 30)
    A = promote_type(T, Float64)
    return :(DetectTest{$A}($weights, $A($(DETECT_NOISE_FACTORS[known])),
                            $A(eps(T)) * $A($growth)))
end

# How much the polynomial ghost rule of a kernel can amplify noise, as a compile-time
# constant
@generated function _lazy_amplification(::Val{kernel}) where {kernel}
    return Float32(get(GHOST_AMPLIFICATION, kernel, 1.0))
end

# The ratios that decide the ghost rule of one line, from the m values nearest the boundary,
# read in increasing index order as eager stores its slice and mean-centered exactly as
# eager centers them. `inward(p)` is the value p steps from the boundary (p = 1 at the
# boundary itself).
@inline function _lazy_judge(slice::Vector{T}, inward::F, m::Int, left::Bool,
                             test) where {T,F}
    length(slice) < m && resize!(slice, m)                # grown on first use only
    # eager's mean: sequential sum, then divide
    y_mean = zero(T)
    for j in 1:m
        # left: j steps inward; right: the last m values, entry j lies m - j + 1 steps from
        # the boundary
        p = left ? j : m - j + 1
        value = inward(p)
        @inbounds slice[p] = value
        y_mean += value
    end
    y_mean /= m
    for j in 1:m
        @inbounds slice[j] -= y_mean
    end
    return _line_ratios(test, j -> @inbounds(slice[j]), m)
end

# Judge the lines of data along axis `d` that a boundary cell needs on one side, and store
# their ratios with those of the lines through ghost points, in the layout of `LineRatios`:
# along every axis, index 1 stands for the ghost points on the left, index 2 for the first
# of the `judged` lines, and the last index for the ghost points on the right. `spans` holds
# per axis how many lines the ghost points on the left and on the right are extrapolated
# from, and zero where the stencil has none.
function _lazy_judge_lines!(noise::Vector{Float32}, quadratic::Vector{Float32}, judge::F,
                            judged::NTuple{N,UnitRange{Int}},
                            spans::NTuple{N,Tuple{Int,Int}}) where {N,F}
    sizes = ntuple(e -> length(judged[e]) + 2, Val(N))
    steps = ntuple(e -> prod(k -> sizes[k], 1:e-1; init=1), Val(N))
    total = prod(sizes)
    if length(noise) < total                              # grown on first use only
        resize!(noise, total)
        resize!(quadratic, total)
    end
    for J in CartesianIndices(judged)
        position = 1 + sum(ntuple(e -> (J[e] - first(judged[e]) + 1) * steps[e], Val(N)))
        ratios = judge(J)
        @inbounds noise[position] = ratios[1]
        @inbounds quadratic[position] = ratios[2]
    end
    for e in 1:N
        left, right = spans[e]
        before = steps[e]
        for k in 1:div(total, before * sizes[e])
            offset = (k - 1) * before * sizes[e]
            if left > 0
                _largest_slice!(noise, offset, before, 1, 2:left+1)
                _largest_slice!(quadratic, offset, before, 1, 2:left+1)
            end
            if right > 0
                lines = sizes[e]-right:sizes[e]-1
                _largest_slice!(noise, offset, before, sizes[e], lines)
                _largest_slice!(quadratic, offset, before, sizes[e], lines)
            end
        end
    end
    return steps
end

"""
    _lazy_fill_patch(itp, pos)

The ghost values of a lazy interpolant around the boundary cell `pos`, exactly as eager
stores them. The data values the cell's stencil and ghost rules need are copied into a small
local patch, then the ghosts are filled axis by axis (1 to N) with `_compensated_row_dot` in
eager's term order, so each ghost is computed once, and a value outside the domain in
several axes is formed from the rounded ghosts of the lower axes, bit for bit as in
`create_convolutional_coefs`. Each line takes eager's ghost rule (`_lazy_candidate_rule`),
including the choice of :detect and the rules on short axes. A line through ghost
points is judged by the data lines it is extrapolated from, as in eager
(`_lazy_judge_lines!`).
Only the lines the stencil needs are filled: in the pass of axis d, the lower axes range
over the stencil, the higher axes over the patch inside the domain.

A periodic axis has no ghost pass. Its ghost values are copies of the data a whole number of
periods away (see `fill_ghost_points_periodic!`), so the patch takes them with the data:
along such an axis every position of the patch is read from the data, at the index
`_periodic_index` gives. The other axes then form their ghosts from these values on the
lines outside the domain too, as eager does.

Returns `(buf, lo, stride)`: the patch, stored column-major in `buf`, holds data index I at
position 1 + Σ_d (I[d] − lo[d])·stride[d]. The patch is a scratch vector in task-local
storage, one per task and element type, grown on first use: tasks never share it, so a lazy
interpolant can be evaluated from several threads at once, and each call overwrites the
task's previous patch.
"""
function _lazy_fill_patch(itp::ConvolutionInterpolation{T,N}, pos::NTuple{N,Int},
                          coefs::AbstractArray{T,N} = itp.coefs) where {T,N}
    n = itp.domain_size                                   # data points per axis
    eqs = itp.eqs                                         # stencil half-width per axis
    ksym = _kernel_sym(itp.kernel_sym)                    # kernel per axis
    s_lo = ntuple(d -> pos[d] - eqs[d] + 1, Val(N))       # first stencil index per axis
    s_hi = ntuple(d -> pos[d] + eqs[d], Val(N))           # last stencil index per axis
    # periodic axes: their ghost values are data values, read with the data below
    periodic = ntuple(d -> itp.bc[d] == (:periodic, :periodic), Val(N))
    # eager's ghost rule of both boundaries of every axis (a side the stencil doesn't reach
    # is never used, nor is the rule of a periodic axis, which reads no interior values)
    matrices = ntuple(d -> _poly_ghost_matrices(Val(ksym[d])), Val(N))   # (narrow, wide)
    rule_left  = ntuple(d -> _lazy_axis_rule(itp.bc[d][1], periodic[d], matrices[d]...,
                                             n[d], eqs[d]), Val(N))
    rule_right = ntuple(d -> _lazy_axis_rule(itp.bc[d][2], periodic[d], matrices[d]...,
                                             n[d], eqs[d]), Val(N))

    # the constants of the :detect choice for the kernel of every axis
    tests = ntuple(d -> _lazy_detect_test(Val(ksym[d]), T), Val(N))
    amplifications = ntuple(d -> _lazy_amplification(Val(ksym[d])), Val(N))

    # patch box per axis: the stencil, widened to the interior values the ghost rules read
    lo = ntuple(d -> s_hi[d] > n[d] ? min(s_lo[d], n[d] - rule_right[d][3] + 1) : s_lo[d],
                Val(N))
    hi = ntuple(d -> s_lo[d] < 1 ? max(s_hi[d], rule_left[d][3]) : s_hi[d], Val(N))
    len = ntuple(d -> hi[d] - lo[d] + 1, Val(N))          # patch length per axis
    stride = ntuple(d -> prod(e -> len[e], 1:d-1; init=1), Val(N))   # column-major strides
    # the patch, stored column-major, and the :detect slice: scratch vectors of this task,
    # found with a single lookup (never shared between tasks)
    buf, slice, noise, quadratic = get!(
        () -> (T[], T[], Float32[], Float32[]), task_local_storage(),
        (:ConvolutionInterpolations_scratch, T)
    )::Tuple{Vector{T},Vector{T},Vector{Float32},Vector{Float32}}
    length(buf) < prod(len) && resize!(buf, prod(len))    # grown on first use only
    # patch position of data index I
    lin(I) = 1 + sum(ntuple(d -> (I[d] - lo[d]) * stride[d], Val(N)))

    # data values: every position of the patch box inside the domain, and along a periodic
    # axis every position of the patch box, read one or more periods inward
    inside = ntuple(d -> _lazy_data_range(periodic[d], lo[d], hi[d], n[d]), Val(N))
    _lazy_copy_data!(buf, coefs, lo, stride, inside, n, itp.period)

    # ghosts, axis by axis as in eager: pass d fills the stencil positions outside the
    # domain along d
    for d in 1:N, side in 1:2
        periodic[d] && continue                           # no ghosts left to form on axis d
        left = side == 1                                  # left or right boundary of axis d
        # the stencil doesn't reach this side
        (left ? s_lo[d] < 1 : s_hi[d] > n[d]) || continue
        matrix, detect, reach = left ? rule_left[d] : rule_right[d]  # the side's ghost rule
        # ghost positions along d in the stencil
        ghosts = left ? (s_lo[d]:0) : ((n[d] + 1):s_hi[d])
        sd = stride[d]                                    # patch step along d
        # lines along d: lower axes over the stencil, higher axes over the patch inside the
        # domain (all of the patch along a periodic axis)
        lines = CartesianIndices(ntuple(e -> e < d ? (s_lo[e]:s_hi[e]) :
                                             e == d ? (lo[e]:lo[e]) : inside[e], Val(N)))
        if !detect
            for J in lines
                _lazy_fill_line!(buf, lin(Tuple(J)) - lo[d] * sd, sd, left, n[d], ghosts,
                                 matrix)
            end
            continue
        end

        # :detect: judge the lines of data that the stencil reads or that its ghost points
        # on the lower axes are extrapolated from
        spans = ntuple(Val(N)) do e
            if e >= d || periodic[e] || eqs[e] == 1
                (0, 0)
            else
                (s_lo[e] < 1 ? size(rule_left[e][1], 2) : 0,
                 s_hi[e] > n[e] ? size(rule_right[e][1], 2) : 0)
            end
        end
        judged = ntuple(Val(N)) do e
            if e == d
                lo[e]:lo[e]
            elseif e > d
                inside[e]
            elseif periodic[e]
                s_lo[e]:s_hi[e]
            else
                first_line = max(s_lo[e], 1)
                last_line = min(s_hi[e], n[e])
                spans[e][1] > 0 && (last_line = max(last_line, spans[e][1]))
                spans[e][2] > 0 && (first_line = min(first_line, n[e] - spans[e][2] + 1))
                first_line:last_line
            end
        end
        test = tests[d]
        function judge(J)
            base = lin(Tuple(J)) - lo[d] * sd
            inward(p) = @inbounds buf[base + (left ? p : n[d] - p + 1) * sd]
            return _lazy_judge(slice, inward, reach, left, test)
        end
        steps = _lazy_judge_lines!(noise, quadratic, judge, judged, spans)
        # the linear and quadratic rule, which read up to 3 values, hardly amplify noise
        amplification = ntuple(
            e -> map(span -> span > 3 ? amplifications[e] : 1.0f0, spans[e]), Val(N))
        for J in lines
            # the judgement of this line, and how much its noise is amplified already
            position = 1
            amplified = 1.0f0
            for e in 1:N
                if J[e] < first(judged[e])
                    amplified *= amplification[e][1]
                elseif J[e] > last(judged[e])
                    position += (length(judged[e]) + 1) * steps[e]
                    amplified *= amplification[e][2]
                else
                    position += (J[e] - first(judged[e]) + 1) * steps[e]
                end
            end
            rule = @inbounds _choose_rule(noise[position] * amplified, quadratic[position])
            _lazy_fill_line!(buf, lin(Tuple(J)) - lo[d] * sd, sd, left, n[d], ghosts,
                             _rule_matrix(rule, matrix))
        end
    end
    return buf, lo, stride
end

# Fill the ghost positions `ghosts` of one line of a patch with a ghost matrix. Data index i
# of the line lies at position `base + i * step`, on an axis of `n` data values.
@inline function _lazy_fill_line!(buf::Vector{T}, base::Int, step::Int, left::Bool, n::Int,
                                  ghosts::UnitRange{Int}, matrix::Matrix{Int}) where {T}
    # interior value p of this line (p = 1 at the boundary, increasing inward)
    inward(p) = @inbounds buf[base + (left ? p : n - p + 1) * step]
    for i in ghosts
        # ghost number: 1 next to the boundary
        row = left ? 1 - i : i - n
        value = _compensated_row_dot(matrix, row, inward, size(matrix, 2), T)
        @inbounds buf[base + i * step] = value
    end
    return nothing
end

# Eager's ghost rule for one side of one axis, as `_lazy_candidate_rule` returns it. A
# periodic axis has no rule to apply: the entry only keeps the tuple of rules concretely
# typed, and its reach of zero leaves the patch at the stencil.
function _lazy_axis_rule(bc::Symbol, periodic::Bool, narrow::Matrix{Int},
                         wide::Matrix{Int}, n::Int, eqs::Int)
    if periodic
        return LINEAR_GHOST_MATRIX, false, 0
    end
    return _lazy_candidate_rule(bc, narrow, wide, n, eqs)
end

# The positions along one axis of the patch that are read from the data: those inside the
# domain, and on a periodic axis all of them
function _lazy_data_range(periodic::Bool, lo::Int, hi::Int, n::Int)
    if periodic
        return lo:hi
    end
    return max(lo, 1):min(hi, n)
end

"""
    _periodic_index(i::Int, n::Int, period::Int)

The data index, from 1 to `n`, that holds the value of position `i` on an axis that repeats
after `period` grid spacings: `i` itself inside the data, and otherwise the nearest index a
whole number of periods inward, the same value `fill_ghost_points_periodic!` copies into
the ghost point at `i`.
"""
@inline function _periodic_index(i::Int, n::Int, period::Int)
    if i < 1
        return i + period * cld(1 - i, period)
    elseif i > n
        return i - period * cld(i - n, period)
    else
        return i
    end
end

"""
    _lazy_copy_data!(buf, coefs, lo, stride, inside, n, period)

The data values of a lazy patch, copied from `coefs` into `buf`. The patch starts at data
index `lo` and is stored column-major with the strides `stride`. `inside` holds, per axis,
the positions of the patch that are read from the data, `n` the data points per axis and
`period` the period per axis in grid spacings. A position outside the data, which occurs
only on a periodic axis, takes the value at the index `_periodic_index` gives.

The values are copied in runs along axis 1: the patch and data offsets of the higher axes
are formed once per run, and the run is then read from the data by linear index.
"""
function _lazy_copy_data!(buf::Vector{T}, coefs::AbstractArray{T,N}, lo::NTuple{N,Int},
                          stride::NTuple{N,Int}, inside::NTuple{N,UnitRange{Int}},
                          n::NTuple{N,Int}, period::NTuple{N,Int}) where {T,N}
    # column-major steps of the data array per axis
    data_stride = ntuple(d -> prod(e -> n[e], 1:d-1; init=1), Val(N))
    @inbounds for J in CartesianIndices(Base.tail(inside))
        patch_base = 0                                    # patch offset of axes 2 to N
        data_base = 0                                     # data offset of axes 2 to N
        for d in 2:N
            i = J[d-1]
            patch_base += (i - lo[d]) * stride[d]
            data_base += (_periodic_index(i, n[d], period[d]) - 1) * data_stride[d]
        end
        for i in inside[1]
            source = _periodic_index(i, n[1], period[1])
            buf[patch_base + i - lo[1] + 1] = coefs[data_base + source]
        end
    end
    return buf
end

# Σ over the stencil of the patch values times Π_d w[d][k_d], contracted one axis at a time
# as in the eager evaluators: a vectorised inner loop along axis 1 (contiguous in the
# patch), then one multiplication per partial sum on each further axis. `base` is the patch
# position of the first stencil entry, `stride` the patch strides (stride[1] = 1), `len[d]`
# the stencil length along axis d. Each axis's weights are handled at compile time, so their
# tuples may differ in length.
@generated function _patch_contract(buf::Vector{T}, w::Tuple, base::Int,
                                    stride::NTuple{N,Int},
                                    len::NTuple{N,Int}) where {T,N}
    k = [Symbol(:k, d) for d in 1:N]                     # loop index per axis
    s = [Symbol(:s, d) for d in 1:N]                     # partial sum over axes 1 … d
    # patch position before the first entry of the current axis-1 run
    offset = N == 1 ? :(base - 1) :
             :(base - 1 +
               $(Expr(:call, :+, [:(($(k[d]) - 1) * stride[$d]) for d in 2:N]...)))
    # innermost: axis 1, contiguous in the patch
    body = quote
        $(s[1]) = zero(T)
        o = $offset
        @simd for $(k[1]) in 1:len[1]
            $(s[1]) += buf[o + $(k[1])] * w[1][$(k[1])]
        end
    end
    # every further axis wraps the previous level and weights its partial sum
    for d in 2:N
        body = quote
            $(s[d]) = zero(T)
            for $(k[d]) in 1:len[$d]
                $body
                $(s[d]) += $(s[d-1]) * w[$d][$(k[d])]
            end
        end
    end
    return quote
        @inbounds begin
            $body
        end
        return $(s[N])
    end
end

"""
    _lazy_patch_sum(itp, pos, w)

Stencil sum of a lazy interpolant in a boundary cell: the sum over the stencil offsets k
(per axis 1 … 2·eqs[d], coefficient index pos[d] + k - eqs[d]) of coefficient · Π_d
w[d][k_d], where the coefficients outside the domain are eager's ghost values. The patch of
`_lazy_fill_patch`, contracted with the per-axis weights `w` by `_patch_contract`.
"""
function _lazy_patch_sum(itp::ConvolutionInterpolation{T,N}, pos::NTuple{N,Int},
                         w) where {T,N}
    buf, lo, stride = _lazy_fill_patch(itp, pos)
    eqs = itp.eqs                                         # stencil half-width per axis
    # patch position of the first stencil entry (data index pos − eqs + 1 on every axis)
    base = 1 + sum(ntuple(d -> (pos[d] - eqs[d] + 1 - lo[d]) * stride[d], Val(N)))
    len = ntuple(d -> 2eqs[d], Val(N))                    # stencil length per axis
    return _patch_contract(buf, w, base, stride, len)
end

@inline function (itp::ConvolutionInterpolation{T,N,0,TCoefs,Axs,KA,HigherDimension{N},
                    LowerOrderKernel{K},EQ,KBC,DerivativeOrder{DO},
                    Val{true},
                    Val{0}})(x::Vararg{Number,N}) where {T<:AbstractFloat,N,E,
                    TCoefs<:AbstractArray{E,N},
                    KA<:NTuple{N,Nothing},Axs<:NTuple{N,AbstractVector},K,
                    EQ<:NTuple{N,Int},KBC<:NTuple{N,Tuple{Symbol,Symbol}},
                    DO}

    x = T.(x)
    # same as eager path
    if K[1] == :a0
        return _eval_a0_nd(itp, x)
    elseif K[1] == :a1
        return _eval_a1_nd(itp, x, Val{DO}())
    end
end

@inline function (itp::ConvolutionInterpolation{T,N,0,TCoefs,Axs,KA,HigherDimension{N},
                    K,EQ,KBC,DerivativeOrder{DO},
                    Val{true},
                    Val{0}})(x::Vararg{Number,N}) where {T<:AbstractFloat,N,E,
                    TCoefs<:AbstractArray{E,N},
                    KA<:NTuple{N,Nothing},Axs<:NTuple{N,AbstractVector},K,
                    EQ<:NTuple{N,Int},
                    KBC<:NTuple{N,Tuple{Symbol,Symbol}},DO}

    # specialized dispatch for N-dimensional higher-order kernel
    x = T.(x)

    # Compute i_float once per dimension, from the first knot and the spacing as in eager
    # mode: indexing a knot range is much slower
    i_floats = ntuple(d -> (x[d] - itp.x0[d]) / itp.h[d] + one(T), N)

    # Find knot indices for each dimension
    pos_ids = ntuple(d -> clamp(floor(Int, i_floats[d]), 1, length(itp.knots[d]) - 1), N)

    is_boundary = ntuple(d -> is_boundary_stencil(pos_ids[d], size(itp.coefs, d),
                                                  itp.eqs[d]), N)

    # Normalized positions within the cell, τ = diff_right per dimension
    diff_right = ntuple(d -> one(T) - (i_floats[d] - T(pos_ids[d])), N)

    # Kernel weights per dimension, each with its own kernel and derivative order
    w = _column_weights_per_dim(Val(_kernel_sym(itp.kernel_sym)), Val(DO), diff_right)

    result = if any(is_boundary)
        # the stencil reaches past the domain: ghosts formed on a local patch, as eager
        # forms them
        _lazy_patch_sum(itp, pos_ids, w)
    else
        # the whole stencil lies inside the domain: contracted with the data one axis at a
        # time. Stencil entry k of axis d is the data value at first_index[d] + k
        first_index = ntuple(d -> pos_ids[d] - itp.eqs[d], Val(N))
        len = ntuple(d -> 2 * itp.eqs[d], Val(N))         # stencil length per axis
        _stencil_contract(itp.coefs, w, first_index, len)
    end

    return @inbounds @fastmath result * prod((-one(T)/itp.h[d])^DO[d] for d in 1:N)
end