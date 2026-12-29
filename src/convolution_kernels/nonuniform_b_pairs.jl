# Weight tables of the nonuniform b kernels in pair arithmetic (see FloatPair), for Float32
# and Float64 tables. They are the tables of `precompute_nonuniform_b_interval`, which forms
# them in BigFloat, computed in a way that needs no more than pairs of Float64:
#
#   - The target weights t are nonzero only for stencil nodes at an integer distance from
#     the start of the interval, in units of its width. Such a row depends on the kernel and
#     the distance alone, so the rows are built once, exactly (`_b_table_kernel`).
#   - The projection that enforces polynomial reproduction depends on the nodes only
#     through the space of polynomials on them, not on the basis they are written in. With
#     B the Chebyshev polynomials at the nodes mapped onto [-1, 1], B = Q R with orthonormal
#     Q, and E the derivatives of the mapped Chebyshev polynomials as polynomials in s, the
#     table is t + Q (R'^-1 E - Q' t). The monomial basis of the BigFloat version has
#     condition numbers up to 10^25 on a stencil of 18 nodes; this one stays below 10^9.

# What the tables of one axis take from the kernel alone: its number of pieces `M_eqs` and
# degree `p_deg`, the derivative order, the target rows of the integer distances
# -(M_eqs - 1), ..., M_eqs (entry d + M_eqs holds distance d), and the factors
# power (power - 1) ... (power - derivative + 1) of the powers 0, ..., p_deg
struct BTableKernel
    M_eqs::Int
    p_deg::Int
    derivative::Int
    rows::Vector{Vector{FloatPair}}
    falling::Vector{Float64}
end

# The exact target row of a node at the integer distance `d`, -(M_eqs - 1) <= d <= M_eqs:
# the kernel piece that the node sees over the interval, expanded in powers of s. The
# coefficients c[k] of the derivative kernel multiply t^(k - derivative), and odd
# derivatives carry the sign of s - d.
function _b_target_row(d::Int, kernel_coefs::Dict{Int,Vector{Rational{BigInt}}},
                       p_deg::Int, derivative::Int)
    R = Rational{BigInt}
    if d >= 1
        # a node to the right: |t| = d - s lies in piece d
        offset = R(d)
        sgn = R(-1)
        piece = d
    else
        # the node at the start or to the left: |t| = s - d lies in piece 1 - d
        offset = R(-d)
        sgn = R(1)
        piece = 1 - d
    end
    row = zeros(R, p_deg + 1)
    c = kernel_coefs[piece]
    for k in derivative:(length(c)-1)
        c_k = c[k+1]
        if c_k == 0
            continue
        end
        power = k - derivative
        for m in 0:power
            row[m+1] += c_k * binomial(BigInt(power), BigInt(m)) * offset^(power - m) * sgn^m
        end
    end
    if isodd(derivative)
        row .*= sgn
    end
    return row
end

# The kernel data of the tables of b kernel `degree` at derivative order `derivative`
function _b_table_kernel(degree::Symbol, derivative::Int)
    M_eqs, p_deg = nonuniform_b_params(degree)
    kernel_coefs = _get_kernel_rational_coefs(degree, derivative)
    rows = setprecision(BigFloat, 256) do
        [[FloatPair(BigFloat(numerator(v)) / BigFloat(denominator(v)))
          for v in _b_target_row(d, kernel_coefs, p_deg, derivative)]
         for d in -(M_eqs - 1):M_eqs]
    end
    falling = [Float64(_falling_factorial(power, derivative)) for power in 0:p_deg]
    return BTableKernel(M_eqs, p_deg, derivative, rows, falling)
end

# Work arrays of one task for the table of one interval: the normalized distances of the
# stencil nodes, the target row of every node (0 for a node without one), the target t,
# the basis (the Chebyshev matrix, then Q), the coefficients in s of the mapped Chebyshev
# polynomials, the correction (E, then R'^-1 E - Q' t), and the triangular factor R
struct BTableBuffers
    distances::Vector{FloatPair}
    row_index::Vector{Int}
    target::Matrix{FloatPair}
    basis::Matrix{FloatPair}
    shifted::Matrix{FloatPair}
    correction::Matrix{FloatPair}
    triangle::Matrix{FloatPair}
end

function BTableBuffers(kernel::BTableKernel)
    n_stencil = 2 * kernel.M_eqs
    n_poly = kernel.p_deg + 1
    return BTableBuffers(zeros(FloatPair, n_stencil), zeros(Int, n_stencil),
                         zeros(FloatPair, n_stencil, n_poly),
                         zeros(FloatPair, n_stencil, n_poly),
                         zeros(FloatPair, n_poly, n_poly), zeros(FloatPair, n_poly, n_poly),
                         zeros(FloatPair, n_poly, n_poly))
end

# The difference a - b of two Float64 as a pair, without error
@inline function _pair_difference(a::Float64, b::Float64)
    s, e = _two_sum(a, -b)
    return FloatPair(s, e)
end

# Knot `idx` of an axis as an exact rational. Indices below 1 and above the length are the
# ghost knots, which continue the axis with the spacing of its end interval.
function _exact_knot(knots::AbstractVector, idx::Int)
    R = Rational{BigInt}
    n = length(knots)
    if idx < 1
        return R(knots[1]) - (1 - idx) * (R(knots[2]) - R(knots[1]))
    elseif idx > n
        return R(knots[n]) + (idx - n) * (R(knots[n]) - R(knots[n-1]))
    end
    return R(knots[idx])
end

# The target row of the stencil node at knot `idx` for interval `k`, whose normalized
# distance was computed as `d`: d + M_eqs when the distance is an integer in
# -(M_eqs - 1), ..., M_eqs, and 0 otherwise. The two knots of the interval itself are at
# distances 0 and 1 by definition. For any other node an integer distance is first read
# off the pair and then confirmed in exact arithmetic, so a node counts as integer exactly
# when it does for the BigFloat tables.
function _b_row_index(knots::AbstractVector, k::Int, idx::Int, d::FloatPair, M_eqs::Int)
    if idx == k || idx == k + 1
        return idx - k + M_eqs
    end
    nearest = round(d.hi)
    if d.hi != nearest || abs(d.lo) > 1e-25 * max(1.0, abs(d.hi))
        return 0
    end
    if nearest < -(M_eqs - 1) || nearest > M_eqs
        return 0
    end
    r = Int(nearest)
    x_k = _exact_knot(knots, k)
    if _exact_knot(knots, idx) - x_k == r * (_exact_knot(knots, k + 1) - x_k)
        return r + M_eqs
    end
    return 0
end

# Fills `buffers.distances` and `buffers.row_index` for interval `k` of the axis `knots`
# (the original knots, without ghosts): the stencil nodes are the knots k - M_eqs + 1, ...,
# k + M_eqs, and the distance of a node is its offset from knot k in units of the width of
# the interval. Knot differences are formed without error, the rest in pairs.
function _b_stencil_distances!(buffers::BTableBuffers,
                               knots::AbstractVector{<:Union{Float32,Float64}}, k::Int,
                               M_eqs::Int)
    n = length(knots)
    x_k = Float64(knots[k])
    h0 = _pair_difference(Float64(knots[k+1]), x_k)
    h_left = _pair_difference(Float64(knots[2]), Float64(knots[1]))
    h_right = _pair_difference(Float64(knots[n]), Float64(knots[n-1]))
    for j in 1:2*M_eqs
        idx = k - M_eqs + j
        if idx < 1
            offset = _pair_difference(Float64(knots[1]), x_k) - h_left * Float64(1 - idx)
        elseif idx > n
            offset = _pair_difference(Float64(knots[n]), x_k) + h_right * Float64(idx - n)
        else
            offset = _pair_difference(Float64(knots[idx]), x_k)
        end
        d = offset / h0
        buffers.distances[j] = d
        buffers.row_index[j] = _b_row_index(knots, k, idx, d, M_eqs)
    end
    return buffers
end

# The weight table of the interval whose distances and target rows are in `buffers` (see
# `_b_stencil_distances!`), written to `table`: one row per stencil node, one column per
# power of s, rounded to the element type of `table`.
function _b_pair_table!(table::AbstractMatrix, buffers::BTableBuffers, kernel::BTableKernel)
    n_stencil = 2 * kernel.M_eqs
    n_poly = kernel.p_deg + 1
    derivative = kernel.derivative
    xi = buffers.distances
    t = buffers.target
    Q = buffers.basis
    C = buffers.shifted
    Z = buffers.correction
    R = buffers.triangle
    two = FloatPair(2.0)

    # target: the kernel rows of the nodes at integer distances
    fill!(t, zero(FloatPair))
    for j in 1:n_stencil
        if buffers.row_index[j] > 0
            row = kernel.rows[buffers.row_index[j]]
            for m in 1:n_poly
                t[j, m] = row[m]
            end
        end
    end

    # the linear map eta = a xi + b that takes the stencil onto [-1, 1]
    lo = xi[1]
    hi = xi[1]
    for j in 2:n_stencil
        if isless(xi[j], lo)
            lo = xi[j]
        end
        if isless(hi, xi[j])
            hi = xi[j]
        end
    end
    a = two / (hi - lo)
    b = -((lo + hi) / (hi - lo))

    # Chebyshev polynomials at the mapped nodes, by their recurrence
    for j in 1:n_stencil
        eta = a * xi[j] + b
        Q[j, 1] = one(FloatPair)
        Q[j, 2] = eta
        for m in 3:n_poly
            Q[j, m] = two * eta * Q[j, m-1] - Q[j, m-2]
        end
    end

    # their coefficients in powers of s, one polynomial per row, by the same recurrence
    fill!(C, zero(FloatPair))
    C[1, 1] = one(FloatPair)
    C[2, 1] = b
    C[2, 2] = a
    for k in 3:n_poly
        for m in 1:n_poly
            v = two * b * C[k-1, m] - C[k-2, m]
            if m > 1
                v = v + two * a * C[k-1, m-1]
            end
            C[k, m] = v
        end
    end
    # E: the derivative of every polynomial, again in powers of s
    fill!(Z, zero(FloatPair))
    for k in 1:n_poly
        for power in derivative:kernel.p_deg
            Z[k, power - derivative + 1] = C[k, power + 1] * kernel.falling[power + 1]
        end
    end

    # modified Gram-Schmidt: the columns of Q become orthonormal, R is upper triangular
    fill!(R, zero(FloatPair))
    for k in 1:n_poly
        for i in 1:k-1
            s = zero(FloatPair)
            for j in 1:n_stencil
                s = s + Q[j, i] * Q[j, k]
            end
            R[i, k] = s
            for j in 1:n_stencil
                Q[j, k] = Q[j, k] - s * Q[j, i]
            end
        end
        s = zero(FloatPair)
        for j in 1:n_stencil
            s = s + Q[j, k] * Q[j, k]
        end
        norm_k = sqrt(s)
        R[k, k] = norm_k
        for j in 1:n_stencil
            Q[j, k] = Q[j, k] / norm_k
        end
    end

    # R'^-1 E by forward substitution, then minus Q' t, column by column in place
    for col in 1:n_poly
        for k in 1:n_poly
            v = Z[k, col]
            for i in 1:k-1
                v = v - R[i, k] * Z[i, col]
            end
            Z[k, col] = v / R[k, k]
        end
        for k in 1:n_poly
            s = zero(FloatPair)
            for j in 1:n_stencil
                s = s + Q[j, k] * t[j, col]
            end
            Z[k, col] = Z[k, col] - s
        end
    end

    # the table t + Q Z, rounded once
    for col in 1:n_poly
        for j in 1:n_stencil
            s = t[j, col]
            for k in 1:n_poly
                s = s + Q[j, k] * Z[k, col]
            end
            table[j, col] = Float64(s)
        end
    end
    return table
end

# The tables of the intervals `intervals` of the axis `knots`, written to `weight_coeffs`.
# One task runs this for its share of the intervals, with work arrays of its own.
function _b_pair_tables!(weight_coeffs::Vector{Matrix{T}},
                         knots::AbstractVector{<:Union{Float32,Float64}},
                         kernel::BTableKernel, intervals::AbstractVector{Int}) where {T}
    buffers = BTableBuffers(kernel)
    for k in intervals
        table = Matrix{T}(undef, 2 * kernel.M_eqs, kernel.p_deg + 1)
        _b_stencil_distances!(buffers, knots, k, kernel.M_eqs)
        weight_coeffs[k] = _b_pair_table!(table, buffers, kernel)
    end
    return weight_coeffs
end

# The kernel data of :b11 and :b13, the kernels whose tables are projected, at every
# derivative order they allow on a nonuniform grid. It depends on nothing but the kernel, so
# it is built when the package is precompiled and only read afterwards.
const B_TABLE_KERNELS = Dict((degree, derivative) => _b_table_kernel(degree, derivative)
                             for degree in (:b11, :b13)
                             for derivative in 0:_max_derivative_order(degree, true))

# The stored kernel data of `degree` at derivative order `derivative`. A combination that
# is not stored is an unsupported kernel or order, and building it raises the error for it.
function _stored_b_table_kernel(degree::Symbol, derivative::Int)
    key = (degree, derivative)
    if !haskey(B_TABLE_KERNELS, key)
        return _b_table_kernel(degree, derivative)
    end
    return B_TABLE_KERNELS[key]
end