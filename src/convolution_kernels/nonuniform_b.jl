# ============================================================
# Nonuniform b-kernel interpolation — core precomputation
# 
# For any b-series kernel (b5, b7, b9, b11, b13), provides
# high-order interpolation and derivatives on nonuniform grids.
#
# Three key adaptations from uniform to nonuniform:
#   1. Binomial expansion of K^(n)(offset + sgn·s) with power shift
#      (derivative coefficients c[k] represent t^(k-derivative))
#   2. Sign correction sgn^derivative for odd-derivative kernels
#   3. Reproduction projection V'·coeffs = E to enforce polynomial
#      exactness, with E indexed as E[moment, s_power]
#
# The (1/h₀)^derivative chain rule factor is applied at evaluation
# time, matching the uniform-grid pattern.
#
# All precomputation uses Rational{BigInt} for exact arithmetic.
# The result is stored as Float64 polynomial coefficients for fast evaluation.
# ============================================================


"""
    nonuniform_b_params(degree::Symbol) -> (M_eqs, p_deg)

Return kernel parameters for a b-series kernel:
- `M_eqs`: number of piecewise pieces (= support radius)
- `p_deg`: polynomial degree of the kernel
"""
function nonuniform_b_params(degree::Symbol)
    degree == :b5  && return (5,  5)
    degree == :b7  && return (6,  7)
    degree == :b9  && return (7,  9)
    degree == :b11 && return (8, 11)
    degree == :b13 && return (9, 13)
    error("nonuniform_b_params: unsupported kernel $degree")
end


"""
    _get_kernel_rational_coefs(degree::Symbol, derivative::Int=0)
        -> Dict{Int, Vector{Rational{BigInt}}}

Return the kernel piece coefficients as exact rationals. For derivative > 0 the base
coefficients are differentiated exactly on the spot by `_derivative_coefs`. Used by both the
nonuniform and the uniform axes of a b-kernel interpolant that has at least one nonuniform
axis; the order is checked per axis by the constructor, and here only against the wider
nonuniform limit, `_max_derivative_order(degree, true)`, as a backstop for internal calls.
"""
function _get_kernel_rational_coefs(degree::Symbol, derivative::Int=0)
    base = if degree == :b5
        b5_coefs
    elseif degree == :b7
        b7_coefs
    elseif degree == :b9
        b9_coefs
    elseif degree == :b11
        b11_coefs
    elseif degree == :b13
        b13_coefs
    else
        error("_get_kernel_rational_coefs: unsupported kernel $degree")
    end
    max_order = _max_derivative_order(degree, true)
    0 <= derivative <= max_order ||
        throw(ArgumentError("$degree: derivative order $derivative not available on a " *
                            "nonuniform grid (max $max_order)"))
    coefs_dict = derivative == 0 ? base : _derivative_coefs(base, derivative)

    # Convert from Dict{Symbol, Vector} to Dict{Int, Vector{Rational{BigInt}}}
    result = Dict{Int, Vector{Rational{BigInt}}}()
    for (sym, coeffs) in coefs_dict
        idx = parse(Int, string(sym)[3:end])  # :eq1 -> 1, :eq2 -> 2, etc.
        result[idx] = Rational{BigInt}.(coeffs)
    end
    return result
end


"""
    precompute_nonuniform_b_interval(knots_r, i, kernel_coefs, M_eqs, p_deg, derivative)

Precompute weight polynomial coefficients for one interval using exact arithmetic.

The three key operations for derivative support:

1. **Binomial expansion with power shift**: The derived derivative coefficients
   c[k] represent t^(k-derivative), not t^k (the first `derivative` entries of every
   piece are zero, see `_derivative_coefs`).
   So we expand (offset + sgn·s)^(k-derivative) for k ≥ derivative.

2. **Sign correction**: For odd derivatives, multiply target by sgn (= sign(s - d_j)
   for all s ∈ [0,1]), since K^(n)(|t|) · sign(t)^n.

3. **Reproduction projection**: Enforce Σ w_j · node_j^m = E[m, :] · s_vec,
   where E[m, s_power] = falling(m, n) · h₀^m · δ(s_power, m-n).
   Note: E is indexed as E[moment_row, s_power_col].
   For d0 this is diagonal (E[m,m] = h₀^m).
   For d1 this is sub-diagonal (E[m, m-1] = m · h₀^m).
"""
function precompute_nonuniform_b_interval(::Type{F}, knots_r::Vector{Rational{BigInt}},
                                          i::Int,
                                           kernel_coefs::Dict{Int,Vector{Rational{BigInt}}},
                                           M_eqs::Int, p_deg::Int, derivative::Int;
                                           precision_bits=256) where {F<:AbstractFloat}
    setprecision(BigFloat, precision_bits) do
        T = BigFloat # the working precision of the projection; F is the element type stored
        n_stencil = 2 * M_eqs
        n_poly = p_deg + 1
        h0 = knots_r[i+1] - knots_r[i]

        # Node positions relative to knots[i]
        nodes = [knots_r[i - M_eqs + j] - knots_r[i] for j in 1:n_stencil]

        # ── Step 1: Target weights as exact polynomials in s ──
        target = zeros(T, n_stencil, n_poly)

        for j in 1:n_stencil
            d_j = nodes[j] // h0

            if d_j >= 1
                offset = d_j; sgn = T(-1)
            else
                offset = -d_j; sgn = T(1)
            end

            t_at_0, t_at_1 = offset, offset + sgn
            t_min, t_max = minmax(t_at_0, t_at_1)

            # Find kernel piece containing [t_min, t_max]
            piece = 0
            for p in 1:M_eqs
                if t_min >= p - 1 && t_max <= p
                    piece = p
                    break
                end
            end

            piece == 0 && continue  # outside support → zero weight

            # Binomial expansion of K^(n)(offset + sgn·s)
            # The stored d_n coefficients c[k] represent t^(k-derivative):
            #   K^(n)(t) = Σ_{k≥derivative} c[k] · t^(k-derivative)
            # Substituting t = offset + sgn·s and expanding via binomial theorem:
            c = kernel_coefs[piece]
            for k in derivative:(length(c)-1)   # 0-based coefficient index
                c_k = c[k+1]                    # 1-based Julia indexing
                c_k == 0 && continue
                actual_power = k - derivative    # true power of t in K^(n)
                for m in 0:actual_power
                    binom = T(binomial(BigInt(actual_power), BigInt(m)))
                    target[j, m+1] += c_k * binom * offset^(actual_power - m) * sgn^m
                end
            end

            # Sign correction for odd derivatives:
            # K^(n)(|t|) · sign(t)^n where sign(t) = sign(s - d_j) = sgn
            if isodd(derivative)
                for m in 1:n_poly
                    target[j, m] *= sgn
                end
            end
        end

        # ── Step 2: Reproduction projection (exact) ──
        # Normalized nodes ξ_j = node_j / h0 — O(M_eqs) magnitudes regardless of mesh size
        ξ = [nodes[j] // h0 for j in 1:n_stencil]
        V = zeros(T, n_stencil, n_poly)
        for j in 1:n_stencil
            V[j,1] = T(1)
            for m in 2:n_poly
                V[j,m] = V[j,m-1] * ξ[j]
            end
        end

        # Build E: reproduction target
        # E[moment_row, s_power_col]: what Σ w_j · node_j^m should equal as polynomial in s
        #
        # For derivative=0: E[m, m] = h₀^m  (diagonal)
        #   → Σ w_j · node_j^m = (h₀·s)^m
        #
        # For derivative=n: E[m, m-n] = falling(m,n) · h₀^m  (for m ≥ n)
        #   → (1/h₀)^n · Σ w_j · node_j^m = falling(m,n) · (h₀·s)^(m-n)
        #   → Σ w_j · node_j^m = falling(m,n) · h₀^m · s^(m-n)
        E = zeros(T, n_poly, n_poly)

        for m_row in 1:n_poly   # m_row = moment + 1 (1-based, 0-based power = m_row-1)
            power = m_row - 1   # 0-based exponent
            if power < derivative
                continue         # falling factorial is zero for power < derivative
            end
            # falling(power, derivative) = power · (power-1) · ... · (power-derivative+1)
            falling = T(1)
            for k in 0:derivative-1
                falling *= (power - k)
            end
            s_power = power - derivative   # 0-based power of s
            s_col = s_power + 1            # 1-based column in E
            E[m_row, s_col] = falling #* h0^power
        end

        # Projection: coeffs = target - V · Λ where Λ = (V'V)⁻¹ (V'·target - E)
        Fact = qr(V)
        Λ = (Fact.R' * Fact.R) \ (V' * target - E)
        coeffs_rational = target - V * Λ

        # Round once to the element type of the interpolant: Float64 for fast evaluation, or
        # BigFloat (at the caller's precision) for an interpolant that is to go beyond it
        return F.(coeffs_rational)
    end
end


"""
    _b_expanded_knots(knots, M_eqs)

The knots with `M_eqs` ghost knots on each side, which continue the axis with the spacing
of its end interval. The ghost knots are placed exactly and then rounded once.
"""
function _b_expanded_knots(knots::AbstractVector{T}, M_eqs::Int) where {T}
    n = length(knots)
    expanded = Vector{T}(undef, n + 2 * M_eqs)
    copyto!(expanded, M_eqs + 1, knots, 1, n)
    for g in 1:M_eqs
        expanded[M_eqs + 1 - g] = T(_exact_knot(knots, 1 - g))
        expanded[M_eqs + n + g] = T(_exact_knot(knots, n + g))
    end
    return expanded
end

"""
    _b_weight_tables!(weight_coeffs, knots, degree, derivative, intervals)

Compute the weight tables of the intervals listed in `intervals` on the axis `knots` (the
original knots, without ghosts) and store them in `weight_coeffs`; the other entries are
left as they are.

For `Float32` and `Float64` knots the tables are formed in pair arithmetic (see
`_b_pair_table!`); for any other type, `BigFloat` among them, in `BigFloat` at 256 bits
(see `precompute_nonuniform_b_interval`). The two agree to rounding. Everything that needs
tables goes through this function, so a table depends only on the knots around its
interval and not on who asked for it.
"""
function _b_weight_tables!(weight_coeffs::Vector{Matrix{T}}, knots::AbstractVector{T},
                           degree::Symbol, derivative::Int,
                           intervals::AbstractVector{Int}) where {T<:Union{Float32,Float64}}
    kernel = _stored_b_table_kernel(degree, derivative)
    n_wanted = length(intervals)
    if n_wanted == 0
        return weight_coeffs
    end

    # the intervals are shared out among tasks, each with work arrays of its own
    n_tasks = min(Threads.nthreads(), n_wanted)
    per_task = cld(n_wanted, n_tasks)
    tasks = map(1:per_task:n_wanted) do first_i
        last_i = min(first_i + per_task - 1, n_wanted)
        share = view(intervals, first_i:last_i)
        Threads.@spawn _b_pair_tables!(weight_coeffs, knots, kernel, share)
    end
    foreach(wait, tasks)
    return weight_coeffs
end

function _b_weight_tables!(weight_coeffs::Vector{Matrix{T}}, knots::AbstractVector{T},
                           degree::Symbol, derivative::Int,
                           intervals::AbstractVector{Int}) where {T}
    M_eqs, p_deg = nonuniform_b_params(degree)
    n = length(knots)

    # the knots and their ghost knots as exact rationals
    knots_exp_r = Rational{BigInt}[_exact_knot(knots, idx) for idx in 1-M_eqs:n+M_eqs]

    # kernel coefficients of the derivative order
    kernel_coefs = _get_kernel_rational_coefs(degree, derivative)

    Threads.@threads for i in eachindex(intervals)
        k = intervals[i]
        # interval k sits at index k + M_eqs of the expanded knots
        weight_coeffs[k] = precompute_nonuniform_b_interval(
            T, knots_exp_r, k + M_eqs, kernel_coefs, M_eqs, p_deg, derivative)
    end
    return weight_coeffs
end

"""
    precompute_nonuniform_b_all(knots, degree, derivative=0)

Precompute weight coefficients for ALL intervals of a 1D nonuniform grid (see
`_b_weight_tables!` for the arithmetic).

# Arguments
- `knots`: original (unexpanded) knot vector
- `degree`: kernel symbol (`:b5`, `:b7`, etc.)
- `derivative`: derivative order — selects the appropriate kernel coefficients
  and reproduction target. The (1/h₀)^derivative post-multiply is applied
  at evaluation time.

# Returns
- `weight_coeffs`: one matrix per interval, with the element type of the knots
- `knots_expanded`: expanded knot vector with ghost points
"""
function precompute_nonuniform_b_all(knots::AbstractVector{T}, degree::Symbol,
                                      derivative::Int=0) where T
    M_eqs, _ = nonuniform_b_params(degree)
    n_intervals = length(knots) - 1
    weight_coeffs = Vector{Matrix{T}}(undef, n_intervals)
    _b_weight_tables!(weight_coeffs, knots, degree, derivative, 1:n_intervals)
    return weight_coeffs, _b_expanded_knots(knots, M_eqs)
end

"""
    precompute_uniform_b_all(knots, degree, derivative=0)

Precompute weight polynomial coefficients for uniform b-kernel interpolation.

For uniform grids, the kernel piece polynomials are converted from |t|-space to
s-space (local interval coordinate) via binomial expansion. No Vandermonde projection
is needed because the uniform kernel has exact polynomial reproduction built in.

All intervals produce identical weight matrices, so we compute once and copy.

# How it works
The kernel evaluates `K(|t|)` where `|t| = offset ± s` and offset is an integer.
The binomial theorem expands `(offset ± s)^k` to convert the kernel piece polynomial
from |t|-coordinates to s-coordinates suitable for Horner evaluation.

Piece selection uses the midpoint `|t(s=1/2)|` to avoid ambiguity at integer
boundaries where the kernel is zero.
"""
function precompute_uniform_b_all(knots::AbstractVector{T}, degree::Symbol,
                                      derivative::Int=0) where T
    M_eqs, p_deg = nonuniform_b_params(degree)
    n = length(knots)
    n_intervals = n - 1

    R = Rational{BigInt}
    h = R(knots[2] - knots[1])

    # Expand with ghost points
    knots_r = Rational{BigInt}.(knots)
    knots_exp_r = copy(knots_r)
    for _ in 1:M_eqs
        pushfirst!(knots_exp_r, knots_exp_r[1] - h)
        push!(knots_exp_r, knots_exp_r[end] + h)
    end

    kernel_coefs = _get_kernel_rational_coefs(degree, derivative)

    n_stencil = 2 * M_eqs
    n_poly = p_deg + 1

    # Representative interval: index M_eqs+1 in expanded knots
    i_ref = M_eqs + 1

    target = zeros(R, n_stencil, n_poly)

    for j in 1:n_stencil
        # Node position relative to interval start, normalized by h
        d_j = (knots_exp_r[i_ref - M_eqs + j] - knots_exp_r[i_ref]) // h

        # The kernel evaluates at |t| where t = (x - knot_j)/h
        # At position s ∈ [0,1] within interval: x = knot_i + s·h
        # So t_j = s - d_j, and |t_j| = |s - d_j|
        #
        # For d_j <= 0 (nodes to the left): |t_j| = s - d_j = s + |d_j|
        #   offset = |d_j|, sgn = +1, |t| = offset + s
        # For d_j >= 1 (nodes to the right): |t_j| = d_j - s
        #   offset = d_j, sgn = -1, |t| = offset - s

        if d_j >= 1
            offset = d_j
            sgn = R(-1)
        else
            offset = -d_j
            sgn = R(1)
        end

        # Find which kernel piece covers this range using midpoint
        # to avoid ambiguity at integer boundaries where kernel is zero.
        # Kernel pieces: eq_p covers |t| ∈ [p-1, p), with |t| >= M_eqs → zero
        t_mid = abs(offset + sgn * R(1//2))
        piece = 0
        for p in 1:M_eqs
            if t_mid >= p - 1 && t_mid < p
                piece = p
                break
            end
        end

        piece == 0 && continue

        c = kernel_coefs[piece]

        # Kernel evaluates: Σ_{k=0}^{deg} c[k+1] · |t|^k
        # With |t| = offset + sgn·s, expand via binomial theorem:
        # (offset + sgn·s)^k = Σ_{m=0}^{k} C(k,m) · offset^(k-m) · (sgn·s)^m
        #
        # So coeff of s^m = Σ_{k=m}^{deg} c[k+1] · C(k,m) · offset^(k-m) · sgn^m

        for k in 0:(length(c)-1)
            c_k = c[k+1]
            c_k == 0 && continue
            for m in 0:k
                binom = R(binomial(BigInt(k), BigInt(m)))
                target[j, m+1] += c_k * binom * offset^(k-m) * sgn^m
            end
        end

        # Sign correction for odd derivatives: kernel uses sign(t) factor
        if isodd(derivative)
            sgn_sign = (d_j >= 0) ? R(1) : R(-1)
            for m in 1:n_poly
                target[j, m] *= sgn_sign
            end
        end
    end

    ref = Float64.(target)
    weight_coeffs = [ref for _ in 1:n_intervals]
    knots_expanded = T.(knots_exp_r)
    return weight_coeffs, knots_expanded
end