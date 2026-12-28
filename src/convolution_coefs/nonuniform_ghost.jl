"""
    nonuniform_ghost_coefficients(knots::AbstractVector{T}, num_ghost::Int,
                                  poly_degree::Int, side::Symbol) where T

Compute ghost point coefficients for nonuniform grid boundaries using closed-form
expressions derived from symbolic Vandermonde solutions.

# Arguments
- `knots`: Full knot vector for this dimension
- `num_ghost`: Number of ghost points needed on this side (currently 1)
- `poly_degree`: Polynomial reproduction degree (2 for cubic nonuniform weights)
- `side`: `:left` or `:right`

# Returns
`Matrix{T}` of size `(num_ghost, poly_degree+1)` where row `j` contains coefficients
for computing ghost point `g_{-j}` from interior values.

# Ghost point placement
Ghost positions mirror the nearest interval spacing:
- Left:  `x_{-j} = x_1 - j * (x_2 - x_1)`
- Right: `x_{n+j} = x_n + j * (x_n - x_{n-1})`

# Closed-form expressions (degree 2)
For the left boundary with spacings h₀ = x₂ - x₁ and h₁ = x₃ - x₂:

    α₀ = 2(2h₀ + h₁) / (h₀ + h₁)
    α₁ = -(2h₀ + h₁) / h₁
    α₂ = 2h₀² / (h₁(h₀ + h₁))

For the right boundary with spacings hₘ = x_{n-1} - x_{n-2} and hₗ = x_n - x_{n-1}:

    α₀ = 2hₗ² / (hₘ(hₗ + hₘ))
    α₁ = -(2hₗ + hₘ) / hₘ
    α₂ = 2(2hₗ + hₘ) / (hₗ + hₘ)

These recover the integer coefficients [3, -3, 1] on uniform grids.
"""
function nonuniform_ghost_coefficients(knots::AbstractVector{T}, num_ghost::Int,
                                       poly_degree::Int, side::Symbol) where T
    
    coef_matrix = zeros(T, num_ghost, poly_degree + 1)
    
    if side == :left
        h0 = knots[2] - knots[1]
        h1 = knots[3] - knots[2]
        
        coef_matrix[1, 1] =  2 * (2*h0 + h1) / (h0 + h1)
        coef_matrix[1, 2] = -(2*h0 + h1) / h1
        coef_matrix[1, 3] =  2 * h0^2 / (h1 * (h0 + h1))
    else  # :right
        hm = knots[end-1] - knots[end-2]
        hl = knots[end]   - knots[end-1]
        
        coef_matrix[1, 1] =  2 * hl^2 / (hm * (hl + hm))
        coef_matrix[1, 2] = -(2*hl + hm) / hm
        coef_matrix[1, 3] =  2 * (2*hl + hm) / (hl + hm)
    end
    
    return coef_matrix
end

"""
    create_nonuniform_coefs(vs::AbstractArray{T,N}, knots::NTuple{N,AbstractVector};
                            degree::Symbol=:n3) where {T,N}

Create expanded coefficient array with ghost points for nonuniform cubic (:n3)
interpolation. The knot axes may be of different types, e.g. a range for a uniform axis and
a vector for a nonuniform one.

# Returns
Tuple `(coefs, knots_expanded)` where:
- `coefs`: Array with 1 ghost point per side per dimension
- `knots_expanded`: Tuple of expanded knot vectors including ghost positions
"""
function create_nonuniform_coefs(vs::AbstractArray{T,N}, knots::NTuple{N,AbstractVector};
                                degree::Symbol=:n3) where {T,N}
    @assert degree == :n3 "create_nonuniform_coefs only supports :n3, got $degree"

    num_ghost = 1
    poly_degree = 2
                                  
    new_dims = size(vs) .+ 2 * num_ghost
    c = zeros(T, new_dims)
    
    inner = ntuple(d -> (1+num_ghost):(new_dims[d]-num_ghost), N)
    c[inner...] = vs
    
    knots_expanded = ntuple(N) do d
        k = knots[d]
        h_first = k[2] - k[1]
        h_last = k[end] - k[end-1]
        vcat(k[1] - h_first, k, k[end] + h_last)
    end
    
    for dim in 1:N
        k = knots[dim]
        gc_left = nonuniform_ghost_coefficients(k, num_ghost, poly_degree, :left)
        gc_right = nonuniform_ghost_coefficients(k, num_ghost, poly_degree, :right)
        n_interior = size(gc_left, 2)
        
        for idx in CartesianIndices(ntuple(d -> d == dim ? (1:1) : (1:new_dims[d]), N))
            for j in 1:num_ghost
                ghost_idx = ntuple(d -> d == dim ? num_ghost + 1 - j : idx[d], N)
                val = zero(T)
                for k_idx in 1:n_interior
                    src_idx = ntuple(d -> d == dim ? num_ghost + k_idx : idx[d], N)
                    val += gc_left[j, k_idx] * c[src_idx...]
                end
                c[ghost_idx...] = val
            end
            
            n_dim = size(vs, dim)
            for j in 1:num_ghost
                ghost_idx = ntuple(d -> d == dim ? num_ghost + n_dim + j : idx[d], N)
                val = zero(T)
                for k_idx in 1:n_interior
                    src_idx = ntuple(d -> d == dim ?
                                          num_ghost + n_dim - n_interior + k_idx :
                                          idx[d], N)
                    val += gc_right[j, k_idx] * c[src_idx...]
                end
                c[ghost_idx...] = val
            end
        end
    end
    
    return c, knots_expanded
end


# ══════════════════════════════════════════════════════════════
# Ghost points for the kernels with weight tables
#
# M_eqs ghost points per side: 3 for :n4 up to 9 for :b13. Each is the value at the ghost
# knot of the polynomial through the data at the knots nearest the end, written as a
# weighted sum of these data.
# ══════════════════════════════════════════════════════════════

"""
    nonuniform_b_ghost_coefficients(knots, num_ghost, poly_degree, side)

Weights that extrapolate the data to the ghost points at one end of an axis, for the kernels
with weight tables.

A ghost value is the value at the ghost knot of the polynomial of degree `poly_degree`
through the `poly_degree + 1` data values nearest the end, so the weights are the Lagrange
polynomials of these knots there. With the distances z from the end knot, in units of the
end interval, ghost g lies at the distance g and the weight of knot j is

    product over all k of (g - z[k]), divided by
    (g - z[j]) times the product over k other than j of (z[j] - z[k])

# Arguments
- `knots`: Original (unexpanded) knot vector
- `num_ghost`: Number of ghost points per side (= M_eqs)
- `poly_degree`: Polynomial reproduction degree
- `side`: `:left` or `:right`

# Returns
A matrix of size `(num_ghost, poly_degree + 1)`. Row `g` holds the weights of ghost point
`g` (g = 1 is closest to the end), in the order of the knots. The weights of the wide
kernels are large and of alternating sign, so they are returned with more digits than the
data have: as `FloatPair` for Float32 and Float64 knots, and as `BigFloat` at 256 bits for
any other type.
"""
function nonuniform_b_ghost_coefficients(knots::AbstractVector{<:Union{Float32,Float64}},
                                         num_ghost::Int, poly_degree::Int, side::Symbol)
    end_knot, neighbour, nearest = _end_knots(knots, poly_degree + 1, side)
    # the differences of two knots are formed without error
    x_end = Float64(end_knot)
    width = _pair_difference(Float64(neighbour), x_end)
    distances = [-(_pair_difference(Float64(x), x_end) / width) for x in nearest]
    return _ghost_weights(distances, num_ghost)
end

function nonuniform_b_ghost_coefficients(knots::AbstractVector, num_ghost::Int,
                                         poly_degree::Int, side::Symbol)
    end_knot, neighbour, nearest = _end_knots(knots, poly_degree + 1, side)
    return setprecision(BigFloat, 256) do
        x_end = BigFloat(end_knot)
        width = BigFloat(neighbour) - x_end
        distances = [-((BigFloat(x) - x_end) / width) for x in nearest]
        _ghost_weights(distances, num_ghost)
    end
end

# Degree of the polynomials that extrapolate the data to the ghosts of `kernel` on an axis
# with `n` knots. For the kernels with closed-form tables it is one above the degree of the
# kernel. The derivatives at the knots near an end are then nearly as accurate as elsewhere;
# for :n4, :n7 and :n9 they are those of the difference formula of the kernel on its usual
# number of knots, moved to lie inside the grid. An axis with too few knots for this, and
# the projected kernels, take the degree of the kernel.
function _ghost_degree(kernel::Symbol, n::Int)
    _, degree = nonuniform_b_params(kernel)
    if haskey(KNOT_DERIVATIVES, kernel) && n >= degree + 2
        return degree + 1
    end
    return degree
end

# The knot at one end of an axis, the knot next to it and the `count` knots nearest the end
function _end_knots(knots::AbstractVector, count::Int, side::Symbol)
    n = length(knots)
    if side === :left
        return knots[1], knots[2], view(knots, 1:count)
    end
    return knots[n], knots[n-1], view(knots, n-count+1:n)
end

# The weights of the knots at `distances` from the end knot, counted outwards, for the
# ghosts at the distances 1 to `num_ghost`
function _ghost_weights(distances::Vector{W}, num_ghost::Int) where {W}
    n = length(distances)
    # the part of each weight that is the same for all ghosts
    inverses = Vector{W}(undef, n)
    for j in 1:n
        denominator = one(W)
        for k in 1:n
            if k != j
                denominator *= distances[j] - distances[k]
            end
        end
        inverses[j] = one(W) / denominator
    end

    weights = Matrix{W}(undef, num_ghost, n)
    for g in 1:num_ghost
        ghost = W(Float64(g))
        numerator = one(W)
        for k in 1:n
            numerator *= ghost - distances[k]
        end
        for j in 1:n
            weights[g, j] = numerator * inverses[j] / (ghost - distances[j])
        end
    end
    return weights
end


"""
    create_nonuniform_b_coefs_perdim(vs::AbstractArray{T,N},
                                     knots::NTuple{N,AbstractVector},
                                     degrees::NTuple{N,Symbol}) where {T,N}

Create the expanded coefficient array with ghost points for nonuniform b-kernel
interpolation.

# Arguments
- `vs`: Input data values on the interior grid
- `knots`: Tuple of knot vectors, one per dimension
- `degrees`: Kernel symbol per dimension (`:n4`, `:n5`, `:n7`, `:n9`, `:b11`, `:b13`)

# Returns
The coefficient array, with `M_eqs` ghost points per side in every dimension, each
dimension by the `M_eqs` of its own kernel. The ghost values are filled dimension by
dimension (see `_fill_b_ghosts!`), by polynomials of the degree of `_ghost_degree`.
"""
function create_nonuniform_b_coefs_perdim(vs::AbstractArray{T,N},
                                           knots::NTuple{N,AbstractVector},
                                           degrees::NTuple{N,Symbol}) where {T,N}
    M_eqs_d = ntuple(d -> nonuniform_b_params(degrees[d])[1], N)

    # Each dim padded by its own M_eqs
    new_dims = ntuple(d -> size(vs, d) + 2 * M_eqs_d[d], N)
    c = zeros(T, new_dims...)

    # Copy interior values — offset is M_eqs_d[d] per dim
    inner = ntuple(d -> (1 + M_eqs_d[d]):(new_dims[d] - M_eqs_d[d]), N)
    c[inner...] = vs

    # Fill ghost points dimension by dimension
    for dim in 1:N
        ng = M_eqs_d[dim]
        k  = knots[dim]
        ghost_degree = _ghost_degree(degrees[dim], size(vs, dim))
        gc_left  = nonuniform_b_ghost_coefficients(k, ng, ghost_degree, :left)
        gc_right = nonuniform_b_ghost_coefficients(k, ng, ghost_degree, :right)
        _fill_b_ghosts!(c, gc_left, gc_right, dim, ng, size(vs, dim))
    end

    return c
end

# Ghost values of `c` along dimension `dim`, for Float32 and Float64 data: `ng` ghosts on
# each side of the `n_dim` data values, in every slice perpendicular to `dim`. The
# extrapolation coefficients `gc_left` and `gc_right` of the wide kernels are large and of
# alternating sign (of order 10⁷ for :b13), so rounding them to T, or a plain sum in T,
# leaves errors in the ghosts far above rounding in the value itself. Each coefficient is
# therefore kept as a pair of Float64 (see `_split_leading`) and each ghost is formed by a
# compensated sum in Float64 (see `_compensated_add`), which gives the result of a sum in
# BigFloat. The data are widened to Float64 exactly, and each ghost is rounded to T once.
function _fill_b_ghosts!(c::AbstractArray{T,N}, gc_left::Matrix, gc_right::Matrix,
                         dim::Int, ng::Int, n_dim::Int) where {T<:Union{Float32,Float64},N}
    left_hi, left_lo = _split_leading(gc_left)
    right_hi, right_lo = _split_leading(gc_right)
    n_interior_pts = size(gc_left, 2)
    new_dims = size(c)
    # the first data value that the right ghosts read, as a position in `c` along `dim`
    right_start = ng + n_dim - n_interior_pts
    for idx in CartesianIndices(ntuple(d -> d == dim ? (1:1) : (1:new_dims[d]), Val(N)))
        for g in 1:ng
            ghost_idx = ntuple(d -> d == dim ? ng + 1 - g : idx[d], Val(N))
            total = 0.0
            correction = 0.0
            for k_idx in 1:n_interior_pts
                src_idx = ntuple(d -> d == dim ? ng + k_idx : idx[d], Val(N))
                total, correction = _compensated_add(total, correction, left_hi[g, k_idx],
                                                     left_lo[g, k_idx],
                                                     Float64(c[src_idx...]))
            end
            c[ghost_idx...] = T(total + correction)
        end

        for g in 1:ng
            ghost_idx = ntuple(d -> d == dim ? ng + n_dim + g : idx[d], Val(N))
            total = 0.0
            correction = 0.0
            for k_idx in 1:n_interior_pts
                src_idx = ntuple(d -> d == dim ? right_start + k_idx : idx[d], Val(N))
                total, correction = _compensated_add(total, correction, right_hi[g, k_idx],
                                                     right_lo[g, k_idx],
                                                     Float64(c[src_idx...]))
            end
            c[ghost_idx...] = T(total + correction)
        end
    end
    return c
end

# Ghost values of `c` along dimension `dim`, for every other data type, BigFloat among
# them: the same ghosts as the method above, formed in BigFloat at 256 bits. The
# coefficients and the data are widened to BigFloat, and each ghost is rounded to T once.
function _fill_b_ghosts!(c::AbstractArray{T,N}, gc_left::Matrix, gc_right::Matrix,
                         dim::Int, ng::Int, n_dim::Int) where {T,N}
    n_interior_pts = size(gc_left, 2)
    new_dims = size(c)
    # the first data value that the right ghosts read, as a position in `c` along `dim`
    right_start = ng + n_dim - n_interior_pts
    setprecision(BigFloat, 256) do
        left = BigFloat.(gc_left)
        right = BigFloat.(gc_right)
        for idx in CartesianIndices(ntuple(d -> d == dim ? (1:1) : (1:new_dims[d]), N))
            for g in 1:ng
                ghost_idx = ntuple(d -> d == dim ? ng + 1 - g : idx[d], N)
                val = zero(BigFloat)
                for k_idx in 1:n_interior_pts
                    src_idx = ntuple(d -> d == dim ? ng + k_idx : idx[d], N)
                    val += left[g, k_idx] * BigFloat(c[src_idx...])
                end
                c[ghost_idx...] = T(val)
            end

            for g in 1:ng
                ghost_idx = ntuple(d -> d == dim ? ng + n_dim + g : idx[d], N)
                val = zero(BigFloat)
                for k_idx in 1:n_interior_pts
                    src_idx = ntuple(d -> d == dim ? right_start + k_idx : idx[d], N)
                    val += right[g, k_idx] * BigFloat(c[src_idx...])
                end
                c[ghost_idx...] = T(val)
            end
        end
    end
    return c
end