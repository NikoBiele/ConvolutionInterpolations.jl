# The ghost points of a uniform grid in two or more dimensions, filled for many
# neighbouring lines at a time. The rules and the arithmetic are those of
# `apply_boundary_conditions_for_dim!`, which works on one line at a time, so the ghost
# values are the same to the last bit. Here every step runs across the lines of a block,
# which lets the processor treat several lines with each instruction.

# How many neighbouring lines a block holds
const BLOCK_LINES = 64

"""
    BlockBuffers{T,A}

Scratch arrays for one block of lines, used by `fill_ghost_points_blocked!`. `T` is the
element type of the data and `A` the type in which the `:detect` test adds, at least
`Float64`.

# Fields
- `raw::Matrix{T}`: the data values nearest to the boundary; row `i` is a line of the block
  and column `j` lies `j - 1` steps inside the boundary
- `centered::Matrix{T}`: the same values minus the mean of their line
- `mean::Vector{T}`: the mean of every line
- `lowest::Vector{T}`, `highest::Vector{T}`: the range of the centered values of every line
- `largest::Vector{T}`: the largest absolute centered value of every line
- `difference::Vector{A}`: one difference of every line
- `worst::Vector{A}`: the largest absolute difference of every line
- `total::Vector{T}`, `carry::Vector{T}`: the running sum of the compensated dot product of
  every line, and its running rounding error
- `rejected::Vector{Bool}`: whether the `:detect` test rejects the line

See also: `BlockBuffers(T, depth)`.
"""
struct BlockBuffers{T,A}
    raw::Matrix{T}
    centered::Matrix{T}
    mean::Vector{T}
    lowest::Vector{T}
    highest::Vector{T}
    largest::Vector{T}
    difference::Vector{A}
    worst::Vector{A}
    total::Vector{T}
    carry::Vector{T}
    rejected::Vector{Bool}
end

"""
    BlockBuffers(T::Type, depth::Int)

Scratch arrays for blocks that read up to `depth` data values along every line. The arrays
are not initialized: every step writes what the next one reads.
"""
function BlockBuffers(::Type{T}, depth::Int) where {T}
    A = promote_type(T, Float64)
    return BlockBuffers{T,A}(
        Matrix{T}(undef, BLOCK_LINES, depth),
        Matrix{T}(undef, BLOCK_LINES, depth),
        Vector{T}(undef, BLOCK_LINES),
        Vector{T}(undef, BLOCK_LINES),
        Vector{T}(undef, BLOCK_LINES),
        Vector{T}(undef, BLOCK_LINES),
        Vector{A}(undef, BLOCK_LINES),
        Vector{A}(undef, BLOCK_LINES),
        Vector{T}(undef, BLOCK_LINES),
        Vector{T}(undef, BLOCK_LINES),
        Vector{Bool}(undef, BLOCK_LINES))
end

"""
    _detect_depth(kernel::Symbol, eqs::Int)

How many data values along a line the `:detect` rule reads, on an axis that has that many:
the window of the test, or `eqs` where that is more. The mean of a line is taken over these
values.
"""
function _detect_depth(kernel::Symbol, eqs::Int)
    return max(GHOST_WIDTHS[kernel].narrow + 3, eqs)
end

"""
    _blocked_side_rule(bc::Symbol, kernel::Symbol, n::Int)

The ghost matrix of one side of an axis with `n` data values, and whether the lines must
pass the `:detect` test to use it. A line that fails the test takes the linear rule, and so
does every line where the axis has too few values for the polynomial or for its test.
"""
function _blocked_side_rule(bc::Symbol, kernel::Symbol, n::Int)
    narrow = get_polynomial_ghost_coeffs(:poly, kernel)
    width = size(narrow, 2)
    if bc === :linear
        return LINEAR_GHOST_MATRIX, false
    elseif bc === :quadratic
        return QUADRATIC_GHOST_MATRIX, false
    elseif bc === :poly
        if n < width
            return LINEAR_GHOST_MATRIX, false
        end
        return narrow, false
    elseif bc === :detect
        # the test takes differences of order `width`, which need one value more
        if n < width + 1
            return LINEAR_GHOST_MATRIX, false
        end
        wide = GHOST_MATRICES[GHOST_WIDTHS[kernel].wide]
        return detect_ghost_matrix(narrow, wide, n), true
    end
    throw(ArgumentError("Unsupported boundary condition: $(bc)"))
end

# Copy the `depth` data values nearest to the boundary of every line of a block. `start` is
# the linear index in `c` of the boundary value of the first line, `line_step` the distance
# in memory from one line to the next, and `inward` that from one value of a line to the
# next one inside.
function _load_block!(buffers::BlockBuffers, c::Array, start::Int, line_step::Int,
                      inward::Int, num_lines::Int, depth::Int)
    raw = buffers.raw
    for j in 1:depth
        first_value = start + (j - 1) * inward
        if line_step == 1
            # the lines lie next to each other in memory: a plain copy
            @inbounds @simd for i in 1:num_lines
                raw[i, j] = c[first_value + i - 1]
            end
        else
            @inbounds for i in 1:num_lines
                raw[i, j] = c[first_value + (i - 1) * line_step]
            end
        end
    end
    return nothing
end

# Subtract from every line of a block the mean of its `depth` values. The values are added
# in increasing index order on both sides, as for a single line: on the right side that
# order starts at the innermost value.
function _center_block!(buffers::BlockBuffers{T}, num_lines::Int, depth::Int,
                        right::Bool) where {T}
    (; raw, centered, mean) = buffers
    @inbounds for i in 1:num_lines
        mean[i] = zero(T)
    end
    for step in 1:depth
        j = right ? depth - step + 1 : step
        @inbounds @simd for i in 1:num_lines
            mean[i] += raw[i, j]
        end
    end
    @inbounds @simd for i in 1:num_lines
        mean[i] /= depth
    end
    for j in 1:depth
        @inbounds @simd for i in 1:num_lines
            centered[i, j] = raw[i, j] - mean[i]
        end
    end
    return nothing
end

"""
    _detect_block!(buffers::BlockBuffers, num_lines::Int, depth::Int, right::Bool,
                   weights::Vector{Int})

The `:detect` test of `bc_guard_diff` for every line of a block. `weights` are those of the
difference of order `length(weights) - 1`. A line is rejected when one of its differences,
over any run of consecutive values in the window of the test, exceeds the range of the
values in the window. Stores the decisions in `buffers.rejected` and returns the number of
rejected lines.
"""
function _detect_block!(buffers::BlockBuffers{T,A}, num_lines::Int, depth::Int,
                        right::Bool, weights::Vector{Int}) where {T,A}
    _center_block!(buffers, num_lines, depth, right)
    (; centered, lowest, highest, largest, difference, worst, rejected) = buffers
    order = length(weights) - 1
    window = min(depth, order + 3)

    # the range and the largest absolute value of every line
    @inbounds for i in 1:num_lines
        lowest[i] = typemax(T)
        highest[i] = typemin(T)
        largest[i] = zero(T)
        worst[i] = zero(A)
    end
    for j in 1:window
        @inbounds @simd for i in 1:num_lines
            value = centered[i, j]
            lowest[i] = min(lowest[i], value)
            highest[i] = max(highest[i], value)
            largest[i] = max(largest[i], abs(value))
        end
    end

    # the largest difference of every line, over the runs that fit in the window
    for skipped in 0:(window - order - 1)
        @inbounds for i in 1:num_lines
            difference[i] = zero(A)
        end
        for d in 0:order
            weight = A(weights[d + 1])
            j = 1 + skipped + order - d
            @inbounds @simd for i in 1:num_lines
                difference[i] = muladd(weight, A(centered[i, j]), difference[i])
            end
        end
        @inbounds @simd for i in 1:num_lines
            worst[i] = max(worst[i], abs(difference[i]))
        end
    end

    # the second term allows for the rounding of the data themselves
    kappa = A(T(BC_GUARD_K[]))
    rounding = A(eps(T))
    growth = A(1 << min(order, 30))
    num_rejected = 0
    @inbounds for i in 1:num_lines
        tolerance = kappa * A(highest[i] - lowest[i]) + rounding * A(largest[i]) * growth
        rejected[i] = worst[i] > tolerance
        num_rejected += rejected[i]
    end
    return num_rejected
end

# Fill the ghost points of every line of a block with one ghost matrix, from the values in
# `buffers.raw`. This is the compensated dot product of `_compensated_row_dot`, with the
# same operations in the same order for every line, taken across the lines.
function _fill_block!(buffers::BlockBuffers{T}, c::Array{T}, start::Int, line_step::Int,
                      inward::Int, num_lines::Int, matrix::Matrix{Int},
                      num_ghost::Int) where {T}
    (; raw, total, carry) = buffers
    for g in 1:num_ghost
        @inbounds for i in 1:num_lines
            total[i] = zero(T)
            carry[i] = zero(T)
        end
        for j in 1:size(matrix, 2)
            weight = T(matrix[g, j])
            @inbounds @simd for i in 1:num_lines
                # the product and the new sum, each with its exact rounding error
                product, product_error = _two_prod(weight, raw[i, j])
                new_total, sum_error = _two_sum(total[i], product)
                total[i] = new_total
                carry[i] += product_error + sum_error
            end
        end
        # ghost point g lies g steps outside the boundary value
        first_ghost = start - g * inward
        if line_step == 1
            @inbounds @simd for i in 1:num_lines
                c[first_ghost + i - 1] = total[i] + carry[i]
            end
        else
            @inbounds for i in 1:num_lines
                c[first_ghost + (i - 1) * line_step] = total[i] + carry[i]
            end
        end
    end
    return nothing
end

# Fill the ghost points of the single line whose boundary value has linear index `start`
function _fill_line!(c::Array{T}, start::Int, inward::Int, matrix::Matrix{Int},
                     num_ghost::Int) where {T}
    for g in 1:num_ghost
        c[start - g * inward] = _compensated_row_dot(
            matrix, g, j -> c[start + (j - 1) * inward], size(matrix, 2), T)
    end
    return nothing
end

"""
    fill_ghost_points_blocked!(c::Array{T,N}, dim::Int, eqs::NTuple{N,Int},
                               bc::Tuple{Symbol,Symbol}, kernel::Symbol,
                               buffers::BlockBuffers{T}) where {T,N}

Fill the ghost points of dimension `dim` on both sides, for a uniform grid in two or more
dimensions.

# Arguments
- `c::Array{T,N}`: Coefficient array to modify; the data values along each line are read
  from it
- `dim::Int`: Dimension whose ghost points are filled
- `eqs::NTuple{N,Int}`: Number of equations of every dimension (dimension `d` has
  `eqs[d] - 1` ghost points per side)
- `bc::Tuple{Symbol,Symbol}`: The left and right rule of `dim`, each `:detect`, `:poly`,
  `:linear` or `:quadratic`
- `kernel::Symbol`: Kernel of `dim`
- `buffers::BlockBuffers{T}`: Scratch arrays, deep enough for `_detect_depth` values

# Details
The ghost values equal those of `apply_boundary_conditions_for_dim!` to the last bit, and
`:detect` decides for every line on its own.

The dimensions must be filled in order, from 1 to `N`. A pass includes the lines through
the ghost points of the dimensions before `dim`, so that edges and corners are extrapolated
from ghost values. It leaves out the lines through those of the dimensions after `dim`: the
passes of these dimensions fill every point of such lines.

See also: `BlockBuffers`, `apply_boundary_conditions_for_dim!`,
`create_convolutional_coefs`.
"""
function fill_ghost_points_blocked!(c::Array{T,N}, dim::Int, eqs::NTuple{N,Int},
                                    bc::Tuple{Symbol,Symbol}, kernel::Symbol,
                                    buffers::BlockBuffers{T}) where {T,N}
    N >= 2 || throw(ArgumentError("blocks of lines need at least two dimensions"))
    num_ghost = eqs[dim] - 1
    if num_ghost == 0
        return nothing  # :a0 and :a1 need no ghost points
    end
    n = size(c, dim) - 2 * num_ghost

    # the weights of the difference that the :detect test takes
    order = GHOST_WIDTHS[kernel].narrow
    weights = [(-1)^d * binomial(order, d) for d in 0:order]

    # the lines of a block follow each other along the first axis, or along the second one
    # where the lines themselves run along the first
    block_dim = dim == 1 ? 2 : 1
    steps = strides(c)
    # the lines to fill: ghost points included in the dimensions before dim, left out in
    # those after it
    line_ranges = ntuple(
        d -> d < dim ? (1:size(c, d)) : (eqs[d]:(size(c, d) - eqs[d] + 1)), Val(N))
    block_range = line_ranges[block_dim]
    other_lines = CartesianIndices(ntuple(
        d -> d == dim || d == block_dim ? (1:1) : line_ranges[d], Val(N)))

    for right in (false, true)
        matrix, tested = _blocked_side_rule(bc[right ? 2 : 1], kernel, n)
        size(matrix, 2) <= n ||
            throw(ArgumentError("boundary condition needs $(size(matrix, 2)) values " *
                                "along the line, got $n"))
        # how many values of every line are read
        depth = tested ? min(n, _detect_depth(kernel, eqs[dim])) : size(matrix, 2)
        # index along dim of the boundary value, and the step from it into the data
        boundary = right ? num_ghost + n : num_ghost + 1
        inward = right ? -steps[dim] : steps[dim]

        for index in other_lines
            # linear index of the boundary value of the line at index 1 along block_dim
            origin = 1 + (boundary - 1) * steps[dim]
            for d in 1:N
                origin += (index[d] - 1) * steps[d]
            end

            for first_line in first(block_range):BLOCK_LINES:last(block_range)
                num_lines = min(BLOCK_LINES, last(block_range) - first_line + 1)
                line_step = steps[block_dim]
                start = origin + (first_line - 1) * line_step
                _load_block!(buffers, c, start, line_step, inward, num_lines, depth)

                num_rejected = 0
                if tested
                    num_rejected = _detect_block!(buffers, num_lines, depth, right, weights)
                end

                if num_rejected == num_lines
                    _fill_block!(buffers, c, start, line_step, inward, num_lines,
                                 LINEAR_GHOST_MATRIX, num_ghost)
                else
                    _fill_block!(buffers, c, start, line_step, inward, num_lines, matrix,
                                 num_ghost)
                    # the rejected lines of a mixed block are filled again, linearly
                    if num_rejected > 0
                        for i in 1:num_lines
                            if buffers.rejected[i]
                                _fill_line!(c, start + (i - 1) * line_step, inward,
                                            LINEAR_GHOST_MATRIX, num_ghost)
                            end
                        end
                    end
                end
            end
        end
    end
    return nothing
end