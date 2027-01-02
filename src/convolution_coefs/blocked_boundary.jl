# The ghost points of a uniform grid in two or more dimensions, filled for many
# neighbouring lines at a time. Every step runs across the lines of a block, which lets the
# processor treat several lines with each instruction. On a line of data the rules and the
# arithmetic are those of `apply_boundary_conditions_for_dim!`, which fills a single line.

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
- `worst::Vector{A}`: the largest absolute tested difference of every line
- `quadratic::Vector{A}`, `linear::Vector{A}`: the largest absolute third and second
  difference of every line
- `noise_ratio::Vector{Float32}`, `quadratic_ratio::Vector{Float32}`: the ratios that decide
  between the ghost rules on every line
- `total::Vector{T}`: one ghost value of every line
- `rule::Vector{UInt8}`: the ghost rule of every line

See also: `BlockBuffers(T, depth)`.
"""
struct BlockBuffers{T,A}
    raw::Matrix{T}
    centered::Matrix{T}
    mean::Vector{T}
    lowest::Vector{T}
    highest::Vector{T}
    worst::Vector{A}
    quadratic::Vector{A}
    linear::Vector{A}
    noise_ratio::Vector{Float32}
    quadratic_ratio::Vector{Float32}
    total::Vector{T}
    rule::Vector{UInt8}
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
        Vector{A}(undef, BLOCK_LINES),
        Vector{A}(undef, BLOCK_LINES),
        Vector{A}(undef, BLOCK_LINES),
        Vector{Float32}(undef, BLOCK_LINES),
        Vector{Float32}(undef, BLOCK_LINES),
        Vector{T}(undef, BLOCK_LINES),
        Vector{UInt8}(undef, BLOCK_LINES))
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

# The tested difference of line `i` over the run of values that starts `skipped` steps
# inside the boundary, written out for the number of weights, which keeps it in registers
@generated function _block_difference(weights::NTuple{K,A}, centered::Matrix, i::Int,
                                      skipped::Int) where {K,A}
    sum = :(weights[1] * A(centered[i, skipped+$K]))
    for d in 2:K
        sum = :(muladd(weights[$d], A(centered[i, skipped+$(K + 1 - d)]), $sum))
    end
    return quote
        $(Expr(:meta, :inline))
        return @inbounds $sum
    end
end

"""
    _judge_block!(buffers::BlockBuffers, test::DetectTest, weights::NTuple, num_lines::Int,
                  depth::Int, right::Bool)

The two ratios that decide between the ghost rules, for every line of a block, as
`_line_ratios` forms them for one line. Stores them in `buffers.noise_ratio` and
`buffers.quadratic_ratio`. `weights` are those of `test` as a tuple.
"""
function _judge_block!(buffers::BlockBuffers{T,A}, test::DetectTest{A},
                       weights::NTuple{K,A}, num_lines::Int, depth::Int,
                       right::Bool) where {T,A,K}
    _center_block!(buffers, num_lines, depth, right)
    (; centered, lowest, highest, worst, quadratic, linear) = buffers
    (; noise_ratio, quadratic_ratio) = buffers
    window = min(depth, K + 2)

    # the range of every line
    @inbounds @simd ivdep for i in 1:num_lines
        lowest[i] = centered[i, 1]
        highest[i] = centered[i, 1]
        worst[i] = zero(A)
        quadratic[i] = zero(A)
        linear[i] = zero(A)
    end
    for j in 2:window
        @inbounds @simd ivdep for i in 1:num_lines
            value = centered[i, j]
            lowest[i] = ifelse(value < lowest[i], value, lowest[i])
            highest[i] = ifelse(value > highest[i], value, highest[i])
        end
    end

    # the largest tested difference, over the runs that fit in the window
    for skipped in 0:(window - K)
        @inbounds @simd ivdep for i in 1:num_lines
            difference = abs(_block_difference(weights, centered, i, skipped))
            worst[i] = ifelse(difference > worst[i], difference, worst[i])
        end
    end

    # the largest second and third differences
    for j in 1:min(3, depth - 3)
        @inbounds @simd ivdep for i in 1:num_lines
            b = A(centered[i, j+1])
            c = A(centered[i, j+2])
            here = A(centered[i, j]) - 2 * b + c
            inside = b - 2 * c + A(centered[i, j+3])
            second = abs(here)
            third = abs(here - inside)
            linear[i] = ifelse(second > linear[i], second, linear[i])
            quadratic[i] = ifelse(third > quadratic[i], third, quadratic[i])
        end
    end

    # the second term of the tolerance allows for the rounding of the data themselves
    @inbounds @simd ivdep for i in 1:num_lines
        largest = max(abs(lowest[i]), abs(highest[i]))
        tolerance = A(highest[i] - lowest[i]) + test.growth * A(largest)
        noise = ifelse(worst[i] > tolerance, A(Inf), worst[i] * test.noise_factor)
        ratios = _rule_ratios(noise, quadratic[i], linear[i])
        noise_ratio[i] = ratios[1]
        quadratic_ratio[i] = ratios[2]
    end
    return nothing
end

# The compensated dot product of `_compensated_row_dot` for line `i` of a block, with the
# same operations in the same order, written out for the number of weights, which keeps the
# sums in registers
@generated function _block_row_dot(weights::NTuple{K,T}, raw::Matrix{T}, i::Int) where {K,T}
    steps = [quote
                 # the product and the new sum, each with its exact rounding error
                 product, product_error = _two_prod(weights[$j], raw[i, $j])
                 total, sum_error = _two_sum(total, product)
                 carry += product_error + sum_error
             end for j in 1:K]
    return quote
        $(Expr(:meta, :inline))
        total = zero(T)
        carry = zero(T)
        @inbounds begin
            $(steps...)
        end
        return total + carry
    end
end

# Fill the ghost points of the lines of a block with one ghost matrix, from the values in
# `buffers.raw`. With `only` a rule, the lines with another rule in `buffers.rule` keep the
# ghost values they have.
function _fill_block!(buffers::BlockBuffers, c::Array, start::Int, line_step::Int,
                      inward::Int, num_lines::Int, matrix::Matrix{Int}, num_ghost::Int,
                      only::UInt8=ALL_RULES)
    # one compiled loop for every width in use, chosen without a dynamic dispatch
    fill_width!(width) = _fill_block!(buffers, c, start, line_step, inward, num_lines,
                                      matrix, num_ghost, only, width)
    width = size(matrix, 2)
    if width == 2
        return fill_width!(Val(2))
    elseif width == 3
        return fill_width!(Val(3))
    elseif width == 4
        return fill_width!(Val(4))
    elseif width == 6
        return fill_width!(Val(6))
    elseif width == 8
        return fill_width!(Val(8))
    elseif width == 9
        return fill_width!(Val(9))
    elseif width == 10
        return fill_width!(Val(10))
    elseif width == 11
        return fill_width!(Val(11))
    elseif width == 14
        return fill_width!(Val(14))
    elseif width == 15
        return fill_width!(Val(15))
    end
    throw(ArgumentError("no ghost rule reads $width values"))
end
function _fill_block!(buffers::BlockBuffers{T}, c::Array{T}, start::Int, line_step::Int,
                      inward::Int, num_lines::Int, matrix::Matrix{Int}, num_ghost::Int,
                      only::UInt8, ::Val{K}) where {T,K}
    (; raw, total, rule) = buffers
    for g in 1:num_ghost
        weights = ntuple(j -> T(@inbounds matrix[g, j]), Val(K))
        # ghost point g lies g steps outside the boundary value
        first_ghost = start - g * inward
        if only == ALL_RULES && line_step == 1
            @inbounds @simd ivdep for i in 1:num_lines
                c[first_ghost+i-1] = _block_row_dot(weights, raw, i)
            end
            continue
        end
        @inbounds @simd ivdep for i in 1:num_lines
            total[i] = _block_row_dot(weights, raw, i)
        end
        @inbounds for i in 1:num_lines
            if only == ALL_RULES || rule[i] == only
                c[first_ghost+(i-1)*line_step] = total[i]
            end
        end
    end
    return nothing
end

# Fill the ghost points of a block whose lines have the ghost rules in `buffers.rule`
function _fill_chosen_block!(buffers::BlockBuffers{T}, c::Array{T}, start::Int,
                             line_step::Int, inward::Int, num_lines::Int,
                             polynomial::Matrix{Int}, num_ghost::Int) where {T}
    rule = buffers.rule
    lowest = rule[1]
    highest = rule[1]
    @inbounds @simd for i in 1:num_lines
        lowest = min(lowest, rule[i])
        highest = max(highest, rule[i])
    end
    if lowest == highest
        _fill_block!(buffers, c, start, line_step, inward, num_lines,
                     _rule_matrix(lowest, polynomial), num_ghost)
        return nothing
    end
    for chosen in lowest:highest
        _fill_block!(buffers, c, start, line_step, inward, num_lines,
                     _rule_matrix(chosen, polynomial), num_ghost, chosen)
    end
    return nothing
end

"""
    LineRatios{N}

The ratios that decide between the ghost rules, for the lines of data along one dimension.
`fill_ghost_points_blocked!` keeps them to choose the rule of the lines through ghost
points.

The arrays have length 1 along the dimension of the lines. Along a dimension with ghost
points that was filled before, the data values have the indices 2 to `n + 1`, and the
indices 1 and `n + 2` stand for all ghost points on the left and on the right: they are
extrapolated from the same data, so they are judged alike.
"""
struct LineRatios{N}
    noise::Array{Float32,N}
    quadratic::Array{Float32,N}
end

function LineRatios(sizes::NTuple{N,Int}) where {N}
    return LineRatios(Array{Float32}(undef, sizes), Array{Float32}(undef, sizes))
end

# Store at the ghost indices of dimension `dim` the largest ratios of the data lines that
# its ghost points are extrapolated from: the `left` lines nearest to the left boundary and
# the `right` lines nearest to the right one.
function _spread_ratios!(ratios::LineRatios, dim::Int, left::Int, right::Int)
    for array in (ratios.noise, ratios.quadratic)
        before = prod(d -> size(array, d), 1:dim-1; init = 1)
        len = size(array, dim)
        after = div(length(array), before * len)
        for k in 1:after
            offset = (k - 1) * before * len
            _largest_slice!(array, offset, before, 1, 2:left+1)
            _largest_slice!(array, offset, before, len, len-right:len-1)
        end
    end
    return nothing
end

# Set slice `target` of `num` neighbouring entries to the largest entries of the `sources`
function _largest_slice!(array::Array{Float32}, offset::Int, num::Int, target::Int,
                         sources::UnitRange{Int})
    first_target = offset + (target - 1) * num
    copyto!(array, first_target + 1, array, offset + (first(sources) - 1) * num + 1, num)
    for j in first(sources)+1:last(sources)
        first_source = offset + (j - 1) * num
        @inbounds @simd ivdep for i in 1:num
            value = array[first_source+i]
            largest = array[first_target+i]
            array[first_target+i] = ifelse(value > largest, value, largest)
        end
    end
    return nothing
end

# How many data values the ghost points of one side of an axis are extrapolated from, and
# how much that can amplify noise
function _ghost_reach(bc::Symbol, kernel::Symbol, n::Int)
    matrix, _ = _blocked_side_rule(bc, kernel, n)
    reach = size(matrix, 2)
    if reach <= 3
        return reach, 1.0
    end
    return reach, GHOST_AMPLIFICATION[kernel]
end

"""
    fill_ghost_points_blocked!(c::Array{T,N}, dim::Int, eqs::NTuple{N,Int},
                               bc::NTuple{N,Tuple{Symbol,Symbol}},
                               kernels::NTuple{N,Symbol}, buffers::BlockBuffers{T}) where
                               {T,N}

Fill the ghost points of dimension `dim` on both sides, for a uniform grid in two or more
dimensions.

# Arguments
- `c::Array{T,N}`: Coefficient array to modify; the data values along each line are read
  from it
- `dim::Int`: Dimension whose ghost points are filled
- `eqs::NTuple{N,Int}`: Number of equations of every dimension (dimension `d` has
  `eqs[d] - 1` ghost points per side)
- `bc::NTuple{N,Tuple{Symbol,Symbol}}`: The left and right rule of every dimension; that of
  `dim` is `:detect`, `:poly`, `:linear` or `:quadratic` on each side
- `kernels::NTuple{N,Symbol}`: Kernel of every dimension
- `buffers::BlockBuffers{T}`: Scratch arrays, deep enough for `_detect_depth` values

# Details
`:detect` chooses the rule of every line of data on its own (see `_choose_rule`). A line
through the ghost points of the dimensions before `dim` takes the largest ratios of the data
lines that it is extrapolated from, with the noise amplified once more for each of these
dimensions. A periodic dimension has copies of the data as ghost points, so its lines count
as lines of data.

The dimensions must be filled in order, from 1 to `N`. A pass includes the lines through
the ghost points of the dimensions before `dim`, so that edges and corners are extrapolated
from ghost values. It leaves out the lines through those of the dimensions after `dim`: the
passes of these dimensions fill every point of such lines.

See also: `BlockBuffers`, `LineRatios`, `create_convolutional_coefs`.
"""
function fill_ghost_points_blocked!(c::Array{T,N}, dim::Int, eqs::NTuple{N,Int},
                                    bc::NTuple{N,Tuple{Symbol,Symbol}},
                                    kernels::NTuple{N,Symbol},
                                    buffers::BlockBuffers{T}) where {T,N}
    N >= 2 || throw(ArgumentError("blocks of lines need at least two dimensions"))
    num_ghost = eqs[dim] - 1
    if num_ghost == 0
        return nothing  # :a0 and :a1 need no ghost points
    end
    kernel = kernels[dim]
    n = ntuple(d -> size(c, d) - 2 * (eqs[d] - 1), Val(N))       # data values
    # the dimensions whose ghost points are extrapolated before this pass
    extrapolated = ntuple(
        d -> d < dim && eqs[d] > 1 && bc[d] != (:periodic, :periodic), Val(N))

    # the lines follow each other in memory along the first axis, or along the second one
    # where the lines themselves run along the first
    block_dim = dim == 1 ? 2 : 1
    # the lines to fill: ghost points included in the dimensions before dim, left out in
    # those after it
    all_lines = ntuple(
        d -> d < dim ? (1:size(c, d)) : (eqs[d]:(eqs[d] + n[d] - 1)), Val(N))
    # the lines of data among them
    data_lines = ntuple(
        d -> extrapolated[d] ? (eqs[d]:(eqs[d] + n[d] - 1)) : all_lines[d], Val(N))

    corners = any(extrapolated)
    # the judgement of every line of data, kept for the lines through ghost points
    ratios = LineRatios(ntuple(Val(N)) do d
        if d == dim || !corners
            1
        elseif extrapolated[d]
            n[d] + 2
        else
            length(all_lines[d])
        end
    end)
    for right in (false, true)
        matrix, tested = _blocked_side_rule(bc[dim][right ? 2 : 1], kernel, n[dim])
        side = _BlockSide(c, dim, block_dim, num_ghost, n[dim], right)
        if !tested
            _fill_lines!(buffers, c, side, all_lines, matrix, num_ghost)
            continue
        end
        test = DetectTest(kernel, T)
        depth = min(n[dim], _detect_depth(kernel, eqs[dim]))
        # the weights as a tuple, for a loop compiled for their number
        _fill_data_lines!(buffers, c, side, data_lines, extrapolated, test,
                          Tuple(test.weights), matrix, num_ghost, depth, corners, ratios)
        if corners
            amplification = ntuple(Val(N)) do d
                if extrapolated[d]
                    reaches = _ghost_reach.(bc[d], kernels[d], n[d])
                    _spread_ratios!(ratios, d, reaches[1][1], reaches[2][1])
                    (Float32(reaches[1][2]), Float32(reaches[2][2]))
                else
                    (1.0f0, 1.0f0)
                end
            end
            _fill_corner_lines!(buffers, c, side, all_lines, data_lines, extrapolated,
                                amplification, matrix, num_ghost, ratios)
        end
    end
    return nothing
end

# One side of the array: where its lines start and how they lie in memory
struct _BlockSide{N}
    dim::Int                 # the dimension along the lines
    block_dim::Int           # the dimension along which neighbouring lines follow
    strides::NTuple{N,Int}   # the steps in memory along every dimension
    first_value::Int         # the linear index of the boundary value of the line at index 1
    inward::Int              # the step in memory to the next value inside on a line
    right::Bool
end

function _BlockSide(c::Array{T,N}, dim::Int, block_dim::Int, num_ghost::Int, n::Int,
                    right::Bool) where {T,N}
    steps = strides(c)
    boundary = right ? num_ghost + n : num_ghost + 1
    inward = right ? -steps[dim] : steps[dim]
    return _BlockSide{N}(dim, block_dim, steps, 1 + (boundary - 1) * steps[dim], inward,
                         right)
end

# The positions of the lines along all dimensions but that of the lines and of the block
function _line_groups(side::_BlockSide{N}, ranges::NTuple{N,UnitRange{Int}}) where {N}
    return CartesianIndices(ntuple(
        d -> d == side.dim || d == side.block_dim ? (1:1) : ranges[d], Val(N)))
end

# The linear index of the boundary value of the first line of a group
@inline function _group_start(side::_BlockSide{N}, index::CartesianIndex{N}) where {N}
    start = side.first_value
    for d in 1:N
        start += (index[d] - 1) * side.strides[d]
    end
    return start
end

# Fill the ghost points of lines that all take the same rule
function _fill_lines!(buffers::BlockBuffers{T}, c::Array{T,N}, side::_BlockSide{N},
                      ranges::NTuple{N,UnitRange{Int}}, matrix::Matrix{Int},
                      num_ghost::Int) where {T,N}
    run = ranges[side.block_dim]
    line_step = side.strides[side.block_dim]
    for index in _line_groups(side, ranges)
        origin = _group_start(side, index)
        for first_line in first(run):BLOCK_LINES:last(run)
            num_lines = min(BLOCK_LINES, last(run) - first_line + 1)
            start = origin + (first_line - 1) * line_step
            _load_block!(buffers, c, start, line_step, side.inward, num_lines,
                         size(matrix, 2))
            _fill_block!(buffers, c, start, line_step, side.inward, num_lines, matrix,
                         num_ghost)
        end
    end
    return nothing
end

# The linear index in the arrays of `LineRatios` of the first line of a group, where the
# lines have the indices `index` in the coefficient array and start at the first of `ranges`
@inline function _ratio_start(ratios::LineRatios{N}, side::_BlockSide{N},
                                 index::CartesianIndex{N},
                                 data::NTuple{N,UnitRange{Int}},
                                 extrapolated::NTuple{N,Bool}) where {N}
    sizes = size(ratios.noise)
    position = 1
    step = 1
    for d in 1:N
        if d != side.dim && d != side.block_dim
            position += step * (_ratio_index(index[d], data[d], extrapolated[d]) - 1)
        end
        step *= sizes[d]
    end
    return position
end

# The index along one dimension of `LineRatios`
@inline function _ratio_index(i::Int, data::UnitRange{Int}, extrapolated::Bool)
    if extrapolated
        return clamp(i - first(data) + 2, 1, length(data) + 2)
    end
    return i - first(data) + 1
end

# Choose the rule of every line of data from its own values, and fill its ghost points
function _fill_data_lines!(buffers::BlockBuffers{T}, c::Array{T,N}, side::_BlockSide{N},
                           data::NTuple{N,UnitRange{Int}}, extrapolated::NTuple{N,Bool},
                           test::DetectTest{A}, int_weights::NTuple{K,Int},
                           matrix::Matrix{Int}, num_ghost::Int,
                           depth::Int, keep::Bool, ratios::LineRatios) where {T,N,A,K}
    (; noise_ratio, quadratic_ratio, rule) = buffers
    weights = A.(int_weights)
    run = data[side.block_dim]
    line_step = side.strides[side.block_dim]
    for index in _line_groups(side, data)
        origin = _group_start(side, index)
        # where the ratios are kept, the run lies along their first dimension
        stored = 0
        if keep
            stored = _ratio_start(ratios, side, index, data, extrapolated) - 1 +
                     _ratio_index(first(run), run, extrapolated[side.block_dim]) - 1
        end
        for first_line in first(run):BLOCK_LINES:last(run)
            num_lines = min(BLOCK_LINES, last(run) - first_line + 1)
            start = origin + (first_line - 1) * line_step
            _load_block!(buffers, c, start, line_step, side.inward, num_lines, depth)
            _judge_block!(buffers, test, weights, num_lines, depth, side.right)
            @inbounds @simd for i in 1:num_lines
                rule[i] = _choose_rule(noise_ratio[i], quadratic_ratio[i])
            end
            if keep
                offset = stored + first_line - first(run)
                @inbounds @simd for i in 1:num_lines
                    ratios.noise[offset+i] = noise_ratio[i]
                    ratios.quadratic[offset+i] = quadratic_ratio[i]
                end
            end
            _fill_chosen_block!(buffers, c, start, line_step, side.inward, num_lines,
                                matrix, num_ghost)
        end
    end
    return nothing
end

# Choose the rule of every line through extrapolated ghost points from the ratios of the
# data lines, and fill its ghost points. The lines follow each other along the first axis.
function _fill_corner_lines!(buffers::BlockBuffers{T}, c::Array{T,N}, side::_BlockSide{N},
                             all_lines::NTuple{N,UnitRange{Int}},
                             data::NTuple{N,UnitRange{Int}}, extrapolated::NTuple{N,Bool},
                             amplification::NTuple{N,Tuple{Float32,Float32}},
                             matrix::Matrix{Int}, num_ghost::Int,
                             ratios::LineRatios{N}) where {T,N}
    run = all_lines[1]
    inner = data[1]
    rules = Vector{UInt8}(undef, length(run))         # the rule of every line of a run
    for index in _line_groups(side, all_lines)
        # the noise is amplified in every dimension in which the lines lie outside the data
        amplified = 1.0f0
        outside = false
        for d in 2:N
            if extrapolated[d] && index[d] < first(data[d])
                amplified *= amplification[d][1]
                outside = true
            elseif extrapolated[d] && index[d] > last(data[d])
                amplified *= amplification[d][2]
                outside = true
            end
        end
        if !outside && !extrapolated[1]
            continue                                  # a run of data lines, filled already
        end

        origin = _group_start(side, index)
        stored = _ratio_start(ratios, side, index, data, extrapolated) - 1
        _choose_run_rules!(rules, ratios, stored, amplified, amplification[1],
                           length(inner), first(inner) - 1)
        if outside
            _fill_run!(buffers, c, origin, side.inward, run, rules, matrix, num_ghost)
        else
            # the lines of data between the two ends are filled already
            _fill_run!(buffers, c, origin, side.inward, 1:first(inner)-1, rules, matrix,
                       num_ghost)
            _fill_run!(buffers, c, origin, side.inward, last(inner)+1:last(run), rules,
                       matrix, num_ghost)
        end
    end
    return nothing
end

# The rule of every line of a run along the first axis, which has `num_outside` lines
# through ghost points at either end and `num_inner` lines between them. `stored` is the
# position in the ratios before those of the run.
function _choose_run_rules!(rules::Vector{UInt8}, ratios::LineRatios, stored::Int,
                            amplified::Float32, ends::Tuple{Float32,Float32},
                            num_inner::Int, num_outside::Int)
    (; noise, quadratic) = ratios
    first_inner = stored
    if num_outside > 0
        # all lines at an end are judged alike
        left = stored + 1
        right = stored + num_inner + 2
        fill!(view(rules, 1:num_outside),
              _choose_rule(noise[left] * (amplified * ends[1]), quadratic[left]))
        fill!(view(rules, num_outside+num_inner+1:num_inner+2*num_outside),
              _choose_rule(noise[right] * (amplified * ends[2]), quadratic[right]))
        first_inner += 1
    end
    @inbounds @simd ivdep for i in 1:num_inner
        rules[num_outside+i] = _choose_rule(noise[first_inner+i] * amplified,
                                            quadratic[first_inner+i])
    end
    return nothing
end

# Fill the ghost points of neighbouring lines along the first axis, where line `i` takes the
# rule `rules[i]`
function _fill_run!(buffers::BlockBuffers{T}, c::Array{T}, origin::Int, inward::Int,
                    run::UnitRange{Int}, rules::Vector{UInt8}, matrix::Matrix{Int},
                    num_ghost::Int) where {T}
    for first_line in first(run):BLOCK_LINES:last(run)
        num_lines = min(BLOCK_LINES, last(run) - first_line + 1)
        start = origin + first_line - 1
        copyto!(buffers.rule, 1, rules, first_line, num_lines)
        _load_block!(buffers, c, start, 1, inward, num_lines, size(matrix, 2))
        _fill_chosen_block!(buffers, c, start, 1, inward, num_lines, matrix, num_ghost)
    end
    return nothing
end
