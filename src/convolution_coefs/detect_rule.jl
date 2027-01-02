# The choice of `bc = :detect` between the three ghost rules of a line of data: the
# polynomial rule of the kernel, the quadratic rule and the linear rule. It is defined here
# once. One line at a time it is made by `_line_ratios`, and for a block of lines by
# `_judge_block!`, with the same operations in the same order.
#
# The differences of the data near the boundary give an estimate of the error of each rule:
#   - linear: the second difference, the part of the data that a straight line leaves out
#   - quadratic: the third difference
#   - polynomial: noise in the data. The difference of the order the polynomial rule
#     reproduces is almost free of the signal where the grid resolves it, so its size
#     measures the noise, which the rule amplifies.
# The polynomial rule is used where its estimate is the smallest and the data also pass the
# test that the difference does not exceed their range, which refuses a step or a kink.
#
# In two or more dimensions the lines through the ghost points of another dimension hold
# values that are extrapolated already. Their rounding and noise are amplified, so they say
# little about the data. Such a line is judged instead by the data lines that it is
# extrapolated from, by the least favourable of them.
#
# The polynomial rule needs enough data values for its difference. On a shorter axis the
# choice is between the quadratic and the linear rule, which takes `MIN_DETECT_VALUES`.
#
# The choice needs only two ratios of the estimates, which do not depend on the scale of the
# data, so `Float32` holds them for every element type.

# The ghost rules that `:detect` chooses between
const POLYNOMIAL_RULE = UInt8(1)
const QUADRATIC_RULE = UInt8(2)
const LINEAR_RULE = UInt8(3)
# stands for lines of every rule
const ALL_RULES = UInt8(0)

# The fewest data values for which `:detect` has a choice: a third difference takes four
const MIN_DETECT_VALUES = 4

"""
    GHOST_AMPLIFICATION

How much the polynomial ghost rule of `bc = :detect` can amplify noise in the data, for
every kernel: the largest sum of the absolute weights of the data values in the cell at the
boundary, rounded to three digits. It multiplies for every dimension that is extrapolated.
"""
const GHOST_AMPLIFICATION = Dict{Symbol,Float64}(
    :a3 => 1.67, :a4 => 3.2, :a5 => 1.66, :a7 => 1.65,
    :b5 => 6.96, :b7 => 11.3, :b9 => 11.2, :b11 => 11.1,
    :b13 => 11.1, :c7 => 11.1, :c9 => 29.8, :c13 => 283.0)

# The weights of the difference that `:detect` tests, for every kernel: it has the order of
# the narrow ghost rule, and is zero for every polynomial that this rule reproduces
const DETECT_WEIGHTS = Dict{Symbol,Vector{Int}}(
    kernel => [(-1)^d * binomial(widths.narrow, d) for d in 0:widths.narrow]
    for (kernel, widths) in GHOST_WIDTHS)

# The factor that turns the size of this difference into the estimated error of the
# polynomial rule: the amplification of noise, over the size of the difference for noise of
# size one
const DETECT_NOISE_FACTORS = Dict{Symbol,Float64}(
    kernel => GHOST_AMPLIFICATION[kernel] /
              sqrt(Float64(binomial(2 * widths.narrow, widths.narrow)))
    for (kernel, widths) in GHOST_WIDTHS)

"""
    DetectTest{A}

The constants of the `:detect` choice for one kernel.

# Fields
- `weights::Vector{Int}`: the weights of the tested difference (`DETECT_WEIGHTS`)
- `noise_factor::A`: turns the size of that difference into the estimated error of the
  polynomial rule (`DETECT_NOISE_FACTORS`)
- `growth::A`: the growth of rounding errors in the difference
"""
struct DetectTest{A}
    weights::Vector{Int}
    noise_factor::A
    growth::A
end

function DetectTest(kernel::Symbol, ::Type{T}) where {T}
    A = promote_type(T, Float64)
    weights = DETECT_WEIGHTS[kernel]
    order = length(weights) - 1
    return DetectTest{A}(weights, A(DETECT_NOISE_FACTORS[kernel]),
                         A(eps(T)) * A(1 << min(order, 30)))
end

"""
    _rule_ratios(noise, quadratic, linear)

The two ratios that decide between the ghost rules, from their estimated errors: that of the
polynomial rule over the smaller one of the others, and that of the quadratic rule over the
linear one. Both are zero where all estimates are zero.
"""
@inline function _rule_ratios(noise::A, quadratic::A, linear::A) where {A}
    tiny = floatmin(A)
    return Float32(noise / max(min(quadratic, linear), tiny)),
           Float32(quadratic / max(linear, tiny))
end

"""
    _choose_rule(noise_ratio::Float32, quadratic_ratio::Float32)

The ghost rule with the smallest estimated error, from the ratios of `_rule_ratios`.
"""
@inline function _choose_rule(noise_ratio::Float32, quadratic_ratio::Float32)
    if noise_ratio <= 1
        return POLYNOMIAL_RULE
    elseif quadratic_ratio < 1
        return QUADRATIC_RULE
    else
        return LINEAR_RULE
    end
end

# The ghost matrix of a rule, where `polynomial` is the one of the kernel
@inline function _rule_matrix(rule::UInt8, polynomial::Matrix{Int})
    if rule == POLYNOMIAL_RULE
        return polynomial
    elseif rule == QUADRATIC_RULE
        return QUADRATIC_GHOST_MATRIX
    else
        return LINEAR_GHOST_MATRIX
    end
end

"""
    _candidate_rule(bc::Symbol, kernel::Symbol, n::Int)

Which ghost rule is possible on one side of an axis with `n` data values, before looking at
the data: the ghost matrix of the rule with the highest order, and whether every line still
has to choose between this rule and those of lower order.

Only `:detect` leaves a choice, which `_choose_rule` makes from the data of each line:
- with enough values for the noise estimate of the kernel, between the polynomial, the
  quadratic and the linear rule
- with fewer values, but at least `MIN_DETECT_VALUES`, between the quadratic and the linear
  rule
With fewer values still, every line takes the linear rule.
"""
function _candidate_rule(bc::Symbol, kernel::Symbol, n::Int)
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
        if n < MIN_DETECT_VALUES
            return LINEAR_GHOST_MATRIX, false
        elseif n < width + 1
            # the difference has the order `width`, which takes one value more
            return QUADRATIC_GHOST_MATRIX, true
        end
        wide = GHOST_MATRICES[GHOST_WIDTHS[kernel].wide]
        return detect_ghost_matrix(narrow, wide, n), true
    end
    throw(ArgumentError("Unsupported boundary condition: $(bc)"))
end

"""
    _line_ratios(test::DetectTest, value, depth::Int)

The ratios of `_rule_ratios` for one line. The noise estimate is infinite where the data
fail the range test, and where there are too few of them for the difference. `value(j)` is
the data value `j - 1` steps inside the boundary, minus the mean of the `depth` values that
are read.
"""
@inline function _line_ratios(test::DetectTest{A}, value::F, depth::Int) where {A,F}
    num_weights = length(test.weights)
    window = min(depth, num_weights + 2)
    lowest = highest = value(1)
    for j in 2:window
        lowest = min(lowest, value(j))
        highest = max(highest, value(j))
    end
    largest = max(abs(lowest), abs(highest))

    worst = zero(A)
    if window < num_weights
        worst = A(Inf)
    end
    for skipped in 0:(window - num_weights)
        difference = zero(A)
        @inbounds for d in 1:num_weights
            difference = muladd(A(test.weights[d]), A(value(skipped + num_weights + 1 - d)),
                                difference)
        end
        worst = max(worst, abs(difference))
    end

    linear = zero(A)
    quadratic = zero(A)
    for j in 1:min(3, depth - 3)
        # neighbouring second differences, and their difference
        here = A(value(j)) - 2 * A(value(j + 1)) + A(value(j + 2))
        inside = A(value(j + 1)) - 2 * A(value(j + 2)) + A(value(j + 3))
        linear = max(linear, abs(here))
        quadratic = max(quadratic, abs(here - inside))
    end

    # the second term allows for the rounding of the data themselves
    tolerance = A(highest - lowest) + test.growth * A(largest)
    noise = ifelse(worst > tolerance, A(Inf), worst * test.noise_factor)
    return _rule_ratios(noise, quadratic, linear)
end

# The ghost matrix that `:detect` chooses for one line, from the values nearest to the
# boundary in increasing index order, minus their mean: on the right side the last value is
# the one at the boundary. `polynomial` is the matrix of the polynomial rule.
function _choose_line_matrix(test::DetectTest, values::AbstractVector,
                             polynomial::Matrix{Int}, left::Bool)
    depth = length(values)
    if left
        ratios = _line_ratios(test, j -> values[j], depth)
    else
        ratios = _line_ratios(test, j -> values[depth+1-j], depth)
    end
    return _rule_matrix(_choose_rule(ratios...), polynomial)
end
