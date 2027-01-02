# The ghost point rules: every ghost value is a weighted sum of the data values nearest to
# the boundary, with weights that extrapolate the polynomial through those values.

"""
    _ghost_matrix(width::Int, num_ghosts::Int)

The weights that extrapolate the polynomial through the `width` data values nearest to the
boundary. Row `j` gives the ghost point `j` steps outside the boundary, and column `i`
belongs to the data value `i - 1` steps inside it.

The weights are the Lagrange polynomials of the points `0, 1, ..., width - 1`, evaluated at
`-j`. On these points they are integers with a closed form in binomials, so they are exact.
"""
function _ghost_matrix(width::Int, num_ghosts::Int)
    matrix = Matrix{Int}(undef, num_ghosts, width)
    for j in 1:num_ghosts, i in 1:width
        magnitude = binomial(j + i - 2, i - 1) * binomial(j + width - 1, width - i)
        # the signs alternate, and the nearest data value has a positive weight
        if isodd(i)
            matrix[j, i] = magnitude
        else
            matrix[j, i] = -magnitude
        end
    end
    return matrix
end

"""
    GHOST_MATRICES

The ghost matrix (`_ghost_matrix`) for every number of data values in use. A matrix that
reads `width` values reproduces polynomials up to degree `width - 1` exactly.

The matrices do not depend on the kernel: a kernel only decides which widths are used
(`GHOST_WIDTHS`) and how many rows, one per ghost point its stencil reaches. Every matrix
has enough rows for the widest kernel.

The weights are stored as `Int`, which is exact. Each is converted to the element type of
the data where a ghost value is computed, so the same matrices serve every precision,
`BigFloat` included.
"""
const GHOST_MATRICES = Dict{Int,Matrix{Int}}(
    width => _ghost_matrix(width, 9) for width in (2, 3, 4, 6, 8, 9, 10, 11, 14, 15))

# The rules of `bc = :linear` and `bc = :quadratic`, the same for every kernel
const LINEAR_GHOST_MATRIX = GHOST_MATRICES[2]
const QUADRATIC_GHOST_MATRIX = GHOST_MATRICES[3]

"""
    GHOST_WIDTHS

How many data values the polynomial ghost rule of each kernel reads, on a uniform grid.

- `narrow`: the rule of `bc = :poly`, wide enough to keep the order of the kernel up to the
  boundary. The scattered fit uses it too, and the test of `bc = :detect` looks at
  differences of this order.
- `wide`: the rule of `bc = :detect` where the data pass the test and the axis has enough
  values. For a kernel of order `n`, more than `n` values make the error of the ghost points
  vanish faster than the error of the kernel itself, so that the error at the boundary
  approaches that of the interior as the grid is refined.

Wider rules amplify noise in the data more.

See also: `get_polynomial_ghost_coeffs`, `detect_ghost_matrix`.
"""
const GHOST_WIDTHS = Dict{Symbol,@NamedTuple{narrow::Int, wide::Int}}(
    :a3  => (narrow = 4, wide = 4),
    :a4  => (narrow = 4, wide = 6),
    :a5  => (narrow = 4, wide = 4),
    :a7  => (narrow = 4, wide = 4),
    :b5  => (narrow = 6, wide = 8),
    :b7  => (narrow = 8, wide = 9),
    :b9  => (narrow = 8, wide = 9),
    :b11 => (narrow = 8, wide = 9),
    :b13 => (narrow = 8, wide = 9),
    :c7  => (narrow = 8, wide = 9),
    :c9  => (narrow = 10, wide = 11),
    :c13 => (narrow = 14, wide = 15))

# The matrix of `bc = :poly` for every kernel that has one
const POLYNOMIAL_GHOST_COEFFS = Dict{Symbol,Matrix{Int}}(
    kernel => GHOST_MATRICES[widths.narrow] for (kernel, widths) in GHOST_WIDTHS)

"""
    get_polynomial_ghost_coeffs(kernel_bc::Symbol, kernel_type::Symbol)

The ghost matrix of a boundary condition and kernel: the linear or quadratic rule for
`kernel_bc = :linear` or `:quadratic`, and otherwise the narrow polynomial rule of the
kernel.

See also: `GHOST_WIDTHS`, `detect_ghost_matrix`.
"""
function get_polynomial_ghost_coeffs(kernel_bc::Symbol, kernel_type::Symbol)
    if kernel_bc == :linear
        return LINEAR_GHOST_MATRIX
    elseif kernel_bc == :quadratic
        return QUADRATIC_GHOST_MATRIX
    elseif !haskey(POLYNOMIAL_GHOST_COEFFS, kernel_type)
        available = join(keys(POLYNOMIAL_GHOST_COEFFS), ", ")
        throw(ArgumentError(
            "Unsupported kernel type: $kernel_type. " *
            "Available kernel types: $available."
        ))
    end
    return POLYNOMIAL_GHOST_COEFFS[kernel_type]
end

"""
    detect_ghost_matrix(narrow::Matrix{Int}, wide::Matrix{Int}, n::Int)

The ghost matrix `bc = :detect` applies to data that pass its test, on an axis with `n` data
values: the wide matrix of the kernel where there are enough values for it, and otherwise
the narrow one.

See also: `GHOST_WIDTHS`.
"""
function detect_ghost_matrix(narrow::Matrix{Int}, wide::Matrix{Int}, n::Int)
    if n >= size(wide, 2)
        return wide
    end
    return narrow
end