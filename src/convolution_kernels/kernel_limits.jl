# The highest derivative and integral orders each kernel supports.

# Highest integral order per kernel: m − 1 must not exceed the degree up to which the
# kernel's moments vanish, so that outside the support Kₘ is exactly the integrated step
# (the far field used by the anchoring and the tails). Validated exactly for every kernel up
# to these orders.
const _max_integral_order = Dict(:a0 => 2, :a1 => 2,
                                 :a3 => 4, :a4 => 4, :a5 => 4, :a7 => 4,
                                 :b5 => 6,
                                 :b7 => 8, :b9 => 8, :b11 => 8, :b13 => 8)

"""
    _max_derivative_order(kernel, nonuniform) -> Int

Highest derivative order a kernel supports on a uniform or a nonuniform grid. As a rule,
derivative `k` of the interpolant converges at order `R + 1 - k`, where `R` is the
polynomial degree the kernel reproduces on that grid, so `k <= R - 1` keeps second-order
convergence.

On a uniform grid the limit is the smaller of `R - 1` and the kernel's continuity order,
which keeps the derivative a continuous function. `:b7` to `:b13` reproduce degree 6, so
`R - 1 = 5` is their limit, while `:b5` reproduces degree 5 and is limited by its
continuity, 3.

On a nonuniform grid the `b` kernels reproduce their full degree `p`, and the limit is
`p - 2`, their continuity order on a uniform grid. `:n4` and `:n5`, the forms of `:a4` and
`:b5` there, keep the limits of these kernels. The derivatives up to a limit all converge on
a nonuniform grid, but not all of them are continuous at the knots: the interpolant of `:n4`
is C1 and that of `:n5` is C2, and those of `:b7` to `:b13` have jumps in every derivative
that shrink as the grid is refined.

Rounding in the data is amplified by `h^-k`, which no cap can express: high orders on fine
grids need extended precision.
"""
function _max_derivative_order(kernel::Symbol, nonuniform::Bool)
    if nonuniform
        return _max_derivative_nonuniform[kernel]
    end
    return _max_derivative_uniform[kernel]
end

const _max_derivative_uniform = Dict(:a0 => 0, :a1 => 0,
                                     :a3 => 1, :a4 => 1, :a5 => 1, :a7 => 1,
                                     :b5 => 3,
                                     :b7 => 5, :b9 => 5, :b11 => 5, :b13 => 5)

const _max_derivative_nonuniform = Dict(:a0 => 0, :a1 => 0,
                                        :n3 => 0, :n4 => 1, :n5 => 3,
                                        :b5 => 3, :b7 => 5, :b9 => 7, :b11 => 9, :b13 => 11)