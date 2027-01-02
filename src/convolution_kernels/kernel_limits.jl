# The highest derivative and integral orders each kernel supports.

# Highest integral order per kernel: m − 1 must not exceed the degree up to which the
# kernel's moments vanish, so that outside the support Kₘ is exactly the integrated step
# (the far field used by the anchoring and the tails). Validated exactly for every kernel up
# to these orders.
const _max_integral_order = Dict(:a0 => 2, :a1 => 2,
                                 :a3 => 4, :a4 => 4, :a5 => 4, :a7 => 4,
                                 :b5 => 6,
                                 :b7 => 8, :b9 => 8, :b11 => 8, :b13 => 8,
                                 :c7 => 8, :c9 => 10, :c13 => 14)

"""
    _max_derivative_order(kernel, nonuniform) -> Int

Highest derivative order a kernel supports on a uniform or a nonuniform grid. As a rule,
derivative `k` of the interpolant converges at order `R + 1 - k`, where `R` is the
polynomial degree the kernel reproduces on that grid, so `k <= R - 1` keeps second-order
convergence.

On a uniform grid the limit is the smaller of `R - 1` and the kernel's continuity order,
which keeps the derivative a continuous function. `:b7` to `:b13` reproduce degree 6, so
`R - 1 = 5` is their limit, while `:b5` reproduces degree 5 and is limited by its
continuity, 3. `:c7`, `:c9` and `:c13` reproduce degrees 7, 9 and 13 and are limited by
their continuity, 4, 5 and 8.

On a nonuniform grid the kernels with closed-form tables, `:n4`, `:n5`, `:n7`, `:n9`, `:c7`,
`:c9` and `:c13`, are limited by the number of continuous derivatives of their interpolant:
1, 2, 3, 4, 4, 5 and 8. For the `c` kernels this is the same as on a uniform grid. `:b5`,
`:b7` and `:b9` have the limits of their forms there. The tables of `:b11` and `:b13` are
computed for each interval on its own, so all their derivatives jump at the knots. The jumps
shrink with the error as the grid is refined, but on coarse grids the highest derivatives
first get worse under refinement. Their limit, `p - 6` for the degree `p`, leaves these out.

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
                                     :b7 => 5, :b9 => 5, :b11 => 5, :b13 => 5,
                                     :c7 => 4, :c9 => 5, :c13 => 8)

const _max_derivative_nonuniform = Dict(:a0 => 0, :a1 => 0,
                                        :n3 => 0, :n4 => 1, :n5 => 2, :n7 => 3, :n9 => 4,
                                        :b5 => 2, :b7 => 3, :b9 => 4, :b11 => 5, :b13 => 7,
                                        :c7 => 4, :c9 => 5, :c13 => 8)