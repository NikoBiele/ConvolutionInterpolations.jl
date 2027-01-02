"""
    DEGREE_TO_EQUATIONS

Maps kernel degree symbols to the number of piecewise equations (= support radius).

Keys are kernel symbols (`:a0`, `:a1`, `:a3`, `:a4`, `:a5`, `:a7`, `:b5`, `:b7`, `:b9`,
`:b11`, `:b13`, `:c7`, `:c9`, `:c13`), and `:n3`, `:n4`, `:n5`, `:n7` and `:n9`, the forms
of `:a3`, `:a4`, `:b5`, `:b7` and `:b9` on a nonuniform grid. The `c` kernels keep their
names on every grid. The support range of kernel `:k` is `[-E, E]` where
`E = DEGREE_TO_EQUATIONS[:k]`.

Used internally by `get_equations_for_degree`.
"""
const DEGREE_TO_EQUATIONS = Dict(
    :a0 => 1,
    :a1 => 1,
    :a3 => 2,
    :n3 => 2,
    :a4 => 3,
    :n4 => 3,
    :a5 => 3,
    :a7 => 4,
    :b5 => 5,
    :n5 => 5,
    :b7 => 6,
    :n7 => 5,
    :b9 => 7,
    :n9 => 6,
    :b11 => 8,
    :b13 => 9,
    :c7 => 5,
    :c9 => 6,
    :c13 => 8
)