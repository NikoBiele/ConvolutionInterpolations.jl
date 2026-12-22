"""
    extend_vector(x::AbstractVector{T}, n_extra::Integer) where T

Extend a uniformly spaced knot vector by adding `n_extra` points at each end. Returns a new
vector of length `length(x) + 2*n_extra`.

The added points continue the vector with its mean spacing, which is the spacing the
evaluators use to find the cell of a point. The difference of the first two knots carries
their rounding, which would be multiplied by `n_extra` in the position of the first point.

Used internally by `expand_knots` for boundary condition setup on uniform grids.
"""
function extend_vector(x::AbstractVector{T}, n_extra::Integer) where T
    spacing = (x[end] - x[1]) / (length(x) - 1)

    # Preserve the type T throughout
    start_extension = T[x[1] - i * spacing for i in n_extra:-1:1]
    end_extension = T[x[end] + i * spacing for i in 1:n_extra]

    return vcat(start_extension, x, end_extension)
end

function extend_vector(x::AbstractRange, n_extra::Integer)
    return range(start = first(x) - n_extra * step(x), step = step(x),
                 length = length(x) + 2 * n_extra)
end