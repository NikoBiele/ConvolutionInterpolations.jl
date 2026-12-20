# Scattered data whose values have components: static vectors and matrices. Every component
# is one data vector at the same points. The solvers of mode = :exact take all of them at
# once and share the factorization, which depends on the points alone, and the fitted
# grids are joined into one array of the element type of the data.

"""
    _scattered_data_vectors(::Type{Fs}, values::AbstractVector)

The data vectors of the fit, in the type `Fs` of the solve: the values themselves for
numbers, one vector per component for static arrays.
"""
function _scattered_data_vectors(::Type{Fs},
                                 values::AbstractVector{<:Number}) where {Fs}
    return [Fs.(values)]
end
function _scattered_data_vectors(::Type{Fs},
                                 values::AbstractVector{E}) where {Fs,E<:StaticArray}
    return [Fs[v[m] for v in values] for m in 1:length(E)]
end

"""
    _scattered_grid_values(::Type{E}, ::Type{F}, cs, n_int)

The fitted grid of size `n_int` from the solutions `cs` of the solvers, one per data
vector, for data of element type `E` and a result in the scalar type `F`: an array of `F`
for numbers, and for static arrays an array of that static array type with components of
type `F`, whose component `m` is the grid of data vector `m`.
"""
function _scattered_grid_values(::Type{E}, ::Type{F}, cs::Vector{Vector{Fs}},
                                n_int::NTuple{D,Int}) where {E<:Number,F,Fs,D}
    if F === Fs
        return reshape(cs[1], n_int)
    end
    return F.(reshape(cs[1], n_int))
end
function _scattered_grid_values(::Type{E}, ::Type{F}, cs::Vector{Vector{Fs}},
                                n_int::NTuple{D,Int}) where {E<:StaticArray,F,Fs,D}
    parts = ntuple(m -> F.(reshape(cs[m], n_int)), length(E))
    return _join_components(similar_type(E, F), parts)
end

"""
    _scattered_has_nan(vals::AbstractArray)

Whether a fitted grid holds a `NaN`, in any component for data with components: the mark
of the knots that a fit with `support = :data` left out.
"""
_scattered_has_nan(vals::AbstractArray{<:Number}) = any(isnan, vals)
_scattered_has_nan(vals::AbstractArray{<:StaticArray}) = any(v -> any(isnan, v), vals)