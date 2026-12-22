# Data whose elements have components: static vectors and matrices (`StaticArray`). Every
# component is built on its own by the scalar code and the results are joined, so an
# interpolant of such data equals its components interpolated separately, ghost values
# included.

"""
    _component_type(::Type{E})

The scalar type of data of element type `E`: `E` itself for numbers, the type of the
components for static arrays (`Float64` for `SVector{3,Float64}`). Every other element type
is rejected with an `ArgumentError`: this is where the constructors check what kind of data
they are given.
"""
_component_type(::Type{E}) where {E<:Number} = E
_component_type(::Type{E}) where {E<:StaticArray} = eltype(E)
function _component_type(::Type{E}) where {E}
    throw(ArgumentError("values of element type $E are not supported: the elements must " *
                        "be numbers, or static arrays of numbers (SVector or SMatrix " *
                        "from StaticArrays.jl)."))
end

"""
    _coordinate_type(::Type{E})

The scalar type of the coordinates that belongs to data of element type `E`: the scalar type
of the data (see `_component_type`), and for integer data the floating-point type they are
converted to (see `_float_data`).
"""
function _coordinate_type(::Type{E}) where {E}
    C = _component_type(E)
    if C <: Integer
        return float(C)
    end
    return C
end

"""
    _float_data(vs::AbstractArray)

Integer data converted to floating point, as by `float`: `Float64` for the machine integers
and `Bool`, `BigFloat` for `BigInt`. For data with components every component is converted.
"""
_float_data(vs::AbstractArray{<:Number}) = float.(vs)
_float_data(vs::AbstractArray{<:StaticArray}) = map(v -> float.(v), vs)

"""
    _split_component(vs::AbstractArray, m::Int)

Component `m` of every element of `vs`, as a scalar array of the same size.
"""
_split_component(vs::AbstractArray, m::Int) = map(v -> v[m], vs)

"""
    _join_components(::Type{E}, parts::NTuple{M,AbstractArray{T,N}})

The array whose element `i` is the `E` with components `parts[1][i], ..., parts[M][i]`: the
inverse of `_split_component` over all components. Where the components have another type
than those of `E`, as floating-point results from integer data have, the elements are the
static arrays of the same size with components of type `T`.
"""
function _join_components(::Type{E},
                          parts::NTuple{M,AbstractArray{T,N}}) where {E,M,T,N}
    if eltype(E) !== T
        return _join_components(similar_type(E, T), parts)
    end
    joined = Array{E,N}(undef, size(parts[1]))
    @inbounds for i in eachindex(joined)
        # the components of element i, one from each scalar array
        joined[i] = E(ntuple(m -> parts[m][i], Val(M)))
    end
    return joined
end

# Eager ghosts for data with components: the extended knots, and the coefficients of every
# component from the scalar `create_convolutional_coefs`, joined into one array. Each
# component decides its own boundary rule under `:detect`.
function _build_eager_coefs(knots::NTuple{N,AbstractVector}, vs::AbstractArray{E,N},
                            eqs, bc, kernel, h, ::Val{UG};
                            periods::NTuple{N,Int}=ntuple(d -> size(vs, d) - 1, N)
                            ) where {N,E<:StaticArray,UG}
    knots_new = expand_knots(knots, ntuple(d -> eqs[d] - 1, N))
    parts = ntuple(m -> create_convolutional_coefs(_split_component(vs, m), h, eqs, bc,
                                                   kernel, Val(UG); periods),
                   Val(length(E)))
    return _join_components(E, parts), knots_new
end

# Nonuniform ghosts of the b kernels for data with components: the coefficients of every
# component from the scalar method, joined into one array
function create_nonuniform_b_coefs_perdim(vs::AbstractArray{E,N},
                                          knots::NTuple{N,AbstractVector},
                                          degrees::NTuple{N,Symbol}
                                          ) where {E<:StaticArray,N}
    parts = ntuple(m -> create_nonuniform_b_coefs_perdim(_split_component(vs, m), knots,
                                                         degrees),
                   Val(length(E)))
    return _join_components(E, parts)
end

# Nonuniform ghosts of the :n3 kernel for data with components: the coefficients of every
# component from the scalar method, joined into one array, and the extended knots, which
# are the same for every component
function create_nonuniform_coefs(vs::AbstractArray{E,N}, knots::NTuple{N,AbstractVector};
                                 degree::Symbol=:n3) where {E<:StaticArray,N}
    # (coefficients, extended knots) of every component
    built = ntuple(m -> create_nonuniform_coefs(_split_component(vs, m), knots; degree),
                   Val(length(E)))
    parts = ntuple(m -> built[m][1], Val(length(E)))
    return _join_components(E, parts), built[1][2]
end

# Antiderivative region tails of coefficients with components: the tails of every component
# from the scalar method, joined array by array. The regions and the moments per region
# depend only on the kernels and orders, so they are the same for every component.
function _build_region_tails(coefs::AbstractArray{E,N}, kernels::NTuple{N,Symbol},
                             orders::NTuple{N,Int},
                             eqs::NTuple{N,Int}) where {E<:StaticArray,N}
    # the tails of every component: per region, one array per moment
    built = ntuple(m -> _build_region_tails(_split_component(coefs, m), kernels, orders,
                                            eqs),
                   Val(length(E)))
    tails = Vector{Vector{Array{E,N}}}(undef, length(built[1]))
    for mask in eachindex(tails)
        tails[mask] = Array{E,N}[]
        for lin in eachindex(built[1][mask])
            # moment `lin` of region `mask`, one array from each component
            parts = ntuple(m -> built[m][mask][lin], Val(length(E)))
            push!(tails[mask], _join_components(E, parts))
        end
    end
    return tails
end

"""
    ComponentView(parent::AbstractArray, component::Int)

Read-only view of one component of an array whose elements have components: element `i` is
`parent[i][component]`. Nothing is copied.
"""
struct ComponentView{T,N,A<:AbstractArray} <: AbstractArray{T,N}
    parent::A
    component::Int
end

function ComponentView(parent::AbstractArray{E,N}, component::Int) where {E,N}
    return ComponentView{eltype(E),N,typeof(parent)}(parent, component)
end

Base.size(v::ComponentView) = size(v.parent)

Base.IndexStyle(::Type{<:ComponentView}) = IndexLinear()

Base.@propagate_inbounds function Base.getindex(v::ComponentView, i::Int)
    return v.parent[i][v.component]
end

# Stencil sum of a lazy interpolant of data with components, in a boundary cell. The scalar
# patch of `_lazy_fill_patch` is filled and contracted once per component, so every
# component gets the ghost values, and the :detect decisions, of its own scalar interpolant.
function _lazy_patch_sum(itp::ConvolutionInterpolation{T,N,NI,TCoefs},
                         pos::NTuple{N,Int},
                         w) where {T,N,NI,E<:StaticArray,TCoefs<:AbstractArray{E,N}}
    eqs = itp.eqs                                         # stencil half-width per axis
    len = ntuple(d -> 2eqs[d], Val(N))                    # stencil length per axis
    parts = ntuple(Val(length(E))) do m
        # the patch of component m. It lives in the task's scratch vector, so it is
        # contracted here, before the patch of the next component overwrites it
        buf, lo, stride = _lazy_fill_patch(itp, pos, ComponentView(itp.coefs, m))
        # patch position of the first stencil entry
        base = 1 + sum(ntuple(d -> (pos[d] - eqs[d] + 1 - lo[d]) * stride[d], Val(N)))
        _patch_contract(buf, w, base, stride, len)
    end
    return E(parts)
end

# Gaussian smoothing of data with components: every component smoothed by the scalar
# method, joined into one array
function convolution_smooth(knots::NTuple{N,AbstractVector}, values::AbstractArray{E,N},
                            B) where {N,E<:StaticArray}
    parts = ntuple(m -> convolution_smooth(knots, _split_component(values, m), B),
                   Val(length(E)))
    return _join_components(E, parts)
end

# The same for knots given as a single vector in 1D
function convolution_smooth(knots::AbstractVector, values::AbstractArray{E,1},
                            B) where {E<:StaticArray}
    return convolution_smooth((knots,), values, B)
end

# Resampling of data with components: every component resampled by the scalar method,
# joined into one array
function convolution_resample_internal(knots_in::NTuple{N,AbstractVector},
                                       knots_out::NTuple{N,AbstractVector},
                                       values::AbstractArray{E,N},
                                       kernels::NTuple{N,Symbol},
                                       derivatives::NTuple{N,Int},
                                       bcs::NTuple{N,Tuple{Symbol,Symbol}}
                                       ) where {N,E<:StaticArray}
    parts = ntuple(m -> convolution_resample_internal(knots_in, knots_out,
                                                      _split_component(values, m),
                                                      kernels, derivatives, bcs),
                   Val(length(E)))
    return _join_components(E, parts)
end