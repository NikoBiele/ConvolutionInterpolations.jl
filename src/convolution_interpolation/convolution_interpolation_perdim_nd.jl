# ==============================================================
# ND — per-dimension kernels and derivative orders
# ==============================================================
function (itp::ConvolutionInterpolation{T,N,0,TCoefs,Axs,KA,HigherDimension{N},K,EQ,KBC,
            DerivativeOrder{DO},Val{false},Val{0}})(x::Vararg{Number,N}) where
            {T<:AbstractFloat,N,E,TCoefs<:AbstractArray{E,N},
            Axs<:NTuple{N,AbstractVector},
            KA<:NTuple{N,Nothing},K<:AbstractMixedConvolutionKernel,
            EQ<:NTuple{N,Int},KBC<:NTuple{N,Tuple{Symbol,Symbol}},
            DO}

    x = T.(x)
    # Grid positions, and τ = diff_right within the cell, from the first knot and the
    # spacing as in the equal-kernel evaluators: indexing a knot range is much slower
    i_floats = ntuple(d -> (x[d] - itp.x0[d]) / itp.h[d] + one(T), N)
    pos_ids = ntuple(d -> clamp(floor(Int, i_floats[d]), itp.eqs[d],
                                length(itp.knots[d]) - itp.eqs[d]), N)
    diff_right = ntuple(d -> one(T) - (i_floats[d] - T(pos_ids[d])), N)

    # Kernel weights per dimension, each with its own kernel and derivative order
    w = _column_weights_per_dim(Val(_kernel_sym(itp.kernel_sym)), Val(DO), diff_right)

    # the stencil, contracted with the coefficients one axis at a time. Stencil entry k of
    # axis d is the coefficient at first_index[d] + k, and the stencil length follows the
    # kernel of the axis
    first_index = ntuple(d -> pos_ids[d] - itp.eqs[d], Val(N))
    len = ntuple(d -> 2 * itp.eqs[d], Val(N))             # stencil length per axis
    result = _stencil_contract(itp.coefs, w, first_index, len)
    return result * _perdim_scale(itp.h, Val(DO))
end