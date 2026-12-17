# ==============================================================
# ND — per-dimension kernels and derivative orders
# ==============================================================
function (itp::ConvolutionInterpolation{T,N,0,TCoefs,Axs,KA,HigherDimension{N},K,EQ,KBC,
            DerivativeOrder{DO},Val{false},Val{0}})(x::Vararg{Number,N}) where
            {T<:AbstractFloat,N,TCoefs<:AbstractArray{T,N},
            Axs<:NTuple{N,<:AbstractVector},
            KA<:NTuple{N,<:Nothing},K<:AbstractMixedConvolutionKernel,
            EQ<:NTuple{N,Int},KBC<:NTuple{N,Tuple{Symbol,Symbol}},
            DO}

    x = T.(x)
    # Grid positions, and τ = diff_right within the cell
    pos_ids = ntuple(d -> clamp(floor(Int, (x[d]-itp.knots[d][1])/itp.h[d]+one(T)),
                                itp.eqs[d], length(itp.knots[d])-itp.eqs[d]), N)
    diff_right = ntuple(d -> one(T) - (x[d] - itp.knots[d][pos_ids[d]]) / itp.h[d], N)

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