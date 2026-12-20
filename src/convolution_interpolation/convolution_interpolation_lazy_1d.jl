"""
(itp::ConvolutionInterpolation{T,1,...})(x::Number)
Evaluate 1D lazy fast convolution interpolation at coordinate x.
Dispatches on kernel type:

:a0 — Nearest neighor, ~4ns
:a1 — Linear interpolation, ~4ns
Higher-order kernels — exact column polynomials (see `_kernel_weights`). Near the
boundaries, ghost values are computed on the fly from the raw data, exactly as eager mode
stores them (see `_lazy_patch_sum`).

O(1) evaluation time, allocation-free, exact to rounding for every derivative order.
Results scaled by (-1/h)^derivative for derivative evaluation.
See also: ConvolutionInterpolation, _kernel_weights.
"""
@inline function (itp::ConvolutionInterpolation{T,1,0,TCoefs,Axs,KA,Val{1},
                    LowerOrderKernel{K},
                    EQ,KBC,DerivativeOrder{DO},Val{true},Val{0}})(x::Vararg{Number,1}) where
                    {T<:AbstractFloat,E,TCoefs<:AbstractArray{E,1},
                    Axs<:Tuple{<:AbstractVector},
                    KA<:Tuple{<:Nothing},K,EQ<:Tuple{Int},
                    KBC<:Tuple{<:Tuple{Symbol,Symbol}},DO}

    x = T.(x)
    # Cell index (1-based) and position within the cell, from the first knot and the
    # spacing as in eager mode: indexing a knot range is much slower
    i_float = (x[1] - itp.x0[1]) / itp.h[1] + one(T)
    i = clamp(floor(Int, i_float), itp.eqs[1], length(itp.knots[1]) - itp.eqs[1])
    x_diff_left = i_float - T(i)
    if K[1] == :a1
        # specialized dispatch for 1d linear kernel
        return @inbounds ((1-x_diff_left) * itp.coefs[i] + x_diff_left * itp.coefs[i+1])
    elseif K[1] == :a0
        # specialized dispatch for 1d nearest neighbor kernel
        if x_diff_left < 0.5
            return itp.coefs[i]
        else
            return itp.coefs[i+1]
        end
    end
end

@inline function (itp::ConvolutionInterpolation{T,1,0,TCoefs,Axs,KA,Val{1},
                    HigherOrderKernel{K},EQ,KBC,DerivativeOrder{DO},
                    Val{true},Val{0}})(x::Vararg{Number,1}) where
                    {T<:AbstractFloat,E,TCoefs<:AbstractArray{E,1},
                    Axs<:Tuple{<:AbstractVector},KA<:Tuple{<:Nothing},K,
                    EQ<:Tuple{Int},
                    KBC<:Tuple{<:Tuple{Symbol,Symbol}},DO}

    x = T.(x)
    # Direct index calculation, from the first knot and the spacing as in eager mode:
    # indexing a knot range is much slower
    i_float = (x[1] - itp.x0[1]) / itp.h[1] + one(T)
    i = clamp(floor(Int, i_float), 1, length(itp.knots[1]) - 1)
    is_boundary = is_boundary_stencil(i, size(itp.coefs, 1)[1], itp.eqs[1])

    x_diff_left = i_float - T(i)
    x_diff_right = one(T) - x_diff_left

    # Kernel weights of all 2·eqs columns at τ = x_diff_right (column k ↔ index i + k − eqs)
    w = _kernel_weights(Val(K[1]), Val(DO[1]), x_diff_right)

    result = if is_boundary
        # the stencil reaches past the domain: ghosts formed on a local patch, as eager
        # forms them
        _lazy_patch_sum(itp, (i,), (w,))
    else
        # the whole stencil lies inside the domain: a plain dot product, as in eager mode,
        # accumulated in the coefficients' own type
        offset = i - itp.eqs[1]                           # stencil offset
        acc = zero(E)
        @inbounds @simd for k in 1:length(w)
            acc += itp.coefs[offset + k] * w[k]
        end
        acc
    end

    return result * (-one(T)/itp.h[1])^DO[1]
end