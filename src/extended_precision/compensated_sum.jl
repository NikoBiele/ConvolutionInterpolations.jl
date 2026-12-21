# Compensated summation in Float64: sums of products that are as accurate as if they were
# formed in twice the working precision, from error-free sums and products. The ghost
# values of the nonuniform b kernels are formed this way (see
# `create_nonuniform_b_coefs_perdim`): their extrapolation coefficients are large and of
# alternating sign, so a plain Float64 sum loses many digits, while this sum reproduces the
# result of a BigFloat sum without leaving Float64.

# The rounded sum of `a` and `b` and its rounding error: the two returned numbers add up to
# `a + b` exactly
@inline function _two_sum(a::Float64, b::Float64)
    s = a + b
    b_virtual = s - a
    err = (a - (s - b_virtual)) + (b - b_virtual)
    return s, err
end

# The rounded product of `a` and `b` and its rounding error: the two returned numbers add
# up to `a * b` exactly
@inline function _two_prod(a::Float64, b::Float64)
    p = a * b
    err = fma(a, b, -p)
    return p, err
end

# One term of a compensated sum. The coefficient is the pair `c_hi + c_lo` (see
# `_split_leading`) and `y` the value it multiplies. The running sum is the pair
# `total + correction`: `total` takes the rounded product, and `correction` collects the
# rounding errors of the product and of the sum, and the product with the remainder of the
# coefficient.
@inline function _compensated_add(total::Float64, correction::Float64, c_hi::Float64,
                                  c_lo::Float64, y::Float64)
    product, product_err = _two_prod(c_hi, y)
    total, sum_err = _two_sum(total, product)
    return total, correction + (product_err + sum_err + c_lo * y)
end

# BigFloat coefficients as pairs of Float64: the leading part, which is the coefficient
# rounded to Float64, and the remainder, which is what that rounding lost. The remainder is
# formed at 256 bits, whatever precision is set outside.
function _split_leading(c::AbstractMatrix{BigFloat})
    c_hi = Float64.(c)
    c_lo = setprecision(BigFloat, 256) do
        Float64.(c .- c_hi)
    end
    return c_hi, c_lo
end