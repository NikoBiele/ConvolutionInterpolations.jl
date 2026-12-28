# Pair arithmetic: a number held as the unevaluated sum of two Float64, which carries about
# 32 significant digits and never leaves Float64 operations. The weight tables of the
# nonuniform b kernels are formed in it. It rests on the error-free sum and product of
# compensated_sum.jl (`_two_sum`, `_two_prod`).

# A number held as the sum `hi + lo`, where `hi` is the number rounded to Float64 and `lo`
# is what that rounding lost
struct FloatPair
    hi::Float64
    lo::Float64
end

FloatPair(x::Float64) = FloatPair(x, 0.0)

# A BigFloat as a pair. The remainder is formed at 256 bits, whatever precision is set
# outside.
function FloatPair(x::BigFloat)
    hi = Float64(x)
    lo = setprecision(BigFloat, 256) do
        Float64(x - hi)
    end
    return FloatPair(hi, lo)
end

# The pair rounded to one Float64
Base.Float64(a::FloatPair) = a.hi + a.lo

# The pair as a BigFloat, exact at 256 bits for numbers of ordinary size
Base.BigFloat(a::FloatPair) = BigFloat(a.hi) + BigFloat(a.lo)

# Coefficients that are pairs already, split as the BigFloat coefficients in
# compensated_sum.jl are
_split_leading(c::AbstractMatrix{FloatPair}) = getfield.(c, :hi), getfield.(c, :lo)

Base.zero(::Type{FloatPair}) = FloatPair(0.0, 0.0)
Base.zero(::FloatPair) = FloatPair(0.0, 0.0)
Base.one(::Type{FloatPair}) = FloatPair(1.0, 0.0)

# Ordering by the leading part, then by the remainder
function Base.isless(a::FloatPair, b::FloatPair)
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo)
end

# The rounded sum of `a` and `b` and its rounding error, for `a` at least as large as `b`
# in magnitude: cheaper than `_two_sum`, which holds for any two numbers
@inline function _quick_two_sum(a::Float64, b::Float64)
    s = a + b
    return s, b - (s - a)
end

@inline function Base.:+(a::FloatPair, b::FloatPair)
    s, e = _two_sum(a.hi, b.hi)
    t, f = _two_sum(a.lo, b.lo)
    e += t
    s, e = _quick_two_sum(s, e)
    e += f
    s, e = _quick_two_sum(s, e)
    return FloatPair(s, e)
end

@inline Base.:-(a::FloatPair) = FloatPair(-a.hi, -a.lo)

@inline Base.:-(a::FloatPair, b::FloatPair) = a + (-b)

@inline function Base.:*(a::FloatPair, b::FloatPair)
    p, e = _two_prod(a.hi, b.hi)
    e += a.hi * b.lo + a.lo * b.hi
    p, e = _quick_two_sum(p, e)
    return FloatPair(p, e)
end

@inline function Base.:*(a::FloatPair, b::Float64)
    p, e = _two_prod(a.hi, b)
    e += a.lo * b
    p, e = _quick_two_sum(p, e)
    return FloatPair(p, e)
end

# Division by three corrections of a Float64 quotient: each takes the leading part of what
# is left of `a` after subtracting the quotient so far times `b`
@inline function Base.:/(a::FloatPair, b::FloatPair)
    q1 = a.hi / b.hi
    r = a - b * q1
    q2 = r.hi / b.hi
    r = r - b * q2
    q3 = r.hi / b.hi
    s, e = _quick_two_sum(q1, q2)
    return FloatPair(s, e) + FloatPair(q3)
end

# Square root by one correction of the Float64 root: the root `ax` of the leading part,
# plus what is left of `a` after subtracting `ax` squared, divided by twice the root
@inline function Base.sqrt(a::FloatPair)
    x = 1.0 / sqrt(a.hi)
    ax = a.hi * x
    p, e = _two_prod(ax, ax)
    d = (a - FloatPair(p, e)).hi
    s, e = _two_sum(ax, d * (x * 0.5))
    return FloatPair(s, e)
end