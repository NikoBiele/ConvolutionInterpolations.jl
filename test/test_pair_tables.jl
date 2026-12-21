println("\n" * "-"^60)
println("Testing pair arithmetic and the nonuniform b-kernel weight tables...")
println("-"^60)

# The axes `cosine_test_axis` and `stretched_test_axis` are those of
# test_compensated_sum.jl, which runs before this file.

# An axis on [-1, 1] with 101 knots: 64 intervals of width exactly 1/64, then intervals
# that grow towards the right end. On the uniform part many stencil nodes sit at an integer
# distance from their interval, which is the case the pair tables treat separately.
function part_uniform_test_axis()
    uniform_part = [-1 + (i - 1) / 64 for i in 1:64]
    growing_part = [(i / 36)^1.2 for i in 0:36]
    return vcat(uniform_part, growing_part)
end

# The knots with `M` ghost knots on each side as exact rationals, placed one at a time
function rational_expanded_knots(knots::AbstractVector, M::Int)
    knots_r = Rational{BigInt}.(knots)
    for _ in 1:M
        pushfirst!(knots_r, knots_r[1] - (knots_r[2] - knots_r[1]))
        push!(knots_r, knots_r[end] + (knots_r[end] - knots_r[end-1]))
    end
    return knots_r
end

# The weight tables of every interval formed in BigFloat at 256 bits and rounded to the
# type of the knots: the reference for the tables formed in pair arithmetic
function bigfloat_table_reference(knots::AbstractVector{T}, kernel::Symbol,
                                  derivative::Int) where {T}
    CI = ConvolutionInterpolations
    M, p_deg = CI.nonuniform_b_params(kernel)
    knots_r = rational_expanded_knots(knots, M)
    kernel_coefs = CI._get_kernel_rational_coefs(kernel, derivative)
    return [CI.precompute_nonuniform_b_interval(T, knots_r, k + M, kernel_coefs, M, p_deg,
                                                derivative)
            for k in 1:length(knots)-1]
end

# How far `tables` are from `reference`, each number as a fraction of the largest entry of
# its table: the largest difference, the largest entry where the reference holds a zero of
# exact arithmetic (stored there as noise far below any real entry), and the number of
# other entries that differ at all
function table_differences(tables::Vector{Matrix{T}},
                           reference::Vector{Matrix{T}}) where {T}
    largest = 0.0
    largest_at_zero = 0.0
    n_differing = 0
    for k in eachindex(tables, reference)
        scale = Float64(maximum(abs, reference[k]))
        for i in eachindex(tables[k], reference[k])
            value = Float64(tables[k][i])
            expected = Float64(reference[k][i])
            if abs(expected) <= 1e-40 * scale
                largest_at_zero = max(largest_at_zero, abs(value) / scale)
            elseif value != expected
                n_differing += 1
                largest = max(largest, abs(value - expected) / scale)
            end
        end
    end
    return largest, largest_at_zero, n_differing
end

# The exact value of a pair
pair_value(p) = big(p.hi) + big(p.lo)

# `n` numbers of both signs over thirty orders of magnitude with digits beyond Float64, the
# same on every Julia version
function pair_test_numbers(seed::Int, n::Int)
    mantissa = stable_rand(seed, n) .- 0.5
    exponent = 30 .* (stable_rand(seed + 1, n) .- 0.5)
    divisor = 1 .+ stable_rand(seed + 2, n)
    return [big(mantissa[i] * 10.0^exponent[i]) / big(divisor[i]) for i in 1:n]
end

@testset "pair arithmetic" begin

    @testset "a BigFloat as a pair" begin
        println("    - leading part and remainder of a BigFloat...")
        CI = ConvolutionInterpolations
        setprecision(BigFloat, 256) do
            for x in pair_test_numbers(31, 200)
                p = CI.FloatPair(x)
                @test p.hi == Float64(x)
                @test Float64(p) == Float64(x)
                # what the pair misses is below the rounding of the remainder
                @test abs(pair_value(p) - x) <= abs(x) * big(2.0)^-105
            end
        end
    end

    @testset "sum, product, quotient and square root" begin
        println("    - the operations against BigFloat at 256 bits...")
        CI = ConvolutionInterpolations
        setprecision(BigFloat, 256) do
            # a pair carries about 32 digits; every result must hold 30
            tolerance = big(1e-30)
            a = pair_test_numbers(41, 200)
            b = pair_test_numbers(51, 200)
            for i in eachindex(a, b)
                pa = CI.FloatPair(a[i])
                pb = CI.FloatPair(b[i])
                va = pair_value(pa)
                vb = pair_value(pb)
                sum_scale = abs(va) + abs(vb)
                @test abs(pair_value(pa + pb) - (va + vb)) <= tolerance * sum_scale
                @test abs(pair_value(pa - pb) - (va - vb)) <= tolerance * sum_scale
                @test abs(pair_value(pa * pb) - va * vb) <= tolerance * abs(va * vb)
                @test abs(pair_value(pa * pb.hi) - va * big(pb.hi)) <=
                      tolerance * abs(va * big(pb.hi))
                @test abs(pair_value(pa / pb) - va / vb) <= tolerance * abs(va / vb)
                positive = pa
                if va < 0
                    positive = -pa
                end
                root = sqrt(abs(va))
                @test abs(pair_value(sqrt(positive)) - root) <= tolerance * root
            end
        end
    end

    @testset "zero, one and ordering" begin
        println("    - zero, one and the ordering of pairs...")
        CI = ConvolutionInterpolations
        x = CI.FloatPair(1.0, 1e-20)
        @test pair_value(zero(CI.FloatPair)) == 0
        @test pair_value(zero(x)) == 0
        @test pair_value(one(CI.FloatPair)) == 1
        @test pair_value(x + zero(x)) == pair_value(x)
        @test pair_value(x * one(CI.FloatPair)) == pair_value(x)
        @test isless(x, CI.FloatPair(1.0, 2e-20))        # decided by the remainder
        @test isless(x, CI.FloatPair(2.0, -1e-17))       # decided by the leading part
        @test !isless(x, x)
        @test !isless(CI.FloatPair(1.0, 2e-20), x)
    end
end

@testset "nonuniform b-kernel weight tables" begin

    @testset "pair tables equal the BigFloat tables" begin
        println("    - every b kernel at its lowest and highest derivative order...")
        CI = ConvolutionInterpolations
        test_axes = (cosine_test_axis(101), stretched_test_axis(101),
                     part_uniform_test_axis())
        # as fractions of the largest entry of a table: an entry may differ from the
        # BigFloat table by `tolerance`, and one that is zero in exact arithmetic may be as
        # large as `zero_tolerance`. An entry of ordinary size has its last digit near
        # 1e-16 of the largest entry, so `tolerance` leaves room only for entries that are
        # themselves far smaller than the rest of their table.
        tolerance = 1e-20
        zero_tolerance = 1e-28
        for kernel in (:b5, :b7, :b9, :b11, :b13)
            worst = 0.0
            worst_at_zero = 0.0
            total_differing = 0
            for derivative in (0, CI._max_derivative_order(kernel, true)), x in test_axes
                tables = CI.precompute_nonuniform_b_all(x, kernel, derivative)[1]
                reference = bigfloat_table_reference(x, kernel, derivative)
                largest, largest_at_zero, n_differing = table_differences(tables, reference)
                @test length(tables) == length(x) - 1
                @test largest <= tolerance
                @test largest_at_zero <= zero_tolerance
                worst = max(worst, largest)
                worst_at_zero = max(worst_at_zero, largest_at_zero)
                total_differing += n_differing
            end
            println("      ", kernel, ": ", total_differing, " entries differ, by up to ",
                    worst, " of the largest entry; zeros hold to ", worst_at_zero)
        end
    end

    @testset "Float32 knots" begin
        println("    - Float32 tables against BigFloat tables rounded to Float32...")
        CI = ConvolutionInterpolations
        x = Float32.(cosine_test_axis(41))
        for kernel in (:b5, :b7), derivative in (0, 1)
            M, _ = CI.nonuniform_b_params(kernel)
            tables, expanded = CI.precompute_nonuniform_b_all(x, kernel, derivative)
            reference = bigfloat_table_reference(x, kernel, derivative)
            largest, largest_at_zero, _ = table_differences(tables, reference)
            @test eltype(tables) == Matrix{Float32}
            @test eltype(expanded) == Float32
            @test expanded == Float32.(rational_expanded_knots(x, M))
            # a pair table is rounded to Float64 and then to Float32, the reference straight
            # to Float32, so an entry may differ in its last digit
            @test largest <= eps(Float32)
            @test largest_at_zero <= 1e-28
        end
    end

    @testset "BigFloat knots keep the BigFloat tables" begin
        println("    - a BigFloat axis is not sent through pair arithmetic...")
        CI = ConvolutionInterpolations
        x = big.(cosine_test_axis(21))
        M, _ = CI.nonuniform_b_params(:b7)
        tables, expanded = CI.precompute_nonuniform_b_all(x, :b7, 1)
        @test eltype(tables) == Matrix{BigFloat}
        @test tables == bigfloat_table_reference(x, :b7, 1)
        @test expanded == BigFloat.(rational_expanded_knots(x, M))
    end

    @testset "expanded knots" begin
        println("    - ghost knots continue the end intervals...")
        CI = ConvolutionInterpolations
        x = stretched_test_axis(41)
        for kernel in (:b5, :b13)
            M, _ = CI.nonuniform_b_params(kernel)
            expanded = CI.precompute_nonuniform_b_all(x, kernel, 0)[2]
            @test length(expanded) == length(x) + 2 * M
            @test expanded[M+1:M+length(x)] == x
            @test expanded == Float64.(rational_expanded_knots(x, M))
            @test expanded == CI._b_expanded_knots(x, M)
        end
    end

    @testset "tables of some intervals only" begin
        println("    - a table does not depend on which other intervals are computed...")
        CI = ConvolutionInterpolations
        x = cosine_test_axis(61)
        wanted = [1, 2, 17, 40, 60]
        for kernel in (:b7, :b13)
            full = CI.precompute_nonuniform_b_all(x, kernel, 1)[1]
            placeholders = [fill(NaN, 1, 1) for _ in 1:length(x)-1]
            some = copy(placeholders)
            CI._b_weight_tables!(some, x, kernel, 1, wanted)
            @test all(some[k] == full[k] for k in wanted)
            # the other entries are the arrays that were there before
            @test all(some[k] === placeholders[k] for k in 1:length(x)-1 if !(k in wanted))
            # no intervals: nothing is computed
            none = copy(placeholders)
            CI._b_weight_tables!(none, x, kernel, 1, Int[])
            @test all(none[k] === placeholders[k] for k in 1:length(x)-1)
        end
    end

    @testset "stored kernel data and derivative limits" begin
        println("    - kernel data is stored for every allowed derivative order...")
        CI = ConvolutionInterpolations
        x = cosine_test_axis(41)
        for kernel in (:b5, :b7, :b9, :b11, :b13)
            max_order = CI._max_derivative_order(kernel, true)
            @test all(haskey(CI.B_TABLE_KERNELS, (kernel, derivative))
                      for derivative in 0:max_order)
            @test !haskey(CI.B_TABLE_KERNELS, (kernel, max_order + 1))
            @test_throws ArgumentError CI.precompute_nonuniform_b_all(x, kernel,
                                                                      max_order + 1)
        end
    end
end