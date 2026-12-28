println("\n" * "-"^60)
println("Testing compensated sums and the nonuniform b-kernel ghost fill...")
println("-"^60)

using StaticArrays

# The weights of the ghosts at one end of an axis from the linear system that asks for the
# polynomials up to degree `p` to be reproduced, solved in BigFloat at 256 bits: the
# reference for the closed-form weights of `nonuniform_b_ghost_coefficients`
function vandermonde_ghost_weights(knots::AbstractVector, ng::Int, p::Int, side::Symbol)
    n = length(knots)
    return setprecision(BigFloat, 256) do
        x = big.(knots)
        if side === :left
            z = [(x[k] - x[1]) / (x[1] - x[2]) for k in 1:p+1]
        else
            z = [(x[k] - x[n]) / (x[n] - x[n-1]) for k in n-p:n]
        end
        system = [z[k]^m for m in 0:p, k in 1:p+1]
        targets = [big(g)^m for m in 0:p, g in 1:ng]
        Matrix(transpose(system \ targets))
    end
end

# The ghost fill of the nonuniform b kernels with every sum formed in BigFloat at 256 bits:
# the reference for `create_nonuniform_b_coefs_perdim`, which forms the same ghosts by
# compensated sums in Float64
function bigfloat_ghost_reference(vs::AbstractArray{T,N}, knots::NTuple{N,AbstractVector},
                                  degrees::NTuple{N,Symbol}) where {T,N}
    params = ntuple(d -> ConvolutionInterpolations.nonuniform_b_params(degrees[d]), N)
    ghosts = ntuple(d -> params[d][1], N)
    new_dims = ntuple(d -> size(vs, d) + 2 * ghosts[d], N)
    c = zeros(T, new_dims...)
    inner = ntuple(d -> (1 + ghosts[d]):(new_dims[d] - ghosts[d]), N)
    c[inner...] = vs
    for dim in 1:N
        ng = ghosts[dim]
        p = ConvolutionInterpolations._ghost_degree(degrees[dim], size(vs, dim))
        gc_left = vandermonde_ghost_weights(knots[dim], ng, p, :left)
        gc_right = vandermonde_ghost_weights(knots[dim], ng, p, :right)
        n_stencil = size(gc_left, 2)
        n_dim = size(vs, dim)
        right_start = ng + n_dim - n_stencil
        setprecision(BigFloat, 256) do
            for idx in CartesianIndices(ntuple(d -> d == dim ? (1:1) : (1:new_dims[d]), N))
                for g in 1:ng
                    left = zero(BigFloat)
                    right = zero(BigFloat)
                    for k in 1:n_stencil
                        left_src = ntuple(d -> d == dim ? ng + k : idx[d], N)
                        right_src = ntuple(d -> d == dim ? right_start + k : idx[d], N)
                        left += gc_left[g, k] * BigFloat(c[left_src...])
                        right += gc_right[g, k] * BigFloat(c[right_src...])
                    end
                    left_ghost = ntuple(d -> d == dim ? ng + 1 - g : idx[d], N)
                    right_ghost = ntuple(d -> d == dim ? ng + n_dim + g : idx[d], N)
                    c[left_ghost...] = T(left)
                    c[right_ghost...] = T(right)
                end
            end
        end
    end
    return c
end

# The package's ghost fill and the BigFloat reference for the same data, with one kernel on
# every axis
function ghost_fill_pair(vs::AbstractArray, knots::NTuple{N,AbstractVector},
                         kernel::Symbol) where {N}
    kernels = ntuple(_ -> kernel, N)
    filled = ConvolutionInterpolations.create_nonuniform_b_coefs_perdim(vs, knots, kernels)
    return filled, bigfloat_ghost_reference(vs, knots, kernels)
end

# Largest difference of two arrays in units in the last place of the second
function largest_ulp_difference(values::AbstractArray, reference::AbstractArray)
    largest = 0.0
    for i in eachindex(values, reference)
        if values[i] != reference[i]
            difference = abs(values[i] - reference[i]) / eps(reference[i])
            largest = max(largest, Float64(difference))
        end
    end
    return largest
end

# Nonuniform axes on [-1, 1] with `n` knots: denser at both ends, and stretched to one side.
# The stretched axis gives the b kernels very large extrapolation coefficients.
cosine_test_axis(n::Int) = [-cos(pi * i / (n - 1)) for i in 0:n-1]
stretched_test_axis(n::Int) = [-1 + 2 * (i / (n - 1))^1.2 for i in 0:n-1]

# Rough data in (-1, 1), the same on every Julia version
rough_test_data(seed::Int, dims::Int...) = 2 .* stable_rand(seed, dims...) .- 1

@testset "compensated sums" begin

    @testset "error-free sum and product" begin
        println("    - the sum and the product with their rounding errors are exact...")
        # numbers of both signs over thirty orders of magnitude
        a = (stable_rand(11, 200) .- 0.5) .* 10.0 .^ (30 .* (stable_rand(12, 200) .- 0.5))
        b = (stable_rand(13, 200) .- 0.5) .* 10.0 .^ (30 .* (stable_rand(14, 200) .- 0.5))
        setprecision(BigFloat, 256) do
            for i in eachindex(a, b)
                s, s_err = ConvolutionInterpolations._two_sum(a[i], b[i])
                p, p_err = ConvolutionInterpolations._two_prod(a[i], b[i])
                @test s == a[i] + b[i]
                @test big(s) + big(s_err) == big(a[i]) + big(b[i])
                @test p == a[i] * b[i]
                @test big(p) + big(p_err) == big(a[i]) * big(b[i])
            end
        end
    end

    @testset "coefficients as pairs of Float64" begin
        println("    - leading part and remainder reproduce the BigFloat coefficients...")
        knots = stretched_test_axis(41)
        ng, p = ConvolutionInterpolations.nonuniform_b_params(:b13)
        c = vandermonde_ghost_weights(knots, ng, p, :left)
        c_hi, c_lo = ConvolutionInterpolations._split_leading(c)
        @test c_hi == Float64.(c)
        setprecision(BigFloat, 256) do
            # what the pair misses is below the rounding of the remainder
            @test all(abs.(c .- c_hi .- c_lo) .<= abs.(c) .* big(2.0)^-105)
        end
    end

    @testset "a compensated sum equals the BigFloat sum" begin
        println("    - ghost sums of :b13 on a stretched axis against BigFloat...")
        knots = stretched_test_axis(41)
        ng, p = ConvolutionInterpolations.nonuniform_b_params(:b13)
        c = vandermonde_ghost_weights(knots, ng, p, :left)
        c_hi, c_lo = ConvolutionInterpolations._split_leading(c)
        y = rough_test_data(21, p + 1)
        compensated = zeros(ng)
        plain = zeros(ng)
        reference = zeros(ng)
        for g in 1:ng
            total = 0.0
            correction = 0.0
            for k in 1:p+1
                total, correction = ConvolutionInterpolations._compensated_add(
                    total, correction, c_hi[g, k], c_lo[g, k], y[k])
                plain[g] += c_hi[g, k] * y[k]
            end
            compensated[g] = total + correction
            reference[g] = setprecision(BigFloat, 256) do
                Float64(sum(c[g, k] * big(y[k]) for k in 1:p+1))
            end
        end
        @test compensated == reference
        # the same sums in plain Float64 lose digits, which is why the compensation is there
        plain_error = largest_ulp_difference(plain, reference)
        println("      a plain Float64 sum is off by up to ", plain_error, " ulp")
        @test plain_error > 1
    end
end

@testset "nonuniform b-kernel ghost fill" begin

    @testset "closed-form weights" begin
        println("    - the ghost weights against the solution of the linear system...")
        CI = ConvolutionInterpolations
        for kernel in (:n4, :n5, :n7, :n9, :b11, :b13), side in (:left, :right),
            knots in (cosine_test_axis(41), stretched_test_axis(41),
                      Float32.(stretched_test_axis(41)))
            ng, p = CI.nonuniform_b_params(kernel)
            reference = vandermonde_ghost_weights(knots, ng, p, side)
            pairs = CI.nonuniform_b_ghost_coefficients(knots, ng, p, side)
            @test eltype(pairs) === CI.FloatPair
            @test size(pairs) == (ng, p + 1)
            @test all(abs.(BigFloat.(pairs) .- reference) .<= 1e-28 .* abs.(reference))
            # knots in BigFloat give weights in BigFloat
            weights = CI.nonuniform_b_ghost_coefficients(big.(knots), ng, p, side)
            @test eltype(weights) === BigFloat
            @test all(abs.(weights .- reference) .<= 1e-50 .* abs.(reference))
        end
    end

    @testset "Float64 data, 1D and 2D" begin
        println("    - every kernel, Runge and rough data, against the BigFloat fill...")
        cosine = cosine_test_axis(41)
        stretched = stretched_test_axis(41)
        cosine_2d = cosine_test_axis(31)
        stretched_2d = stretched_test_axis(31)
        runge = [1 / (1 + 25 * x^2) for x in stretched]
        for kernel in (:n4, :n5, :n7, :n9, :b11, :b13)
            filled, reference = ghost_fill_pair(runge, (stretched,), kernel)
            @test filled == reference
            filled, reference = ghost_fill_pair(rough_test_data(31, 41), (cosine,), kernel)
            @test filled == reference
            filled, reference = ghost_fill_pair(rough_test_data(32, 41), (stretched,),
                                                kernel)
            @test filled == reference
            # in 2D the ghosts of the second axis are formed from those of the first
            filled, reference = ghost_fill_pair(rough_test_data(33, 31, 31),
                                                (cosine_2d, stretched_2d), kernel)
            @test filled == reference
        end
    end

    @testset "Float64 data, 3D" begin
        println("    - :n5 and :b13 in 3D against the BigFloat fill...")
        knots = (cosine_test_axis(21), stretched_test_axis(21), cosine_test_axis(21))
        for kernel in (:n5, :b13)
            filled, reference = ghost_fill_pair(rough_test_data(41, 21, 21, 21), knots,
                                                kernel)
            @test filled == reference
        end
    end

    @testset "Float32 data" begin
        println("    - Float32 data on Float32 knots, 1D and 2D...")
        stretched = Float32.(stretched_test_axis(41))
        cosine_2d = Float32.(cosine_test_axis(31))
        stretched_2d = Float32.(stretched_test_axis(31))
        for kernel in (:n4, :n5, :n7, :n9, :b11, :b13)
            filled, reference = ghost_fill_pair(Float32.(rough_test_data(51, 41)),
                                                (stretched,), kernel)
            @test eltype(filled) === Float32
            @test filled == reference
            filled, reference = ghost_fill_pair(Float32.(rough_test_data(52, 31, 31)),
                                                (cosine_2d, stretched_2d), kernel)
            @test filled == reference
        end
    end

    @testset "data with components" begin
        println("    - static vectors: every component against the BigFloat fill...")
        knots = (cosine_test_axis(31), stretched_test_axis(31))
        first_part = rough_test_data(61, 31, 31)
        second_part = rough_test_data(62, 31, 31)
        vs = [SVector(first_part[i, j], second_part[i, j]) for i in 1:31, j in 1:31]
        for kernel in (:n5, :n9, :b13)
            kernels = (kernel, kernel)
            filled = ConvolutionInterpolations.create_nonuniform_b_coefs_perdim(vs, knots,
                                                                               kernels)
            for (component, part) in enumerate((first_part, second_part))
                @test getindex.(filled, component) ==
                      bigfloat_ghost_reference(part, knots, kernels)
            end
        end
    end

    @testset "BigFloat data keep the BigFloat sum" begin
        println("    - BigFloat data in 1D: BigFloat ghosts, equal to the Float64 ones...")
        stretched = stretched_test_axis(41)
        y = rough_test_data(71, 41)
        for kernel in (:n5, :b13)
            kernels = (kernel,)
            filled = ConvolutionInterpolations.create_nonuniform_b_coefs_perdim(
                y, (stretched,), kernels)
            filled_big = ConvolutionInterpolations.create_nonuniform_b_coefs_perdim(
                big.(y), (big.(stretched),), kernels)
            @test eltype(filled_big) === BigFloat
            @test Float64.(filled_big) == filled
        end
    end

    @testset "exact ties differ by one unit at most" begin
        println("    - linear data, whose ghosts can lie midway between two numbers...")
        # data equal to the knots: the exact ghost values are then short binary numbers,
        # and one that lies midway between two Float64 numbers may be rounded either way
        stretched = stretched_test_axis(41)
        cosine = cosine_test_axis(41)
        for kernel in (:n4, :n5, :n7, :n9, :b11, :b13)
            filled, reference = ghost_fill_pair(copy(stretched), (stretched,), kernel)
            @test largest_ulp_difference(filled, reference) <= 1
            filled, reference = ghost_fill_pair(copy(cosine), (cosine,), kernel)
            @test largest_ulp_difference(filled, reference) <= 1
        end
    end
end