using StaticArrays: SVector

println("\n" * "-"^60)
println("Testing the element types and indices of the input...")
println("-"^60)

# a vector whose indices run from -5 to 5, as an offset array has them
struct ShiftedVector <: AbstractVector{Float64}
    data::Vector{Float64}
end
Base.size(v::ShiftedVector) = size(v.data)
Base.axes(v::ShiftedVector) = (Base.IdentityUnitRange(-5:5),)
Base.getindex(v::ShiftedVector, i::Int) = v.data[i + 6]

@testset "element types and indices of the input" begin

    @testset "offset arrays are refused" begin
        println("    - offset arrays are refused...")
        uniform = collect(0.0:10.0)
        nonuniform = uniform .^ 1.2
        values = ShiftedVector(uniform .^ 2)
        message = "indices that start at 1"
        for x in (uniform, nonuniform), kernel in (:a0, :a1, :b5)
            @test_throws message convolution_interpolation(x, values; kernel)
            @test_throws message ConvolutionInterpolation(x, values; kernel)
        end
        @test_throws message convolution_interpolation(uniform, values; lazy = true)
        @test_throws message convolution_gaussian(uniform, values, 0.5)
    end

    @testset "too few knots on a nonuniform grid" begin
        println("    - too few knots on a nonuniform grid...")
        for (kernel, needed) in ((:b5, 6), (:b7, 8), (:b9, 10), (:b11, 12), (:b13, 14),
                                 (:c7, 8), (:c9, 10), (:c13, 14))
            few = collect(range(0.0, 1.0, length = needed - 1)) .^ 1.2
            message = "needs at least $needed knots"
            @test_throws message convolution_interpolation(few, few .^ 2; kernel)
            enough = collect(range(0.0, 1.0, length = needed)) .^ 1.2
            itp = convolution_interpolation(enough, enough .^ 2; kernel)
            @test isapprox(itp(enough[2]), enough[2]^2; atol = 1e-8)
        end
        # every axis counts, uniform or not
        x = collect(range(0.0, 1.0, length = 9)) .^ 1.2
        @test_throws "needs at least 3 knots" convolution_interpolation(
            (x, [0.0, 1.0]), ones(9, 2); kernel = :n3)
        @test_throws "along dimension 2" convolution_interpolation(
            (x, range(0.0, 1.0, length = 5)), ones(9, 5); kernel = :b5)
    end

    # integer data must give exactly what the same data give in floating point
    @testset "integer data, element type $I" for I in (Int, Int32, UInt8, Bool)
        println("    - integer data, element type ", I, "...")
        knots = 0:10
        nonuniform = collect(0.0:10.0) .^ 1.2
        # squares, and for Bool alternating values
        data = I === Bool ? [isodd(k) for k in 0:10] : I[k^2 for k in 0:10]
        same = Float64.(data)
        points = (0.0, 0.3, 2.5, 7.1, 10.0)
        options = ((;), (; kernel = :a1), (; kernel = :a3), (; kernel = :b5),
                   (; lazy = true), (; derivative = 1), (; derivative = -1),
                   (; extrap = :natural), (; bc = :periodic))
        for option in options
            itp = convolution_interpolation(knots, data; option...)
            reference = convolution_interpolation(knots, same; option...)
            @test all(p -> itp(p) === reference(p), points)
        end
        for kernel in (:a1, :n3, :b5)
            itp = convolution_interpolation(nonuniform, data; kernel)
            reference = convolution_interpolation(nonuniform, same; kernel)
            @test all(p -> itp(p) === reference(p), points)
        end
        itp = convolution_gaussian(knots, data, 0.5)
        reference = convolution_gaussian(knots, same, 0.5)
        @test all(p -> itp(p) === reference(p), points)
        @test convolution_smooth(knots, data, 0.5) == convolution_smooth(knots, same, 0.5)
        @test convolution_resample(knots, 0.0:0.5:10.0, data) ==
              convolution_resample(knots, 0.0:0.5:10.0, same)
        @test convolution_resample((knots,), (0.0:0.5:10.0,), data; kernel = :b5) ==
              convolution_resample((knots,), (0.0:0.5:10.0,), same; kernel = :b5)
    end

    @testset "other integer data" begin
        println("    - BigInt, two dimensions and vectors of integers...")
        big_data = [big(k)^2 for k in 0:10]
        @test convolution_interpolation(0:10, big_data)(2.5) isa BigFloat
        # two dimensions
        table = [a * b for a in 0:10, b in 0:10]
        itp = convolution_interpolation((0:10, 0:10), table)
        reference = convolution_interpolation((0:10, 0:10), Float64.(table))
        @test itp(2.5, 7.1) === reference(2.5, 7.1)
        # vectors of integers become vectors of floating-point numbers
        field = [SVector(k, k^2) for k in 0:10]
        same = [SVector(Float64(k), Float64(k^2)) for k in 0:10]
        @test convolution_interpolation(0:10, field)(2.5) ===
              convolution_interpolation(0:10, same)(2.5)
        @test convolution_gaussian(0:10, field, 0.5)(2.5) ===
              convolution_gaussian(0:10, same, 0.5)(2.5)
        @test convolution_smooth(0:10, field, 0.5) == convolution_smooth(0:10, same, 0.5)
        @test convolution_resample(0:10, 0.0:0.5:10.0, field) ==
              convolution_resample(0:10, 0.0:0.5:10.0, same)
    end

    @testset "knots of another type than the data" begin
        println("    - Float32 data on Float64 knots, and the type of a scattered fit...")
        x = range(0.0, 1.0, length = 41)
        x_new = [0.25, 0.5]
        resampled = convolution_resample(x, x_new, Float32.(x))
        @test eltype(resampled) == Float32
        @test isapprox(resampled, x_new; atol = 1e-6)
        # a scattered fit keeps the floating-point type of the points
        points = reshape(Float32.(0:10), 1, :)
        _, fitted, _ = fit_scattered(points, [k^2 for k in 0:10]; mode = :exact)
        @test eltype(fitted) == Float32
    end
end