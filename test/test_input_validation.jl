println("\n" * "-"^60)
println("Testing input validation (uniform grids, resample, smooth)...")
println("-"^60)

@testset "Input validation" begin

    @testset "is_uniform_grid follows the rounding of the knot type" begin
        println("    - is_uniform_grid follows the rounding of the knot type...")
        is_uniform = ConvolutionInterpolations.is_uniform_grid
        # uniform grids in several representations
        @test is_uniform(range(0.0, 1.0, length=1001))
        @test is_uniform(collect(range(0.0, 1.0, length=1001)))
        @test is_uniform(Float32.(collect(range(0.0, 1.0, length=1001))))
        @test is_uniform(1.0e9 .+ 0.001 .* (0:999))
        @test is_uniform([0, 1, 2, 3])
        @test is_uniform([BigFloat(i) / 10 for i in 0:10])
        # a deviation above rounding is not uniform, however small against the spacing
        x = collect(range(0.0, 1.0, length=11))
        x[5] += 1e-6
        @test !is_uniform(x)
        x = collect(range(0.0, 1.0, length=11))
        x[5] += 1e-13
        @test !is_uniform(x)
        @test !is_uniform([0, 1, 3])
        # Float64 knots converted to BigFloat keep their Float64 rounding
        @test !is_uniform(BigFloat.(collect(range(0.0, 1.0, length=11))))
        # degenerate vectors
        @test !is_uniform([1.0])
        @test !is_uniform([1.0, 1.0, 1.0])
    end

    @testset "convolution_resample rejects invalid input" begin
        println("    - convolution_resample rejects invalid input...")
        x_in = range(0.0, 1.0, length=41)
        y = sin.(2.0 .* x_in)
        x_out = range(0.0, 1.0, length=81)
        # nonuniform input knots, with and without keywords
        x_bad = collect(x_in)
        x_bad[10] += 1e-3
        @test_throws ArgumentError convolution_resample(x_bad, x_out, y)
        @test_throws ArgumentError convolution_resample((x_bad,), (x_out,), y; kernel=:b5)
        # decreasing input knots
        @test_throws ArgumentError convolution_resample(range(1.0, 0.0, length=41), x_out,
                                                        y)
        # knots that do not match the data
        @test_throws ArgumentError convolution_resample(range(0.0, 1.0, length=40), x_out,
                                                        y)
        # output points outside the input range, on either side
        @test_throws ArgumentError convolution_resample(x_in, range(-0.1, 1.0, length=81),
                                                        y)
        @test_throws ArgumentError convolution_resample(x_in, range(0.0, 1.1, length=81), y)
        # a nonuniform second axis in 2D
        y_in = range(0.0, 1.0, length=41)
        z = [sin(2.0 * xi) * cos(yi) for xi in x_in, yi in y_in]
        y_bad = collect(y_in)
        y_bad[10] += 1e-3
        @test_throws ArgumentError convolution_resample((x_in, y_bad), (x_out, x_out), z)
    end

    @testset "convolution_resample accepts nonuniform output points" begin
        println("    - convolution_resample accepts nonuniform output points...")
        x_in = range(0.0, 1.0, length=41)
        y = sin.(2.0 .* x_in)
        x_out = [0.0, 0.13, 0.5, 0.77, 1.0]
        result = convolution_resample(x_in, x_out, y)
        @test length(result) == length(x_out)
        @test maximum(abs.(result .- sin.(2.0 .* x_out))) < 1e-7
    end

    @testset "convolution_resample defaults to :b7" begin
        println("    - convolution_resample defaults to :b7...")
        x_in = range(0.0, 1.0, length=41)
        y = sin.(2.0 .* x_in)
        x_out = range(0.0, 1.0, length=81)
        @test convolution_resample(x_in, x_out, y) ==
              convolution_resample((x_in,), (x_out,), y; kernel=:b7)
    end

    @testset "convolution_smooth rejects invalid input" begin
        println("    - convolution_smooth rejects invalid input...")
        x = range(0.0, 1.0, length=200)
        y = sin.(2.0 .* x)
        # nonuniform knots
        x_bad = collect(x)
        x_bad[50] += 1e-3
        @test_throws ArgumentError convolution_smooth(x_bad, y, 0.05)
        # knots that do not match the data
        @test_throws ArgumentError convolution_smooth(range(0.0, 1.0, length=199), y, 0.05)
        # uniform knots given as a vector are accepted, in Float64 and in Float32
        @test length(convolution_smooth(collect(x), y, 0.05)) == length(y)
        x32 = Float32.(collect(x))
        y32 = sin.(2.0f0 .* x32)
        @test length(convolution_smooth(x32, y32, 0.05f0)) == length(y32)
    end

    @testset "interpolants reject knots that do not match the data" begin
        println("    - interpolants reject knots that do not match the data...")
        y = sin.(2.0 .* range(0.0, 1.0, length=41))
        # one knot too few and one too many
        for n in (40, 42)
            message = "knots has $n knots along dimension 1"
            x = range(0.0, 1.0, length=n)
            # uniform grid: without keywords, with keywords, lazy, and the constructor
            @test_throws message convolution_interpolation(x, y)
            @test_throws message convolution_interpolation(x, y; lazy=true)
            for kernel in (:a0, :a1, :a3, :b5)
                @test_throws message convolution_interpolation(x, y; kernel)
                @test_throws message ConvolutionInterpolation(x, y; kernel)
            end
            # nonuniform grid
            x_nonuniform = collect(x) .^ 2
            for kernel in (:a0, :a1, :n3, :b5)
                @test_throws message convolution_interpolation(x_nonuniform, y; kernel)
            end
            # Gaussian
            @test_throws message convolution_gaussian(x, y, 0.1)
        end
        # the second axis in 2D
        x1 = range(0.0, 1.0, length=41)
        x2 = range(0.0, 1.0, length=20)
        z = [sin(2.0 * a) * cos(b) for a in x1, b in range(0.0, 1.0, length=21)]
        message = "knots has 20 knots along dimension 2"
        @test_throws message convolution_interpolation((x1, x2), z)
        @test_throws message convolution_interpolation((x1, x2), z; kernel=:b5)
        @test_throws message convolution_gaussian((x1, x2), z, 0.1)
    end

    @testset "interpolants reject knots that are not finite and increasing" begin
        println("    - interpolants reject knots that are not finite and increasing...")
        x = collect(range(0.0, 1.0, length=41))
        y = sin.(2.0 .* x)
        # a copy of the knots with knot i replaced
        function replace_knot(i, value)
            x_bad = copy(x)
            x_bad[i] = value
            return x_bad
        end
        bad_grids = ["decreasing" => reverse(x),
                     "repeated" => replace_knot(20, x[19]),
                     "unsorted" => replace_knot(20, x[30]),
                     "NaN first" => replace_knot(1, NaN),
                     "NaN inside" => replace_knot(20, NaN),
                     "NaN last" => replace_knot(41, NaN),
                     "infinite first" => replace_knot(1, -Inf),
                     "infinite last" => replace_knot(41, Inf)]
        message = "knots must be finite and strictly increasing along dimension 1"
        for (name, x_bad) in bad_grids
            println("        - ", name)
            @test_throws message convolution_interpolation(x_bad, y)
            @test_throws message convolution_interpolation(x_bad, y; kernel=:b5)
            @test_throws message ConvolutionInterpolation(x_bad, y; kernel=:b5)
            @test_throws message convolution_gaussian(x_bad, y, 0.1)
        end
        # ranges, whose step decides where it is clear of rounding, and the same knots as a
        # vector, which is read knot by knot
        bad_ranges = ["decreasing" => range(1.0, 0.0, length=41),
                      "constant" => range(1.0, 1.0, length=41),
                      "step below rounding" => range(1.0, 1.0 + 10 * eps(), length=41),
                      "infinite step" => StepRangeLen(0.0, Inf, 41)]
        for (name, x_bad) in bad_ranges
            println("        - range and vector, ", name)
            @test_throws message convolution_interpolation(x_bad, y)
            @test_throws message convolution_interpolation(collect(x_bad), y)
        end
        # a step close to rounding is enough as long as the knots increase
        good_ranges = ["ordinary" => range(0.0, 1.0, length=41),
                       "large offset" => range(1e9, 1e9 + 1, length=41),
                       "step close to rounding" => range(1.0, step=2 * eps(), length=41)]
        for (name, x_good) in good_ranges
            println("        - range and vector, ", name)
            for knots in (x_good, collect(x_good))
                itp = convolution_interpolation(knots, y; kernel=:a3)
                # the tolerance is for the rounding of the knots at the large offset
                @test itp(knots[21]) ≈ y[21] atol=1e-6
            end
        end
        # a single knot
        @test_throws "at least 2 knots" convolution_interpolation([0.0], [1.0])
        # two knots are enough for the linear kernel
        itp = convolution_interpolation([0.0, 1.0], [1.0, 3.0]; kernel=:a1)
        @test itp(0.5) ≈ 2.0
    end

    @testset "convolution_resample keeps to the kernels and their derivatives" begin
        println("    - convolution_resample keeps to the kernels and their derivatives...")
        x = range(0.0, 1.0, length=41)
        y = sin.(2.0 .* x)
        for (kernel, max_order) in ((:a0, 0), (:a1, 0), (:a3, 1), (:b5, 3), (:b7, 5))
            highest = convolution_resample((x,), (x,), y; kernel, derivative=max_order)
            @test all(isfinite, highest)
            message = "up to order $max_order on a uniform grid"
            @test_throws message convolution_resample((x,), (x,), y; kernel,
                                                      derivative=max_order + 1)
        end
        # the limit holds for each axis
        z = [a + b for a in x, b in x]
        @test_throws "(dimension 2)" convolution_resample((x, x), (x, x), z; kernel=:b5,
                                                          derivative=(0, 4))
        # a kernel of nonuniform grids, and one that does not exist
        for kernel in (:n3, :b6)
            @test_throws "does not support kernel" convolution_resample((x,), (x,), y;
                                                                        kernel)
        end
    end

    @testset "boundary rules are known and have enough knots" begin
        println("    - boundary rules are known and have enough knots...")
        for lazy in (false, true)
            # :quadratic reads three values
            message = "needs at least 3 knots"
            @test_throws message convolution_interpolation([0.0, 1.0], [1.0, 2.0];
                                                           bc=:quadratic, lazy)
            @test_throws message convolution_interpolation((0.0:4.0, 0.0:1.0), ones(5, 2);
                                                           bc=:quadratic, lazy)
            # with three knots it continues a parabola exactly
            itp = convolution_interpolation(0.0:2.0, [0.0, 1.0, 4.0]; kernel=:b5,
                                            bc=:quadratic, lazy)
            @test isapprox(itp(0.5), 0.25; atol=1e-12)
            @test isapprox(itp(1.5), 2.25; atol=1e-12)
            # a kernel without ghost points reads none
            itp = convolution_interpolation([0.0, 1.0], [1.0, 2.0]; kernel=:a1,
                                            bc=:quadratic, lazy)
            @test itp(0.5) ≈ 1.5
            # a misspelt rule, on both sides or on one
            for kernel in (:a1, :b5), bc in (:quadratc, (:poly, :quadratc))
                @test_throws "Unknown boundary condition :quadratc" convolution_interpolation(
                    0.0:9.0, ones(10); kernel, bc, lazy)
            end
        end
    end
end