println("\n" * "-"^60)
println("Testing the default kernel on nonuniform grids...")
println("-"^60)

@testset "Default kernel — nonuniform grids" begin

    @testset "the rule by dimension, grid and derivative" begin
        println("    - the rule by dimension, grid and derivative...")
        default_kernel = ConvolutionInterpolations._default_kernel
        # uniform grids
        @test default_kernel(1, false) === :b7
        @test default_kernel(2, false) === :b7
        @test default_kernel(3, false) === :b5
        @test default_kernel(4, false) === :a4
        @test default_kernel(5, false) === :a4
        @test default_kernel(6, false) === :a3
        # the one-argument form means a uniform grid
        @test default_kernel(4) === :a4
        # a nonuniform axis: the kernels with closed-form weights
        for (N, kernel) in ((1, :b5), (2, :b5), (3, :b5), (4, :a4), (5, :a4), (6, :a3))
            @test default_kernel(N, true) === kernel
            @test default_kernel(N, true, 0) === kernel
        end
        # and the next wider one where the derivative needs it
        for N in 1:3
            @test default_kernel(N, true, 1) === :b5
        end
        for N in 4:6
            @test default_kernel(N, true, 1) === :a4
        end
        for N in 1:6
            @test default_kernel(N, true, 2) === :b5
            @test default_kernel(N, true, 3) === :b7
            @test default_kernel(N, true, 4) === :b9
            @test default_kernel(N, true, 5) === :b11
        end
        # every order up to 5 is supported by the kernel chosen for it
        limit = ConvolutionInterpolations._max_derivative_order
        form = ConvolutionInterpolations._nonuniform_form
        for N in 1:6, derivative in 0:5
            kernel = default_kernel(N, true, derivative)
            @test derivative <= limit(form(kernel), true)
            @test derivative <= limit(kernel, false)
        end
    end

    @testset "1D, every derivative order, no kernel given" begin
        println("    - 1D, every derivative order, no kernel given...")
        x = [0.0, 0.2, 0.5, 0.6, 0.9, 1.1, 1.4, 1.6, 1.7, 2.0, 2.1, 2.4, 2.6]
        y = exp.(x)
        for (derivative, kernel) in ((0, :b5), (1, :b5), (2, :b5), (3, :b7), (4, :b9),
                                     (5, :b11))
            itp = convolution_interpolation(x, y; derivative = derivative)
            expected = convolution_interpolation(x, y; derivative = derivative,
                                                 kernel = kernel)
            @test all(itp(t) == expected(t) for t in (0.1, 0.77, 1.35, 1.93))
        end
        # above the range of the default kernels
        @test_throws ArgumentError convolution_interpolation(x, y; derivative = 6)
    end

    # a linear function, which every kernel here reproduces, so the interpolant can be
    # checked between the knots
    f4(x, y, z, w) = 1.0 + x + 2.0 * y - z + 0.5 * w
    points = [(0.5, 0.6, 0.9, 1.1), (0.2, 1.4, 0.35, 0.8), (1.7, 0.1, 1.2, 1.9)]

    @testset "4D, every axis nonuniform, no kernel given" begin
        println("    - 4D, every axis nonuniform, no kernel given...")
        kx = [0.0, 0.3, 0.7, 1.2, 1.5, 2.0]
        ky = [0.0, 0.4, 0.9, 1.5, 2.0]
        kz = [0.0, 0.2, 0.8, 1.1, 1.6, 2.0]
        kw = [0.0, 0.5, 0.9, 1.4, 2.0]
        vs = Float64[f4(x, y, z, w) for x in kx, y in ky, z in kz, w in kw]
        itp = convolution_interpolation((kx, ky, kz, kw), vs)
        itp_a4 = convolution_interpolation((kx, ky, kz, kw), vs; kernel=:a4)
        for p in points
            @test itp(p...) == itp_a4(p...)
            @test isapprox(itp(p...), f4(p...); atol=1e-12)
        end
        @test isapprox(itp(kx[3], ky[2], kz[4], kw[3]), vs[3, 2, 4, 3]; atol=1e-12)
        # the default also takes a first derivative
        slope = convolution_interpolation((kx, ky, kz, kw), vs; derivative=(0, 1, 0, 0))
        for p in points
            @test isapprox(slope(p...), 2.0; atol=1e-11)
        end
    end

    @testset "4D, one nonuniform axis among ranges, no kernel given" begin
        println("    - 4D, one nonuniform axis among ranges, no kernel given...")
        kx = [0.0, 0.3, 0.7, 1.2, 1.5, 2.0]
        ky = range(0.0, 2.0, length=5)
        kz = range(0.0, 2.0, length=6)
        kw = range(0.0, 2.0, length=5)
        vs = Float64[f4(x, y, z, w) for x in kx, y in ky, z in kz, w in kw]
        itp = convolution_interpolation((kx, ky, kz, kw), vs)
        itp_a4 = convolution_interpolation((kx, ky, kz, kw), vs; kernel=:a4)
        for p in points
            @test itp(p...) == itp_a4(p...)
            @test isapprox(itp(p...), f4(p...); atol=1e-12)
        end
        @test isapprox(itp(kx[3], ky[2], kz[4], kw[3]), vs[3, 2, 4, 3]; atol=1e-12)
    end

    @testset "4D uniform grid keeps its default" begin
        println("    - 4D uniform grid keeps its default...")
        k = range(0.0, 2.0, length=8)
        vs = Float64[f4(x, y, z, w) for x in k, y in k, z in k, w in k]
        itp = convolution_interpolation((k, k, k, k), vs)
        itp_a4 = convolution_interpolation((k, k, k, k), vs; kernel=:a4)
        for p in points
            @test itp(p...) == itp_a4(p...)
        end
    end

    @testset ":n3 on a 2D grid of a range and a vector" begin
        println("    - :n3 on a 2D grid of a range and a vector...")
        kx = range(0.0, 2.0, length=7)
        ky = [0.0, 0.3, 0.8, 1.2, 1.7, 2.0]
        f2(x, y) = 2.0 - x + 3.0 * y
        vs = Float64[f2(x, y) for x in kx, y in ky]
        itp = convolution_interpolation((kx, ky), vs; kernel=:n3)
        for p in [(0.5, 0.6), (1.3, 1.9), (0.1, 0.2)]
            @test isapprox(itp(p...), f2(p...); atol=1e-12)
        end
    end
end