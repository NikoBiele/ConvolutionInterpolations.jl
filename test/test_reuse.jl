println("\n" * "-"^60)
println("Testing interpolants at another derivative order...")
println("-"^60)

using StaticArrays

# Runge function in any number of dimensions
reuse_runge(x...) = 1 / (1 + 25 * sum(abs2, x))

@testset "derivative order of an existing interpolant" begin

    @testset "equal to interpolants built from the data" begin
        println("    - derivative orders 0 to 3 in 1D, tuples of orders in 2D...")
        xs = range(-1.0, 1.0, length = 101)
        v1 = reuse_runge.(xs)
        itp = convolution_interpolation(xs, v1)
        for k in 0:3
            other = convolution_interpolation(itp; derivative = k)
            built = convolution_interpolation(xs, v1; derivative = k)
            @test other(0.3031) == built(0.3031)
            # the coefficients are the same array, not a copy
            @test other.itp.coefs === itp.itp.coefs
        end
        # 2D, lazy, starting from a derivative: interior and boundary cells
        v2 = [reuse_runge(a, b) for a in xs, b in xs]
        start = convolution_interpolation((xs, xs), v2; derivative = (1, 0), lazy = true)
        other = convolution_interpolation(start; derivative = (0, 2))
        built = convolution_interpolation((xs, xs), v2; derivative = (0, 2), lazy = true)
        @test other(0.3031, -0.2071) == built(0.3031, -0.2071)
        @test other(-0.9993, 0.9993) == built(-0.9993, 0.9993)
        # the interpolant without the extrapolation wrapper
        bare = convolution_interpolation(itp.itp; derivative = 1)
        @test bare isa ConvolutionInterpolation
        @test bare(0.3031) == convolution_interpolation(xs, v1; derivative = 1)(0.3031)
        # vector data
        vv = [SVector(reuse_runge(a), sin(3 * a)) for a in xs]
        @test convolution_interpolation(convolution_interpolation(xs, vv);
                                        derivative = 1)(0.3031) ==
              convolution_interpolation(xs, vv; derivative = 1)(0.3031)
    end

    @testset "extrapolation rule of an existing interpolant" begin
        println("    - changing the rule, with and without a new derivative order...")
        xs = range(-1.0, 1.0, length = 101)
        v1 = reuse_runge.(xs)
        itp = convolution_interpolation(xs, v1)
        for rule in (:flat, :line, :periodic)
            built = convolution_interpolation(xs, v1; extrap = rule)
            @test convolution_interpolation(itp; extrap = rule)(1.5) == built(1.5)
            built_d1 = convolution_interpolation(xs, v1; extrap = rule, derivative = 1)
            @test convolution_interpolation(itp; extrap = rule, derivative = 1)(1.5) ==
                  built_d1(1.5)
        end
        # without the keyword the rule is kept
        flat = convolution_interpolation(xs, v1; extrap = :flat)
        @test convolution_interpolation(flat; derivative = 1)(1.5) ==
              convolution_interpolation(xs, v1; extrap = :flat, derivative = 1)(1.5)
        @test_throws DomainError convolution_interpolation(itp; derivative = 1)(1.5)
    end

    @testset "what cannot share its coefficients" begin
        println("    - nonuniform grids, antiderivatives, order limits, :natural...")
        xs = range(-1.0, 1.0, length = 41)
        xn = [u + 0.1 * sin(pi * u) for u in xs]
        v1 = reuse_runge.(xs)
        itp = convolution_interpolation(xs, v1)
        nonuniform = convolution_interpolation(xn, reuse_runge.(xn))
        integral = convolution_interpolation(xs, v1; derivative = -1)
        gaussian = convolution_gaussian(xs, v1, 0.1)
        @test_throws ArgumentError convolution_interpolation(nonuniform; derivative = 1)
        @test_throws ArgumentError convolution_interpolation(integral; derivative = 0)
        @test_throws ArgumentError convolution_interpolation(gaussian; derivative = 1)
        @test_throws ArgumentError convolution_interpolation(itp; derivative = -1)
        @test_throws ArgumentError convolution_interpolation(itp; derivative = 6)
        @test_throws ArgumentError convolution_interpolation(itp; extrap = :natural)
    end

    @testset "raising one order is type stable" begin
        println("    - the type of the raised interpolant follows from its argument...")
        xs = range(-1.0, 1.0, length = 41)
        v2 = [reuse_runge(a, b) for a in xs, b in xs]
        base = convolution_interpolation((xs, xs), v2).itp
        raise = ConvolutionInterpolations._raise_derivative
        dx = @inferred raise(base, Val(1))
        dxy = @inferred raise(dx, Val(2))
        @test dxy(0.3031, -0.2071) ==
              convolution_interpolation((xs, xs), v2; derivative = (1, 1))(0.3031, -0.2071)
    end
end