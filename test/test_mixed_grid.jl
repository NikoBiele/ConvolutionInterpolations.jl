println("\n" * "-"^60)
println("Testing grids with one uniform and one nonuniform axis...")
println("-"^60)

# Away from its ends, the uniform axis of a mixed grid uses the same weights as a uniform 1D
# grid. The weights of the nonuniform axis sum to one, so for data that vary along the
# uniform axis only, the mixed interpolant equals the uniform 1D one to rounding.

# the Runge function on [-1, 1]
mixed_grid_runge(y) = 1 / (1 + 25 * y^2)

# a nonuniform axis on [0, 1]
function mixed_grid_axis(n)
    return collect(range(0.0, 1.0, length = n)) .^ 1.2
end

# the largest difference between the mixed and the 1D interpolant over `points`, relative to
# the largest 1D value. `uniform_axis` is the axis of the 2D grid that is uniform.
function mixed_grid_difference(x, y, points, kernel, order, uniform_axis)
    line = mixed_grid_runge.(y)
    reference = convolution_interpolation(y, line; kernel = kernel, derivative = order)
    if uniform_axis == 1
        data = [v for v in line, _ in x]
        itp = convolution_interpolation((y, x), data; kernel = kernel,
                                        derivative = (order, 0))
        computed = [itp(p, x[8] + (x[9] - x[8]) / 3) for p in points]
    else
        data = [v for _ in x, v in line]
        itp = convolution_interpolation((x, y), data; kernel = kernel,
                                        derivative = (0, order))
        computed = [itp(x[8] + (x[9] - x[8]) / 3, p) for p in points]
    end
    exact = [reference(p) for p in points]
    return maximum(abs.(computed .- exact)) / maximum(abs.(exact))
end

@testset "mixed uniform and nonuniform axes" begin

    @testset "every derivative order along the uniform axis, kernel $kernel" for
                                                kernel in (:b5, :b7, :b9, :b11, :b13)
        println("    - every derivative order along the uniform axis, ", kernel, "...")
        x = mixed_grid_axis(21)
        y = range(-1.0, 1.0, length = 41)
        # points whose stencils stay clear of the ghost points of the widest kernel
        points = range(-0.39, 0.38, length = 29)
        max_order = ConvolutionInterpolations._max_derivative_order(kernel, false)
        for order in 0:max_order, uniform_axis in (1, 2)
            @test mixed_grid_difference(x, y, points, kernel, order, uniform_axis) < 1e-9
        end
    end

    @testset "the data are reproduced at the knots" begin
        println("    - the data are reproduced at the knots...")
        x = mixed_grid_axis(11)
        # the first spacing of some of these axes is rounded, of others it is exact
        for first_knot in 0:20, spacing in (5, 10, 20)
            y = [(first_knot + spacing * k) / 100 for k in 0:10]
            data = [a + mixed_grid_runge(b) for a in x, b in y]
            itp = convolution_interpolation((x, y), data; kernel = :b5)
            values = [itp(a, b) for a in x, b in y]
            @test maximum(abs.(values .- data)) < 1e-12
        end
    end

    @testset "BigFloat weights along the uniform axis" begin
        println("    - BigFloat weights along the uniform axis...")
        setprecision(BigFloat, 256) do
            x = BigFloat.(mixed_grid_axis(15))
            y = range(BigFloat(-1), BigFloat(1), length = 33)
            points = [BigFloat(k) / 7 for k in -2:2]
            for order in (0, 1), uniform_axis in (1, 2)
                @test mixed_grid_difference(x, y, points, :b5, order, uniform_axis) < 1e-40
            end
        end
    end
end