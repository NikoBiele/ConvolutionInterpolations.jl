println("\n" * "-"^60)
println("Testing the closed-form nonuniform kernels :n4 to :n9 and :c7 to :c13...")
println("-"^60)

# Knots on [-1, 1] with `n` intervals, every interior knot moved by up to 40 % of the
# spacing, the same on every Julia version
function knot_weight_jittered_axis(n::Int)
    h = 2 / n
    shift = 0.8 .* (stable_rand(71, n + 1) .- 0.5)
    shift[1] = 0
    shift[end] = 0
    return [-1 + h * (i - 1 + shift[i]) for i in 1:n+1]
end

# Knots on [-1, 1] that gather at both ends
knot_weight_cosine_axis(n::Int) = [-cos(pi * i / n) for i in 0:n]

# Knots on [-1, 1] whose spacing alternates between one and three units
function knot_weight_alternating_axis(n::Int)
    widths = [isodd(i) ? 1.0 : 3.0 for i in 1:n]
    positions = [0.0; cumsum(widths)]
    return -1 .+ 2 .* positions ./ positions[end]
end

const knot_weight_axis_functions = (knot_weight_jittered_axis, knot_weight_cosine_axis,
                                    knot_weight_alternating_axis)

knot_weight_axes(n::Int) = map(axis -> axis(n), knot_weight_axis_functions)

# The test function
knot_weight_runge(t) = 1 / (1 + 25 * t^2)

# Derivative of order `q` of t^degree
function knot_weight_monomial(t, degree::Int, q::Int)
    if q > degree
        return zero(t)
    end
    return prod(degree - r for r in 0:q-1; init = 1) * t^(degree - q)
end

@testset "nonuniform kernels :n4, :n5, :n7, :n9, :c7, :c9 and :c13" begin

    # kernel, degree it reproduces, highest derivative, which is also the number of
    # continuous derivatives
    kernels = ((:n4, 3, 1), (:n5, 5, 2), (:n7, 7, 3), (:n9, 9, 4), (:c7, 7, 4),
               (:c9, 9, 5), (:c13, 13, 8))
    # those that equal their uniform kernel on a uniform grid
    kernels_equal_on_uniform = filter(entry -> !(entry[1] in (:n7, :n9)), kernels)

    @testset "polynomial reproduction" begin
        println("    - polynomials up to the degree of the kernel, with derivatives...")
        points = range(big(-1), big(1), length = 101)
        for (kernel, degree, max_order) in kernels, axis in knot_weight_axes(24)
            x = big.(axis)
            for power in 0:degree, q in 0:max_order
                itp = convolution_interpolation(x, x .^ power; kernel = kernel,
                                                derivative = q)
                largest = maximum(abs(itp(t) - knot_weight_monomial(t, power, q))
                                  for t in points)
                # the highest derivatives of :c13 amplify the rounding the most
                @test largest < 1e-50
            end
        end
        # the next degree is not reproduced
        x = big.(knot_weight_jittered_axis(24))
        for (kernel, degree, _) in kernels
            itp = convolution_interpolation(x, x .^ (degree + 1); kernel = kernel)
            @test maximum(abs(itp(t) - t^(degree + 1)) for t in points) > 1e-12
        end
    end

    @testset "uniform grids" begin
        println("    - the weights on uniform knots are those of the uniform kernels...")
        CI = ConvolutionInterpolations
        x = collect(BigFloat, 0:15)
        for (kernel, _, max_order) in kernels_equal_on_uniform, q in 0:max_order
            tables = CI.precompute_nonuniform_b_all(x, kernel, q)[1]
            uniform = CI.precompute_uniform_b_all(x, kernel, q)[1]
            @test all(maximum(abs, tables[k] - uniform[k]) < 1e-65 for k in 1:15)
        end
        println("    - and approach them as the knots become uniform...")
        for (kernel, _, _) in kernels_equal_on_uniform
            uniform = CI.precompute_uniform_b_all(collect(0.0:15.0), kernel, 0)[1][8]
            shift = stable_rand(72, 16) .- 0.5
            differences = map((1e-3, 1e-6)) do size
                nearly = collect(0.0:15.0) .+ size .* shift
                table = CI.precompute_nonuniform_b_all(nearly, kernel, 0)[1][8]
                maximum(abs, table - uniform)
            end
            @test differences[1] < 1e-1
            @test differences[2] < 1e-4
        end
    end

    @testset "continuity at the knots" begin
        println("    - the derivatives from both sides of every knot...")
        offset = big(1e-60)
        for (kernel, _, max_order) in kernels, axis in knot_weight_axes(24)
            x = big.(axis)
            for q in 0:max_order
                itp = convolution_interpolation(x, knot_weight_runge.(x); kernel = kernel,
                                                derivative = q)
                jump = maximum(abs(itp(knot + offset) - itp(knot - offset))
                               for knot in x[2:end-1])
                @test jump < 1e-30
            end
        end
    end

    @testset "rounding" begin
        println("    - Float64 against BigFloat on the same knots and values...")
        points = range(-1, 1, length = 1001)
        for (kernel, _, _) in kernels, axis in knot_weight_axes(320)
            # the weights of :c13 are the largest
            tolerance = kernel == :c13 ? 1e-14 : 3e-15
            values = knot_weight_runge.(axis)
            itp = convolution_interpolation(axis, values; kernel = kernel)
            reference = convolution_interpolation(big.(axis), big.(values); kernel = kernel)
            @test maximum(abs(itp(t) - reference(big(t))) for t in points) <
                  tolerance
        end
    end

    @testset "convergence" begin
        println("    - the order on the Runge function from 160 to 320 intervals...")
        points = range(-1, 1, length = 2001)
        for (kernel, lowest_order) in ((:n4, 3.0), (:n5, 5.0), (:n7, 7.0), (:n9, 9.0),
                                       (:c7, 7.0), (:c9, 9.0))
            for axis in knot_weight_axis_functions
                errors = map((160, 320)) do n
                    x = axis(n)
                    itp = convolution_interpolation(x, knot_weight_runge.(x);
                                                    kernel = kernel)
                    maximum(abs(itp(t) - knot_weight_runge(t)) for t in points)
                end
                order = log2(errors[1] / errors[2])
                println("      ", kernel, ", ", axis, ": order ",
                        round(order, digits = 1))
                @test order > lowest_order
            end
        end
    end

    @testset "convergence of :c13" begin
        # in BigFloat, since :c13 reaches rounding in Float64 on these grids
        println("    - the order of :c13 from 160 to 320 intervals, in BigFloat...")
        points = range(big(-1), big(1), length = 801)
        for axis in knot_weight_axis_functions
            errors = map((160, 320)) do n
                x = big.(axis(n))
                itp = convolution_interpolation(x, knot_weight_runge.(x); kernel = :c13)
                maximum(abs(itp(t) - knot_weight_runge(t)) for t in points)
            end
            order = log2(errors[1] / errors[2])
            println("      :c13, ", axis, ": order ", round(Float64(order), digits = 1))
            @test order > 12
        end
    end

    @testset "several dimensions and Float32" begin
        println("    - a nonuniform and a uniform axis, a kernel per axis, Float32...")
        x = knot_weight_jittered_axis(20)
        y = range(-1, 1, length = 21)
        z = [a^3 * b^5 for a in x, b in y]
        itp = convolution_interpolation((x, y), z; kernel = (:a4, :b5))
        slope = convolution_interpolation((x, y), z; kernel = (:a4, :b5),
                                          derivative = (1, 1))
        points = range(-0.97, 0.97, length = 23)
        @test maximum(abs(itp(a, b) - a^3 * b^5) for a in points, b in points) < 1e-12
        @test maximum(abs(slope(a, b) - 15 * a^2 * b^4)
                      for a in points, b in points) < 1e-10

        # :b7 and :b9 have their nonuniform forms on the uniform axis too, and reproduce
        # their full degree there
        z = [a^7 * b^9 for a in x, b in y]
        itp = convolution_interpolation((x, y), z; kernel = (:b7, :b9))
        @test maximum(abs(itp(a, b) - a^7 * b^9) for a in points, b in points) < 1e-11

        # :c7 and :c9 are the same kernel on both axes, up to their highest derivative
        itp = convolution_interpolation((x, y), z; kernel = (:c7, :c9))
        @test maximum(abs(itp(a, b) - a^7 * b^9) for a in points, b in points) < 1e-11
        slope = convolution_interpolation((x, y), z; kernel = (:c7, :c9),
                                          derivative = (4, 5))
        exact(a, b) = knot_weight_monomial(a, 7, 4) * knot_weight_monomial(b, 9, 5)
        largest = maximum(abs(exact(a, b)) for a in points, b in points)
        @test maximum(abs(slope(a, b) - exact(a, b))
                      for a in points, b in points) < 1e-4 * largest

        x32 = Float32.(x)
        for (kernel, _, _) in kernels
            itp32 = convolution_interpolation(x32, x32 .^ 3; kernel = kernel)
            @test itp32(0.3f0) isa Float32
            @test isapprox(itp32(0.3f0), 0.3f0^3; atol = 1f-5)
        end
    end

    @testset "scattered fit on a uniform and a nonuniform axis" begin
        println("    - an exact fit passes through its data...")
        # the fit and the interpolant have to take the same weights on both axes
        points = [stable_rand(73, 60)'; stable_rand(74, 60)']
        values = [sin(3 * a) * cos(2 * b) for (a, b) in eachcol(points)]
        # on fewer knots, the wide kernels cannot pass through all 60 points
        axes = (collect(range(0, 1, length = 18)), [(i / 17)^1.3 for i in 0:17])
        for kernel in (:b5, :b7, :c7, :c9)
            knots, grid_values, _ = fit_scattered(points, values; mode = :exact,
                                                  grid = axes, kernel = kernel,
                                                  solver = :qr)
            itp = convolution_interpolation(knots, grid_values; kernel = kernel)
            residual = maximum(abs(itp(points[1, i], points[2, i]) - values[i])
                               for i in 1:60)
            @test residual < 1e-9
        end
    end
end