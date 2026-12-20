println("\n" * "-"^60)
println("Testing axes of different types and lazy method selection...")
println("-"^60)

# a uniform grid on [0, 1]^N with `n` knots per axis, all ranges except axis `vector_axis`,
# which is a `Vector` (0 for ranges only)
function mixed_type_knots(N::Int, n::Int, vector_axis::Int)
    axis = range(0.0, 1.0, length = n)
    return ntuple(d -> d == vector_axis ? collect(axis) : axis, N)
end

# the sum of the coordinates at every grid point: a linear function, which every kernel
# from :a1 up reproduces to rounding, ghost values included
coordinate_sum(knots) = [sum(p) for p in Iterators.product(knots...)]

@testset "axis types and method selection" begin

    @testset "axes of different types in one grid" begin
        println("    - a Vector axis among range axes, 2D to 4D, eager and lazy...")
        x = (0.1, 0.2, 0.3, 0.4)
        sizes = (0, 21, 15, 11)
        for N in 2:4, vector_axis in 1:N, kernel in (:a1, :a3, :b5), lazy in (false, true)
            point = x[1:N]
            knots = mixed_type_knots(N, sizes[N], vector_axis)
            itp = convolution_interpolation(knots, coordinate_sum(knots); kernel = kernel,
                                            lazy = lazy)
            # the same grid with ranges on every axis
            ranges = mixed_type_knots(N, sizes[N], 0)
            ref = convolution_interpolation(ranges, coordinate_sum(ranges); kernel = kernel,
                                            lazy = lazy)
            @test isapprox(itp(point...), sum(point); atol = 1e-12)
            @test isapprox(itp(point...), ref(point...); atol = 1e-12)
        end
    end

    @testset "axes of different types with a kernel per axis" begin
        println("    - a Vector axis with different kernels per axis, 2D to 4D...")
        x = (0.1, 0.2, 0.3, 0.4)
        cases = ((2, (:a1, :b5)), (3, (:b5, :a3, :b5)), (4, (:a3, :a3, :b5, :a3)))
        for (N, kernels) in cases, vector_axis in 1:N
            point = x[1:N]
            knots = mixed_type_knots(N, 11, vector_axis)
            itp = convolution_interpolation(knots, coordinate_sum(knots); kernel = kernels,
                                            lazy = false)
            @test isapprox(itp(point...), sum(point); atol = 1e-12)
        end
    end

    @testset "3D lazy low-order kernels have their own methods" begin
        println("    - method selection and values of 3D lazy :a0 and :a1...")
        knots = ntuple(_ -> range(-1.0, 1.0, length = 21), 3)
        vals = [1 / (1 + 25 * sum(abs2, p)) for p in Iterators.product(knots...)]
        point = (0.3031, -0.2071, 0.1113)
        call = Tuple{Float64,Float64,Float64}
        build(kernel, lazy) = convolution_interpolation(knots, vals; kernel = kernel,
                                                        lazy = lazy).itp
        # nearest, linear and the general lazy evaluation are three different methods
        selected = map(k -> which(build(k, true), call), (:a0, :a1, :b5))
        @test length(unique(selected)) == 3
        # and the low-order lazy values are the eager ones
        for kernel in (:a0, :a1)
            @test isapprox(build(kernel, true)(point...), build(kernel, false)(point...);
                           rtol = 1e-13)
        end
    end
end