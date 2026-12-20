println("\n" * "-"^60)
println("Testing derivatives by ForwardDiff...")
println("-"^60)

using ForwardDiff
using StaticArrays

# Runge function in any number of dimensions
fwd_runge(x...) = 1 / (1 + 25 * sum(abs2, x))

# the second derivative of a function of one variable by nested dual numbers
fwd_second(f, x) = ForwardDiff.derivative(y -> ForwardDiff.derivative(f, y), x)

# central difference of a function of one variable
fwd_difference(f, x; step = 1e-5) = (f(x + step) - f(x - step)) / (2 * step)

# bytes allocated by one call with two arguments, after a warm-up call and behind a
# function barrier
function fwd_call_bytes(f, a, b)
    f(a, b)
    return @allocated f(a, b)
end

@testset "ForwardDiff" begin
    xs = range(-1.0, 1.0, length = 201)
    v1 = fwd_runge.(xs)
    v2 = [fwd_runge(a, b) for a in xs, b in xs]
    x = 0.3031
    p = [0.3031, -0.2071]

    @testset "derivatives inside the grid" begin
        println("    - first and second derivatives, gradient and Hessian in 1D to 3D")
        etp1 = convolution_interpolation(xs, v1)
        d1 = convolution_interpolation(etp1; derivative = 1)
        d2 = convolution_interpolation(etp1; derivative = 2)
        @test isapprox(ForwardDiff.derivative(etp1, x), d1(x); rtol = 1e-13)
        @test isapprox(fwd_second(etp1, x), d2(x); rtol = 1e-13)
        @test (@inferred ForwardDiff.derivative(etp1, x)) isa Float64
        # 2D: the calculus operators read the same derivative interpolants
        etp2 = convolution_interpolation((xs, xs), v2)
        f2(q) = etp2(q[1], q[2])
        @test isapprox(ForwardDiff.gradient(f2, p), convolution_gradient(etp2)(p...);
                       rtol = 1e-13)
        @test isapprox(ForwardDiff.hessian(f2, p), convolution_hessian(etp2)(p...);
                       rtol = 1e-13)
        # 3D, lazy, with a kernel chosen per call
        ys = range(-1.0, 1.0, length = 41)
        v3 = [fwd_runge(a, b, c) for a in ys, b in ys, c in ys]
        etp3 = convolution_interpolation((ys, ys, ys), v3; kernel = :b5, lazy = true)
        q3 = [0.3031, -0.2071, 0.1113]
        @test isapprox(ForwardDiff.gradient(q -> etp3(q[1], q[2], q[3]), q3),
                       convolution_gradient(etp3)(q3...); rtol = 1e-13)
    end

    @testset "mixed arguments and broadcasting" begin
        println("    - one dual and one plain argument, integers, broadcast calls")
        etp1 = convolution_interpolation(xs, v1)
        etp2 = convolution_interpolation((xs, xs), v2)
        dx = convolution_interpolation(etp2; derivative = (1, 0))
        dy = convolution_interpolation(etp2; derivative = (0, 1))
        @test isapprox(ForwardDiff.derivative(a -> etp2(a, -0.2071), x), dx(x, -0.2071);
                       rtol = 1e-13)
        @test isapprox(ForwardDiff.derivative(b -> etp2(x, b), -0.2071), dy(x, -0.2071);
                       rtol = 1e-13)
        @test isapprox(ForwardDiff.derivative(a -> etp2(a, 0), x), dx(x, 0.0);
                       rtol = 1e-13)
        # a broadcast call evaluates point by point
        d1 = convolution_interpolation(etp1; derivative = 1)
        points = [0.1, 0.2, 0.3031]
        @test isapprox(ForwardDiff.gradient(q -> sum(etp1.(q)), points), d1.(points);
                       rtol = 1e-13)
        # plain arguments of mixed type are promoted: the same value, without allocating
        @test etp2(x, 0) == etp2(x, 0.0)
        @test fwd_call_bytes(etp2, x, 0) == 0
    end

    @testset "data with components" begin
        println("    - Jacobian of a vector field, derivative of matrix-valued data")
        field = [SVector(fwd_runge(a, b), sin(3 * a) * cos(2 * b)) for a in xs, b in xs]
        etp = convolution_interpolation((xs, xs), field)
        @test isapprox(ForwardDiff.jacobian(q -> etp(q[1], q[2]), p),
                       convolution_jacobian(etp)(p...); rtol = 1e-13)
        matrices = [SMatrix{2,2}(sin(a), a^2, cos(a), a) for a in xs]
        etpm = convolution_interpolation(xs, matrices)
        dm = convolution_interpolation(etpm; derivative = 1)
        result = ForwardDiff.derivative(etpm, x)
        @test result isa SMatrix{2,2,Float64}
        @test isapprox(result, dm(x); rtol = 1e-13)
    end

    @testset "outside the grid" begin
        println("    - the derivative of what each extrapolation rule returns")
        # Flat: constant outside the grid
        flat = convolution_interpolation(xs, v1; extrap = :flat)
        @test ForwardDiff.derivative(flat, 1.3) == 0
        @test ForwardDiff.derivative(flat, -1.25) == 0
        # the other rules against central differences of the interpolant itself
        for rule in (:line, :periodic, :natural)
            etp = convolution_interpolation(xs, v1; extrap = rule)
            for point in (1.3, -1.25)
                @test isapprox(ForwardDiff.derivative(etp, point),
                               fwd_difference(etp, point); atol = 1e-7)
            end
        end
        # 2D: Flat is zero along the dimension in which the point is outside only
        flat2 = convolution_interpolation((xs, xs), v2; extrap = :flat)
        g = ForwardDiff.gradient(q -> flat2(q[1], q[2]), [1.3, 0.2])
        dy = convolution_interpolation(flat2; derivative = (0, 1))
        @test g[1] == 0
        @test isapprox(g[2], dy(1.0, 0.2); rtol = 1e-13)
        # 2D Line at a corner, outside in both dimensions
        line2 = convolution_interpolation((xs, xs), v2; extrap = :line)
        g = ForwardDiff.gradient(q -> line2(q[1], q[2]), [1.3, -1.2])
        @test isapprox(g[1], fwd_difference(a -> line2(a, -1.2), 1.3; step = 1e-4);
                       atol = 1e-6)
        @test isapprox(g[2], fwd_difference(b -> line2(1.3, b), -1.2; step = 1e-4);
                       atol = 1e-6)
        H = ForwardDiff.hessian(q -> line2(q[1], q[2]), [1.3, -1.2])
        @test all(isfinite, H)
        @test isapprox(H[1, 2], H[2, 1]; rtol = 1e-8)
    end

    @testset "where there is no derivative" begin
        println("    - nonuniform grids, kernels without the derivative, :throw outside")
        xn = [u + 0.1 * sin(pi * u) for u in xs]
        nonuniform = convolution_interpolation(xn, fwd_runge.(xn))
        a1 = convolution_interpolation(xs, v1; kernel = :a1)
        a3 = convolution_interpolation(xs, v1; kernel = :a3)
        integral = convolution_interpolation(xs, v1; derivative = -1)
        gaussian = convolution_gaussian(xs, v1, 0.1)
        @test_throws ArgumentError ForwardDiff.derivative(nonuniform, x)
        @test_throws ArgumentError ForwardDiff.derivative(a1, x)
        @test_throws ArgumentError ForwardDiff.derivative(integral, x)
        @test_throws ArgumentError ForwardDiff.derivative(gaussian, x)
        # :a3 has a first derivative and no second
        @test ForwardDiff.derivative(a3, x) isa Float64
        @test_throws ArgumentError fwd_second(a3, x)
        @test_throws DomainError ForwardDiff.derivative(
            convolution_interpolation(xs, v1), 1.3)
    end
end