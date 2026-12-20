println("\n" * "-"^60)
println("Testing vector calculus on interpolants...")
println("-"^60)

using StaticArrays

# Runge function in any number of dimensions, its exact gradient, entry (i, j) of its exact
# Hessian, and its exact Laplacian
calculus_runge(x...) = 1 / (1 + 25 * sum(abs2, x))
calculus_runge_gradient(x...) = map(c -> -50 * c * calculus_runge(x...)^2, x)
calculus_runge_hessian(i, j, x...) = -50 * (i == j) * calculus_runge(x...)^2 +
                                     5000 * x[i] * x[j] * calculus_runge(x...)^3
calculus_runge_laplacian(x...) = -50 * length(x) * calculus_runge(x...)^2 +
                                 5000 * sum(abs2, x) * calculus_runge(x...)^3

# the Runge function on a uniform grid of `n` knots per axis on [-1, 1]^N
function calculus_runge_grid(N::Int, n::Int)
    knots = ntuple(_ -> range(-1.0, 1.0, length = n), N)
    return knots, [calculus_runge(p...) for p in Iterators.product(knots...)]
end

# the derivative orders with one more derivative along each of the dimensions `dims`
calculus_orders(N::Int, dims...) = ntuple(d -> count(==(d), dims), N)

# bytes allocated by one call, after a warm-up call and behind a function barrier
function calculus_call_bytes(f, x::NTuple{N,Float64}) where {N}
    f(x...)
    return @allocated f(x...)
end

@testset "vector calculus" begin
    point = (0.3031, -0.2071, 0.1113)

    @testset "gradient" begin
        println("    - gradient against built derivatives and the exact gradient...")
        cases = ((1, 201, :b7, false), (2, 201, :b7, false), (2, 201, :a3, true),
                 (3, 61, :b5, false))
        for (N, n, kernel, lazy) in cases
            knots, vals = calculus_runge_grid(N, n)
            x = point[1:N]
            itp = convolution_interpolation(knots, vals; kernel = kernel, lazy = lazy)
            grad = @inferred convolution_gradient(itp)
            g = @inferred grad(x...)
            @test g isa SVector{N,Float64}
            for d in 1:N
                built = convolution_interpolation(knots, vals; kernel = kernel, lazy = lazy,
                                                  derivative = calculus_orders(N, d))
                @test g[d] == built(x...)
            end
        end
        # accuracy on the fine 2D grid
        knots, vals = calculus_runge_grid(2, 201)
        itp = convolution_interpolation(knots, vals)
        g = convolution_gradient(itp)(0.3031, -0.2071)
        @test all(isapprox.(Tuple(g), calculus_runge_gradient(0.3031, -0.2071);
                            atol = 1e-8))
        # the gradient of a derivative, and the extrapolation rule applied to the gradient
        dx = convolution_interpolation(knots, vals; derivative = (1, 0), extrap = :flat)
        gdx = convolution_gradient(dx)
        dxx = convolution_interpolation(knots, vals; derivative = (2, 0))
        dxy = convolution_interpolation(knots, vals; derivative = (1, 1))
        @test Tuple(gdx(0.3031, -0.2071)) ==
              (dxx(0.3031, -0.2071), dxy(0.3031, -0.2071))
        @test gdx(1.5, 0.2) == gdx(1.0, 0.2)
        @test_throws DomainError convolution_gradient(itp)(1.5, 0.2)
    end

    @testset "Hessian" begin
        println("    - Hessian against built derivatives, symmetry, the exact Hessian...")
        for (N, n, kernel, lazy) in ((1, 201, :b7, false), (2, 201, :b7, false),
                                     (2, 201, :b5, true), (3, 61, :b5, false))
            knots, vals = calculus_runge_grid(N, n)
            x = point[1:N]
            itp = convolution_interpolation(knots, vals; kernel = kernel, lazy = lazy)
            hess = @inferred convolution_hessian(itp)
            H = @inferred hess(x...)
            @test H isa SMatrix{N,N,Float64}
            @test H == H'
            for i in 1:N, j in 1:N
                built = convolution_interpolation(knots, vals; kernel = kernel, lazy = lazy,
                                                  derivative = calculus_orders(N, i, j))
                @test H[i, j] == built(x...)
            end
        end
        knots, vals = calculus_runge_grid(2, 201)
        H = convolution_hessian(convolution_interpolation(knots, vals))(0.3031, -0.2071)
        @test all(isapprox(H[i, j], calculus_runge_hessian(i, j, 0.3031, -0.2071);
                           atol = 1e-5) for i in 1:2, j in 1:2)
    end

    @testset "Laplacian" begin
        println("    - Laplacian against the Hessian's diagonal, scalar and vector data...")
        for (N, n, kernel) in ((1, 201, :b7), (2, 201, :b7), (3, 61, :b5))
            knots, vals = calculus_runge_grid(N, n)
            x = point[1:N]
            itp = convolution_interpolation(knots, vals; kernel = kernel)
            lap = @inferred convolution_laplacian(itp)
            value = @inferred lap(x...)
            H = convolution_hessian(itp)(x...)
            @test value == sum(H[d, d] for d in 1:N)
        end
        knots, a = calculus_runge_grid(2, 201)
        @test isapprox(convolution_laplacian(convolution_interpolation(knots, a))(
                           0.3031, -0.2071),
                       calculus_runge_laplacian(0.3031, -0.2071); atol = 1e-5)
        # vector data: the Laplacian of each component, in the type of the data
        b = [sin(3 * u) * cos(2 * v) for u in knots[1], v in knots[2]]
        vlap = convolution_laplacian(convolution_interpolation(knots, SVector.(a, b)))
        value = @inferred vlap(0.3031, -0.2071)
        @test value isa SVector{2,Float64}
        for (m, c) in enumerate((a, b))
            scalar = convolution_laplacian(convolution_interpolation(knots, c))
            @test isapprox(value[m], scalar(0.3031, -0.2071); rtol = 1e-9)
        end
    end

    @testset "Jacobian" begin
        println("    - Jacobian of a three-component field in 2D, and in 1D...")
        xs = range(-1.0, 1.0, length = 201)
        fields = ((x, y) -> calculus_runge(x, y), (x, y) -> sin(3 * x) * cos(2 * y),
                  (x, y) -> x * y^2)
        comps = map(f -> [f(a, b) for a in xs, b in xs], fields)
        itp = convolution_interpolation((xs, xs), SVector.(comps...))
        jac = @inferred convolution_jacobian(itp)
        J = @inferred jac(0.3031, -0.2071)
        @test J isa SMatrix{3,2,Float64}
        # row m is the gradient of component m
        for (m, c) in enumerate(comps)
            g = convolution_gradient(convolution_interpolation((xs, xs), c))(0.3031,
                                                                             -0.2071)
            @test all(isapprox.(J[m, :], g; rtol = 1e-11))
        end
        # the polynomial component is reproduced: its derivatives are exact to rounding
        @test isapprox(J[3, 1], 0.2071^2; atol = 1e-12)
        @test isapprox(J[3, 2], 2 * 0.3031 * -0.2071; atol = 1e-12)
        # two components in one dimension: two rows, one column
        itp1 = convolution_interpolation(xs, [SVector(sin(3 * a), a^3) for a in xs])
        @test convolution_jacobian(itp1)(0.3031) isa SMatrix{2,1,Float64}
    end

    @testset "divergence and curl" begin
        println("    - divergence and curl in 2D and 3D against exact values...")
        # 2D: v = (sin(x)cos(y), xy)
        xs = range(-1.0, 1.0, length = 201)
        itp2 = convolution_interpolation((xs, xs),
                                         [SVector(sin(a) * cos(b), a * b)
                                          for a in xs, b in xs])
        x, y = 0.3031, -0.2071
        dvg = @inferred convolution_divergence(itp2)
        curl = @inferred convolution_curl(itp2)
        J = convolution_jacobian(itp2)(x, y)
        @test (@inferred dvg(x, y)) == J[1, 1] + J[2, 2]
        @test (@inferred curl(x, y)) == J[2, 1] - J[1, 2]
        @test isapprox(dvg(x, y), cos(x) * cos(y) + x; atol = 1e-10)
        @test isapprox(curl(x, y), y + sin(x) * sin(y); atol = 1e-10)
        # 3D: v = (yz + sin(x), x^2 z, cos(xy))
        ys = range(-1.0, 1.0, length = 61)
        itp3 = convolution_interpolation((ys, ys, ys),
                                         [SVector(b * c + sin(a), a^2 * c, cos(a * b))
                                          for a in ys, b in ys, c in ys]; kernel = :b5)
        z = 0.1113
        dvg3 = convolution_divergence(itp3)
        curl3 = convolution_curl(itp3)
        J3 = convolution_jacobian(itp3)(x, y, z)
        @test dvg3(x, y, z) == J3[1, 1] + J3[2, 2] + J3[3, 3]
        c3 = @inferred curl3(x, y, z)
        @test c3 isa SVector{3,Float64}
        @test c3 == SVector(J3[3, 2] - J3[2, 3], J3[1, 3] - J3[3, 1], J3[2, 1] - J3[1, 2])
        @test isapprox(dvg3(x, y, z), cos(x); atol = 1e-9)
        exact = (-x * sin(x * y) - x^2, y + y * sin(x * y), 2 * x * z - z)
        @test all(isapprox.(Tuple(c3), exact; atol = 1e-9))
    end

    @testset "what the operators refuse" begin
        println("    - data of the wrong kind, kernels without the derivative, grids...")
        xs = range(-1.0, 1.0, length = 41)
        xn = [u + 0.1 * sin(pi * u) for u in xs]
        v1 = calculus_runge.(xs)
        scalar = convolution_interpolation(xs, v1)
        vector = convolution_interpolation(xs, [SVector(sin(a), a) for a in xs])
        matrix = convolution_interpolation(xs, [SMatrix{2,2}(a, 0.0, 0.0, a^2)
                                                for a in xs])
        three_in_2d = convolution_interpolation((xs, xs), [SVector(a, b, a * b)
                                                           for a in xs, b in xs])
        # scalar operators on data with components, vector operators on scalar data
        @test_throws ArgumentError convolution_gradient(vector)
        @test_throws ArgumentError convolution_hessian(vector)
        @test_throws ArgumentError convolution_jacobian(scalar)
        @test_throws ArgumentError convolution_jacobian(matrix)
        @test_throws ArgumentError convolution_divergence(scalar)
        @test_throws ArgumentError convolution_curl(scalar)
        # component counts and dimensions
        @test_throws ArgumentError convolution_divergence(three_in_2d)
        @test_throws ArgumentError convolution_curl(three_in_2d)
        @test_throws ArgumentError convolution_curl(vector)
        # kernels without the derivative
        a1 = convolution_interpolation(xs, v1; kernel = :a1)
        a3 = convolution_interpolation(xs, v1; kernel = :a3)
        b5_d2 = convolution_interpolation(xs, v1; kernel = :b5, derivative = 2)
        @test_throws ArgumentError convolution_gradient(a1)
        @test_throws ArgumentError convolution_hessian(a3)
        @test_throws ArgumentError convolution_laplacian(a3)
        @test_throws ArgumentError convolution_hessian(b5_d2)
        # interpolants that cannot share their coefficients
        nonuniform = convolution_interpolation(xn, calculus_runge.(xn))
        integral = convolution_interpolation(xs, v1; derivative = -1)
        @test_throws ArgumentError convolution_gradient(nonuniform)
        @test_throws ArgumentError convolution_gradient(integral)
    end

    @testset "display and allocations" begin
        println("    - one-line display, and calls that do not allocate...")
        knots, vals = calculus_runge_grid(2, 41)
        itp = convolution_interpolation(knots, vals)
        field = convolution_interpolation(knots, [SVector(a * b, a - b^2)
                                                  for a in knots[1], b in knots[2]])
        @test sprint(show, convolution_gradient(itp)) ==
              "ConvolutionGradient of a 2D convolution interpolant"
        @test sprint(show, convolution_hessian(itp)) ==
              "ConvolutionHessian of a 2D convolution interpolant"
        @test sprint(show, convolution_laplacian(itp)) ==
              "ConvolutionLaplacian of a 2D convolution interpolant"
        @test sprint(show, convolution_jacobian(field)) ==
              "ConvolutionJacobian of a 2D convolution interpolant"
        @test sprint(show, convolution_divergence(field)) ==
              "ConvolutionDivergence of a 2D convolution interpolant"
        @test sprint(show, convolution_curl(field)) ==
              "ConvolutionCurl of a 2D convolution interpolant"
        x = (0.3031, -0.2071)
        for operator in (convolution_gradient(itp), convolution_hessian(itp),
                         convolution_laplacian(itp), convolution_jacobian(field),
                         convolution_divergence(field), convolution_curl(field))
            @test calculus_call_bytes(operator, x) == 0
        end
    end
end