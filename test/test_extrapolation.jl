println("\n" * "-"^60)
println("Testing uniform grid extrapolations for direct and fast kernels for 1D, 2D, 3D, " *
        "4D...")
println("-"^60)

N = 5 # number of samples in each dimension
tolerance = 1e-6 # tight tolerance
# test all kernels
kernels = [:a1, :a3, :b5]
# , :a4, :a5, :a7, :b7, :b9, :b11 :b13] # only test kernels with separate dispatch
bc = :linear # control kernel boundary conditions

### 1D
@testset "1D direct kernels" begin
    for kernel in kernels
        println("    - 1D direct kernel: ", kernel)
        range_1d = range(0.0, stop=1.0, length=N)
        vals_1d_linear = range(0.0, stop=1.0, length=N)
        
        # extrapolation
        etp_1d_linear = convolution_interpolation(range_1d, vals_1d_linear; kernel=kernel,
                                                  bc=bc, extrap=:line)
        @test etp_1d_linear.([-0.2, -0.1, 1.1, 1.2]) ≈
            [-0.2, -0.1, 1.1, 1.2]  atol=tolerance
        etp_1d_flat = convolution_interpolation(range_1d, vals_1d_linear; kernel=kernel,
                                                bc=bc, extrap=:flat)
        @test etp_1d_flat.([-0.2, -0.1, 1.1, 1.2]) ≈ [0.0, 0.0, 1.0, 1.0]  atol=tolerance
        etp_1d_natural = convolution_interpolation(range_1d, vals_1d_linear; kernel=kernel,
                                                   bc=bc, extrap=:natural)
        @test etp_1d_natural.([-0.2, -0.1, 1.1, 1.2]) ≈
            [-0.2, -0.1, 1.1, 1.2]  atol=tolerance
    end
end
@testset "1D fast kernels" begin
    for kernel in kernels
        println("    - 1D fast kernel: ", kernel)
        range_1d = range(0.0, stop=1.0, length=N)
        vals_1d_linear = range(0.0, stop=1.0, length=N)

        # extrapolation
        etp_1d_linear = convolution_interpolation(range_1d, vals_1d_linear; kernel=kernel,
                                                  fast=true, bc=bc, extrap=:line)
        @test etp_1d_linear.([-0.2, -0.1, 1.1, 1.2]) ≈
            [-0.2, -0.1, 1.1, 1.2]  atol=tolerance
        etp_1d_flat = convolution_interpolation(range_1d, vals_1d_linear; kernel=kernel,
                                                fast=true, bc=bc, extrap=:flat)
        @test etp_1d_flat.([-0.2, -0.1, 1.1, 1.2]) ≈ [0.0, 0.0, 1.0, 1.0]  atol=tolerance
        etp_1d_natural = convolution_interpolation(range_1d, vals_1d_linear; kernel=kernel,
                                                   fast=true, bc=bc, extrap=:natural)
        @test etp_1d_natural.([-0.2, -0.1, 1.1, 1.2]) ≈
            [-0.2, -0.1, 1.1, 1.2]  atol=tolerance
    end
end

### 2D
@testset "2D direct kernels" begin
    for kernel in kernels
        println("    - 2D direct kernel: ", kernel)
        range_2d = range(0.0, stop=1.0, length=N)
        f_2d_linear(i,j) = (i-1)/(N-1)+(j-1)/(N-1)
        vals_2d_linear = [f_2d_linear(i,j) for i in 1:N, j in 1:N]
            
        # extrapolation
        etp_2d_linear = convolution_interpolation((range_2d, range_2d),
                                                  vals_2d_linear; kernel=kernel, bc=bc,
                                                  extrap=:line)
        @test [etp_2d_linear(i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.4, -0.2, 2.2, 2.4]  atol=tolerance
        etp_2d_flat = convolution_interpolation((range_2d, range_2d,),
                                                vals_2d_linear; kernel=kernel, bc=bc,
                                                extrap=:flat)
        @test [etp_2d_flat(i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [0.0, 0.0, 2.0, 2.0]  atol=tolerance
        etp_2d_natural = convolution_interpolation((range_2d, range_2d),
                                                   vals_2d_linear; kernel=kernel, bc=bc,
                                                   extrap=:natural)
        @test [etp_2d_natural(i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.4, -0.2, 2.2, 2.4]  atol=tolerance
    end
end
@testset "2D fast kernels" begin
    for kernel in kernels
        println("    - 2D fast kernel: ", kernel)
        range_2d = range(0.0, stop=1.0, length=N)
        f_2d_linear(i,j) = (i-1)/(N-1)+(j-1)/(N-1)
        vals_2d_linear = [f_2d_linear(i,j) for i in 1:N, j in 1:N]
            
        # extrapolation
        etp_2d_linear = convolution_interpolation((range_2d, range_2d),
                                                  vals_2d_linear; kernel=kernel, fast=true,
                                                  bc=bc, extrap=:line)
        @test [etp_2d_linear(i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.4, -0.2, 2.2, 2.4]  atol=tolerance
        etp_2d_flat = convolution_interpolation((range_2d, range_2d,),
                                                vals_2d_linear; kernel=kernel, fast=true,
                                                bc=bc, extrap=:flat)
        @test [etp_2d_flat(i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [0.0, 0.0, 2.0, 2.0]  atol=tolerance
        etp_2d_natural = convolution_interpolation((range_2d, range_2d),
                                                   vals_2d_linear; kernel=kernel, fast=true,
                                                   bc=bc, extrap=:natural)
        @test [etp_2d_natural(i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.4, -0.2, 2.2, 2.4]  atol=tolerance
    end
end

### 3D
@testset "3D direct kernels" begin
    for kernel in kernels
        println("    - 3D direct kernel: ", kernel)
        range_3d = range(0.0, stop=1.0, length=N)
        f_3d_linear(i,j,k) = (i-1)/(N-1)+(j-1)/(N-1)+(k-1)/(N-1)
        vals_3d_linear = Array{Float64}(undef, N, N, N)
        for i in 1:N, j in 1:N, k in 1:N
            vals_3d_linear[i,j,k] = f_3d_linear(i,j,k)
        end

        # extrapolation
        etp_3d_linear = convolution_interpolation((range_3d, range_3d, range_3d),
                                                  vals_3d_linear; kernel=kernel, bc=bc,
                                                  extrap=:line)
        @test isapprox([etp_3d_linear(i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]],
                       [-0.6, -0.3, 3.3, 3.6], atol=1e-3)  atol=tolerance
        etp_3d_flat = convolution_interpolation((range_3d, range_3d, range_3d),
                                                vals_3d_linear; kernel=kernel, bc=bc,
                                                extrap=:flat)
        @test [etp_3d_flat(i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [0.0, 0.0, 3.0, 3.0]  atol=tolerance
        etp_3d_natural = convolution_interpolation((range_3d, range_3d, range_3d),
                                                   vals_3d_linear; kernel=kernel, bc=bc,
                                                   extrap=:natural)
        @test isapprox([etp_3d_natural(i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]],
                       [-0.6, -0.3, 3.3, 3.6], atol=1e-3)  atol=tolerance
    end
end
@testset "3D fast kernels" begin
    for kernel in kernels
        println("    - 3D fast kernel: ", kernel)
        range_3d = range(0.0, stop=1.0, length=N)
        f_3d_linear(i,j,k) = (i-1)/(N-1)+(j-1)/(N-1)+(k-1)/(N-1)
        vals_3d_linear = Array{Float64}(undef, N, N, N)
        for i in 1:N, j in 1:N, k in 1:N
            vals_3d_linear[i,j,k] = f_3d_linear(i,j,k)
        end

        # extrapolation
        etp_3d_linear = convolution_interpolation((range_3d, range_3d, range_3d),
                                                  vals_3d_linear; kernel=kernel, fast=true,
                                                  bc=bc, extrap=:line)
        @test isapprox([etp_3d_linear(i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]],
                       [-0.6, -0.3, 3.3, 3.6], atol=1e-3)  atol=tolerance
        etp_3d_flat = convolution_interpolation((range_3d, range_3d, range_3d),
                                                vals_3d_linear; kernel=kernel, fast=true,
                                                bc=bc, extrap=:flat)
        @test [etp_3d_flat(i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [0.0, 0.0, 3.0, 3.0]  atol=tolerance
        etp_3d_natural = convolution_interpolation((range_3d, range_3d, range_3d),
                                                   vals_3d_linear; kernel=kernel, fast=true,
                                                   bc=bc, extrap=:natural)
        @test isapprox([etp_3d_natural(i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]],
                       [-0.6, -0.3, 3.3, 3.6], atol=1e-3)  atol=tolerance
    end
end

### 4D
@testset "4D direct kernels" begin
    for kernel in kernels
        println("    - 4D direct kernel: ", kernel)
        range_4d = range(0.0, stop=1.0, length=N)
        f_4d_linear(i,j,k,l) = (i-1)/(N-1)+(j-1)/(N-1)+(k-1)/(N-1)+(l-1)/(N-1)
        vals_4d_linear = Array{Float64}(undef, N, N, N, N)
        for i in 1:N, j in 1:N, k in 1:N, l in 1:N
            vals_4d_linear[i,j,k,l] = f_4d_linear(i,j,k,l)
        end

        # test extrapolation bc
        etp_4d_linear = convolution_interpolation((range_4d, range_4d, range_4d, range_4d),
                                                  vals_4d_linear; kernel=kernel, bc=bc,
                                                  extrap=:line)
        @test [etp_4d_linear( i, i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.8, -0.4, 4.4, 4.8]  atol=tolerance
        etp_4d_flat = convolution_interpolation((range_4d, range_4d, range_4d, range_4d),
                                                vals_4d_linear; kernel=kernel, bc=bc,
                                                extrap=:flat)
        @test [etp_4d_flat( i, i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [0.0, 0.0, 4.0, 4.0]  atol=tolerance
        etp_4d_natural = convolution_interpolation((range_4d, range_4d, range_4d, range_4d),
                                                   vals_4d_linear; kernel=kernel, bc=bc,
                                                   extrap=:natural)
        @test [etp_4d_natural( i, i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.8, -0.4, 4.4, 4.8]  atol=tolerance
    end
end
@testset "4D fast kernels" begin
    for kernel in kernels
        println("    - 4D fast kernel: ", kernel)
        range_4d = range(0.0, stop=1.0, length=N)
        f_4d_linear(i,j,k,l) = (i-1)/(N-1)+(j-1)/(N-1)+(k-1)/(N-1)+(l-1)/(N-1)
        vals_4d_linear = Array{Float64}(undef, N, N, N, N)
        for i in 1:N, j in 1:N, k in 1:N, l in 1:N
            vals_4d_linear[i,j,k,l] = f_4d_linear(i,j,k,l)
        end
            
        # test extrapolation bc
        etp_4d_linear = convolution_interpolation((range_4d, range_4d, range_4d, range_4d),
                                                  vals_4d_linear; kernel=kernel, fast=true,
                                                  bc=bc, extrap=:line)
        @test [etp_4d_linear( i, i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.8, -0.4, 4.4, 4.8]  atol=tolerance
        etp_4d_flat = convolution_interpolation((range_4d, range_4d, range_4d, range_4d),
                                                vals_4d_linear; kernel=kernel, fast=true,
                                                bc=bc, extrap=:flat)
        @test [etp_4d_flat( i, i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [0.0, 0.0, 4.0, 4.0]  atol=tolerance
        etp_4d_natural = convolution_interpolation((range_4d, range_4d, range_4d, range_4d),
                                                   vals_4d_linear; kernel=kernel, fast=true,
                                                   bc=bc, extrap=:natural)
        @test [etp_4d_natural( i, i, i, i) for i in [-0.2, -0.1, 1.1, 1.2]] ≈
            [-0.8, -0.4, 4.4, 4.8]  atol=tolerance
    end
end

### where the rules start: the ends of the data, on uniform and nonuniform grids
@testset "extrapolation starts at the ends of the data" begin
    println("    - extrapolation bounds on uniform and nonuniform grids...")
    n = 41
    uniform = range(0.0, 1.0, length = n)
    # nonuniform knots on [0, 1]: uniform spacing with every interior knot moved by up to
    # 15 % of it, the same on every Julia version
    nonuniform = [(j - 1) / (n - 1) for j in 1:n]
    for j in 2:n-1
        nonuniform[j] += 0.3 / (n - 1) * (vdc(j, 2) - 0.5)
    end
    # a quarter of a grid spacing: a point this far outside the data is outside the grid
    out = 0.25 / (n - 1)
    cases = ((uniform, :a1), (uniform, :a3), (uniform, :b5), (uniform, :b7),
             (nonuniform, :a0), (nonuniform, :a1), (nonuniform, :n3), (nonuniform, :b5),
             (nonuniform, :b7))
    for (grid, kernel) in cases
        # linear data, which every kernel but :a0 reproduces
        data = [2 * t + 1 for t in grid]
        lo = first(grid)
        hi = last(grid)

        # the bounds are the first and the last data knot, and the data are met there
        thrower = convolution_interpolation(grid, data; kernel = kernel)
        @test isapprox(thrower.lo[1], lo; atol = 1e-12)
        @test isapprox(thrower.hi[1], hi; atol = 1e-12)
        @test isapprox(thrower(lo), 1.0; atol = 1e-10)
        @test isapprox(thrower(hi), 3.0; atol = 1e-10)
        # no extrapolation: a point just outside the data is an error, on both sides
        @test_throws DomainError thrower(lo - out)
        @test_throws DomainError thrower(hi + out)

        # constant extrapolation takes the value of the end of the data
        flat = convolution_interpolation(grid, data; kernel = kernel, extrap = :flat)
        @test isapprox(flat(lo - out), 1.0; atol = 1e-10)
        @test isapprox(flat(hi + out), 3.0; atol = 1e-10)

        # linear extrapolation continues the data from the end of the data (not for :a0,
        # whose interpolant is flat next to a knot)
        if kernel != :a0
            line = convolution_interpolation(grid, data; kernel = kernel, extrap = :line)
            @test isapprox(line(lo - out), 2 * (lo - out) + 1; atol = 1e-6)
            @test isapprox(line(hi + out), 2 * (hi + out) + 1; atol = 1e-6)
        end
    end
end

### the slope of `:line`, and its independence of the scale of the grid
@testset ":line follows the scale of the grid" begin
    unit_uniform = collect(range(0.0, 1.0, length = 41))
    unit_nonuniform = unit_uniform .^ 1.2
    grids = ((unit_uniform, :a0), (unit_uniform, :a1), (unit_uniform, :a3),
             (unit_uniform, :b5), (unit_uniform, :b7), (unit_nonuniform, :a0),
             (unit_nonuniform, :a1), (unit_nonuniform, :n3), (unit_nonuniform, :b5),
             (unit_nonuniform, :b7))
    # points outside [0, 1], near to the grid and far from it
    outside = (-0.7, -0.01, 1.01, 1.7)

    println("    - :line against the tangent at the end of the data...")
    for (grid, kernel) in grids
        # the interpolants of :a0 and :a1 do not have the slope of the data at the end
        kernel in (:a0, :a1) && continue
        line = convolution_interpolation(grid, sin.(grid); kernel = kernel, extrap = :line)
        @test isapprox(line(-0.5), -0.5; atol = 1e-3)
        @test isapprox(line(1.5), sin(1.0) + 0.5 * cos(1.0); atol = 1e-3)
    end

    # Multiplying the knots by a power of two changes nothing but exponents, so the values
    # must be identical, not just close: any absolute length in the code would show
    println("    - :line on grids scaled by powers of two, 1D...")
    for (grid, kernel) in grids, scale in (2.0^-60, 2.0^-30, 2.0^30)
        data = sin.(grid)
        line = convolution_interpolation(grid, data; kernel = kernel, extrap = :line)
        scaled = convolution_interpolation(scale .* grid, data; kernel = kernel,
                                           extrap = :line)
        for u in outside
            @test scaled(scale * u) == line(u)
        end
    end

    println("    - :line with a scale of its own on every axis, 2D...")
    for (grid, kernel) in grids
        data = [sin(a) * exp(b) for a in grid, b in grid]
        line = convolution_interpolation((grid, grid), data; kernel = kernel,
                                         extrap = :line)
        s1 = 2.0^-60
        s2 = 2.0^20
        scaled = convolution_interpolation((s1 .* grid, s2 .* grid), data; kernel = kernel,
                                           extrap = :line)
        # outside along the first axis, along the second, and along both
        for (u, v) in ((1.3, 0.4), (0.4, -0.2), (1.3, -0.2), (-0.01, 1.7))
            @test scaled(s1 * u, s2 * v) == line(u, v)
        end
    end
end

### antiderivatives outside the grid
@testset "extrapolation of antiderivatives" begin
    # a grid that does not start at zero, so that a wrong starting point shows
    lo, hi = 0.5, 2.0
    grid = range(lo, hi, length = 61)
    data = cos.(grid)
    # the integral over the whole grid
    whole = sin(hi) - sin(lo)

    println("    - antiderivatives with :flat and :line...")
    for kernel in (:a1, :a3, :b5, :b7)
        flat = convolution_interpolation(grid, data; kernel = kernel, derivative = -1,
                                         extrap = :flat)
        line = convolution_interpolation(grid, data; kernel = kernel, derivative = -1,
                                         extrap = :line)
        # zero at the first knot
        @test isapprox(flat(lo), 0.0; atol = 1e-12)
        @test isapprox(line(lo), 0.0; atol = 1e-12)
        # outside, :flat holds the integral and :line continues it with the last data value
        @test isapprox(flat(hi + 0.3), whole; atol = 1e-4)
        @test isapprox(line(hi + 0.3), whole + 0.3 * cos(hi); atol = 1e-3)
    end

    println("    - antiderivatives with :natural and :periodic are refused...")
    for rule in (:natural, Natural())
        @test_throws "first knot" convolution_interpolation(grid, data; derivative = -1,
                                                            extrap = rule)
        # one integrated axis is enough
        @test_throws "first knot" convolution_interpolation((grid, grid), data * data';
                                                            derivative = (0, -1),
                                                            extrap = rule)
    end
    @test_throws "does not repeat" convolution_interpolation(grid, data; derivative = -1,
                                                             extrap = :periodic)
end