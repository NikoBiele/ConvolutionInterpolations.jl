println("\n" * "-"^60)
println("Testing 2D/3D per-dim kernel derivative combinations...")
println("-"^60)

kernels_higher = (:a3, :b5)  # only kernels that support derivatives
xs = range(0.0, 2π, length=30)
ys = range(0.0, 2π, length=30)
vs = [sin(x)*cos(y) for x in xs, y in ys]

@testset "2D per-dim kernel derivative combinations" begin
    for k1 in kernels_higher, k2 in kernels_higher
        println("    - 2D kernel combination (fast/direct): ", k1, ", ", k2)
        itp_dx  = convolution_interpolation((xs, ys), vs; kernel=(k1, k2),
                                            derivative=(1, 0))
        itp_dy  = convolution_interpolation((xs, ys), vs; kernel=(k1, k2),
                                            derivative=(0, 1))
        itp_dxy = convolution_interpolation((xs, ys), vs; kernel=(k1, k2),
                                            derivative=(1, 1))
        @test isfinite(itp_dx(1.5, 1.0))
        @test isfinite(itp_dy(1.5, 1.0))
        @test isfinite(itp_dxy(1.5, 1.0))
        itp_dx  = convolution_interpolation((xs, ys), vs; kernel=(k1, k2),
                                            derivative=(1, 0))
        itp_dy  = convolution_interpolation((xs, ys), vs; kernel=(k1, k2),
                                            derivative=(0, 1))
        itp_dxy = convolution_interpolation((xs, ys), vs; kernel=(k1, k2),
                                            derivative=(1, 1))
        @test isfinite(itp_dx(1.5, 1.0))
        @test isfinite(itp_dy(1.5, 1.0))
        @test isfinite(itp_dxy(1.5, 1.0))
    end
end

zs = range(0.0, 2π, length=30)
vs3 = [sin(x)*cos(y)*sin(z) for x in xs, y in ys, z in zs]

@testset "3D per-dim kernel derivative combinations" begin
    for k1 in kernels_higher, k2 in kernels_higher, k3 in kernels_higher
        println("    - 3D kernel combination (fast/direct): ", k1, ", ", k2, ", ", k3)
        itp_dx   = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(1, 0, 0))
        itp_dy   = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(0, 1, 0))
        itp_dz   = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(0, 0, 1))
        itp_dxyz = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(1, 1, 1))
        @test isfinite(itp_dx(1.5, 1.0, 2.0))
        @test isfinite(itp_dy(1.5, 1.0, 2.0))
        @test isfinite(itp_dz(1.5, 1.0, 2.0))
        @test isfinite(itp_dxyz(1.5, 1.0, 2.0))
        itp_dx   = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(1, 0, 0))
        itp_dy   = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(0, 1, 0))
        itp_dz   = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(0, 0, 1))
        itp_dxyz = convolution_interpolation((xs, ys, zs), vs3; kernel=(k1, k2, k3),
                                             derivative=(1, 1, 1))
        @test isfinite(itp_dx(1.5, 1.0, 2.0))
        @test isfinite(itp_dy(1.5, 1.0, 2.0))
        @test isfinite(itp_dz(1.5, 1.0, 2.0))
        @test isfinite(itp_dxyz(1.5, 1.0, 2.0))
    end
end

@testset "4D per-dim kernel values and derivatives" begin
    println("    - 4D kernel combinations against a product of linear functions...")
    # a product of linear functions: every kernel reproduces it and its first derivatives
    # exactly, so the errors below are rounding
    f4(p) = (1 + p[1]) * (2 - p[2]) * (1 + 2 * p[3]) * (3 + p[4])
    # its derivative along the first axis
    df4(p) = (2 - p[2]) * (1 + 2 * p[3]) * (3 + p[4])
    x4 = range(0.0, 1.0, length = 17)
    v4 = [f4((a, b, c, d)) for a in x4, b in x4, c in x4, d in x4]
    knots4 = (x4, x4, x4, x4)
    # points whose stencil lies inside the data for every kernel used here, one per column
    pts = 0.35 .+ 0.3 .* halton_points(4, 40)

    # values: eager and lazy against the function, and against each other
    for kernel in ((:a3, :b5, :a4, :a3), (:b5, :a3, :a3, :b5), (:a4, :b5, :b5, :a3))
        eager = convolution_interpolation(knots4, v4; kernel = kernel, lazy = false)
        lazy = convolution_interpolation(knots4, v4; kernel = kernel, lazy = true)
        err = 0.0
        apart = 0.0
        for j in axes(pts, 2)
            p = pts[:, j]
            err = max(err, abs(eager(p...) - f4(p)), abs(lazy(p...) - f4(p)))
            apart = max(apart, abs(eager(p...) - lazy(p...)))
        end
        println("      ", kernel, ": largest error ", round(err, sigdigits = 2),
                ", eager against lazy ", round(apart, sigdigits = 2))
        @test err < 1e-11
        @test apart < 1e-11
    end

    # first derivative along the first axis, with kernels that support derivatives
    for kernel in ((:a3, :b5, :b5, :a3), (:b5, :a3, :a3, :b5))
        d1 = convolution_interpolation(knots4, v4; kernel = kernel,
                                       derivative = (1, 0, 0, 0), lazy = false)
        err = 0.0
        for j in axes(pts, 2)
            p = pts[:, j]
            err = max(err, abs(d1(p...) - df4(p)))
        end
        println("      ", kernel, ", derivative: largest error ",
                round(err, sigdigits = 2))
        @test err < 1e-9
    end
end