println("\n" * "-"^60)
println("Testing periodic boundary conditions and periodic extrapolation...")
println("-"^60)

# a smooth function of period 2pi with a narrow peak at every multiple of 2pi
periodic_bump(x) = 1 / (1 + 25 * sin(x / 2)^2)

# `n` values that repeat exactly after `period` grid spacings: one period of unrelated
# numbers, the same on every Julia version, continued along the grid
function periodic_values(seed::Int, n::Int, period::Int)
    table = stable_rand(seed, period)
    return [table[mod(i - 1, period) + 1] for i in 1:n]
end

# the `period` keyword for a period of `period` spacings of the range `x`: `nothing` when
# that is the data width, which is the default
function periodic_keyword(x::AbstractRange, period::Int)
    if period == length(x) - 1
        return nothing
    end
    return period * step(x)
end

@testset "periodic boundaries" begin

    @testset "ghost values are copies of the data (1D)" begin
        println("    - ghost values against the data a whole number of periods away...")
        # the data width, shorter periods, and fewer data values than ghost points
        cases = ((41, 40), (41, 16), (41, 7), (12, 3), (3, 2))
        for kernel in (:a3, :a4, :b5, :b7, :b13), (n, period) in cases
            x = range(0.0, 1.0, length = n)
            v = periodic_values(n + period, n, period)
            itp = convolution_interpolation(x, v; kernel = kernel, bc = :periodic,
                                            period = periodic_keyword(x, period),
                                            lazy = false)
            c = itp.itp.coefs
            ghosts = itp.itp.eqs[1] - 1
            @test itp.itp.period == (period,)
            # every coefficient, ghost or data, is the value of its place in the period
            @test all(c[q] == v[mod(q - ghosts - 1, period) + 1] for q in eachindex(c))
        end
    end

    @testset "ghost values are copies of the data (2D, corners)" begin
        println("    - ghost values in 2D with a different period per dimension...")
        n1, n2 = 21, 17
        p1, p2 = 10, 16
        table = stable_rand(7, p1, p2)
        v = [table[mod(i - 1, p1) + 1, mod(j - 1, p2) + 1] for i in 1:n1, j in 1:n2]
        x1 = range(0.0, 2.0, length = n1)
        x2 = range(-1.0, 1.0, length = n2)
        itp = convolution_interpolation((x1, x2), v; kernel = (:b5, :a3), bc = :periodic,
                                        period = (periodic_keyword(x1, p1),
                                                  periodic_keyword(x2, p2)),
                                        lazy = false)
        c = itp.itp.coefs
        g1 = itp.itp.eqs[1] - 1
        g2 = itp.itp.eqs[2] - 1
        @test itp.itp.period == (p1, p2)
        @test all(c[q1, q2] == table[mod(q1 - g1 - 1, p1) + 1, mod(q2 - g2 - 1, p2) + 1]
                  for q1 in axes(c, 1), q2 in axes(c, 2))
    end

    @testset "accuracy up to the ends" begin
        println("    - accuracy on two periods and on two and a half periods of data...")
        for (width, n) in ((4pi, 801), (5pi, 1001))
            x = range(0.0, width, length = n)
            itp = convolution_interpolation(x, periodic_bump.(x); kernel = :b5,
                                            bc = :periodic, period = 2pi)
            xs = range(0.0, width, length = 4001)
            err = maximum(abs, itp.(xs) .- periodic_bump.(xs))
            println("      width ", round(width / pi, digits = 1), " pi: largest error ",
                    round(err, sigdigits = 2))
            @test err < 1e-8
        end
    end

    @testset "the interpolant repeats inside the data" begin
        println("    - the interpolant one period apart, on data that repeat exactly...")
        n, period = 161, 80
        x = range(0.0, 2.0, length = n)
        itp = convolution_interpolation(x, periodic_values(3, n, period); kernel = :b7,
                                        bc = :periodic, period = 1.0)
        apart = maximum(abs(itp(t) - itp(t + 1.0)) for t in range(0.0, 1.0, length = 301))
        println("      largest difference one period apart ", round(apart, sigdigits = 2))
        @test apart < 1e-10
    end

    @testset "lazy ghosts equal eager ghosts" begin
        println("    - lazy against eager in 1D, 2D and 3D, mixed with other rules...")
        # For an eager and a lazy interpolant of the same data, over a grid of `points` per
        # dimension: the largest mismatch of the lazy patches against eager's stored
        # coefficients (see `lazy_patch_mismatch`), which must be zero, and the largest
        # difference of the values, which is rounding, since the two sum the same stencil
        # in a different order.
        function lazy_against_eager(knots, values, settings, points)
            eager = convolution_interpolation(knots, values; settings..., lazy = false)
            lazy = convolution_interpolation(knots, values; settings..., lazy = true)
            axes_pts = ntuple(d -> range(first(knots[d]), last(knots[d]), length = points),
                              length(knots))
            pts = Iterators.product(axes_pts...)
            ghosts = maximum(lazy_patch_mismatch(eager.itp, lazy.itp, P) for P in pts)
            apart = maximum(abs(eager(P...) - lazy(P...)) for P in pts)
            return ghosts, apart
        end
        worst = 0.0
        # 1D, the period shorter than the data
        x = range(0.0, 5pi, length = 301)
        for kernel in (:a3, :b5, :b13)
            settings = (kernel = kernel, bc = :periodic, period = 2pi)
            ghosts, apart = lazy_against_eager((x,), periodic_bump.(x), settings, 2001)
            @test ghosts == 0.0
            @test apart < 1e-10
            worst = max(worst, apart)
        end
        # 2D, a periodic axis beside an axis with another rule, in both orders
        x1 = range(0.0, 2pi, length = 41)
        x2 = range(-1.0, 1.0, length = 37)
        v = [periodic_bump(a) * exp(b) for a in x1, b in x2]
        for other in (:poly, :detect, :linear)
            for (knots, values, bc) in (
                    ((x1, x2), v, ((:periodic, :periodic), (other, other))),
                    ((x2, x1), permutedims(v), ((other, other), (:periodic, :periodic))))
                ghosts, apart = lazy_against_eager(knots, values, (kernel = :b5, bc = bc),
                                                   151)
                @test ghosts == 0.0
                @test apart < 1e-10
                worst = max(worst, apart)
            end
        end
        # 3D, two periodic axes around one with the polynomial rule
        x3 = range(0.0, 2pi, length = 25)
        y3 = range(-1.0, 1.0, length = 23)
        z3 = range(0.0, 4pi, length = 33)
        v3 = [periodic_bump(a) * exp(b) * periodic_bump(c) for a in x3, b in y3, c in z3]
        settings3 = (kernel = :b5, period = (nothing, nothing, 2pi),
                     bc = ((:periodic, :periodic), (:poly, :poly), (:periodic, :periodic)))
        ghosts, apart = lazy_against_eager((x3, y3, z3), v3, settings3, 31)
        @test ghosts == 0.0
        @test apart < 1e-10
        worst = max(worst, apart)
        println("      ghost values equal; largest difference of the values ",
                round(worst, sigdigits = 2))
    end

    @testset "periodic extrapolation" begin
        println("    - periodic extrapolation far outside the grid...")
        # with periodic ghosts and a period shorter than the data
        x = range(0.0, 5pi, length = 1001)
        etp = convolution_interpolation(x, periodic_bump.(x); kernel = :b5,
                                        bc = :periodic, extrap = :periodic, period = 2pi)
        xs = range(-20.0, 40.0, length = 6001)
        err = maximum(abs, etp.(xs) .- periodic_bump.(xs))
        println("      1D, from -20 to 40: largest error ", round(err, sigdigits = 2))
        @test err < 1e-8
        @test etp.et isa Periodic
        @test isapprox(etp.period[1], 2pi)

        # alone, with the default ghosts: the period is the data width, exactly, and a point
        # outside takes the value of the point a whole number of widths away
        alone = convolution_interpolation(x, periodic_bump.(x); kernel = :b5,
                                          extrap = Periodic())
        @test alone.period == (alone.hi[1] - alone.lo[1],)
        @test all(abs(alone(t + 3 * 5pi) - alone(t)) < 1e-10 for t in (0.3, 1.3, 9.1, 15.0))
        @test all(abs(alone(t - 2 * 5pi) - alone(t)) < 1e-10 for t in (0.3, 1.3, 9.1, 15.0))

        # 2D, a different period per dimension
        g(a, b) = periodic_bump(a) * periodic_bump(2 * b)
        x1 = range(0.0, 2pi, length = 201)
        x2 = range(0.0, 2pi, length = 401)
        etp2 = convolution_interpolation((x1, x2), [g(a, b) for a in x1, b in x2];
                                         kernel = :b5, bc = :periodic, extrap = :periodic,
                                         period = (2pi, pi))
        err2 = maximum(abs(etp2(a, b) - g(a, b)) for a in -9.0:0.37:9.0, b in -9.0:0.41:9.0)
        println("      2D, from -9 to 9: largest error ", round(err2, sigdigits = 2))
        @test err2 < 1e-6

        # a nonuniform grid repeats after its width
        n = 61
        knots = [(j - 1) / (n - 1) for j in 1:n]
        for j in 2:n-1
            knots[j] += 0.3 / (n - 1) * (vdc(j, 2) - 0.5)
        end
        nonuniform = convolution_interpolation(knots, periodic_bump.(2pi .* knots);
                                               kernel = :b5, extrap = :periodic)
        @test nonuniform.period == (1.0,)
        @test all(abs(nonuniform(t + 4.0) - nonuniform(t)) < 1e-10 for t in (0.1, 0.5, 0.9))
    end

    @testset "antiderivative with periodic ghosts" begin
        println("    - the antiderivative over one period, inside the grid...")
        x = range(0.0, 4pi, length = 801)
        F = convolution_interpolation(x, periodic_bump.(x); kernel = :b5, bc = :periodic,
                                      period = 2pi, derivative = -1)
        first_period = F(2pi) - F(0.0)
        second_period = F(4pi) - F(2pi)
        exact = 2pi / sqrt(26)          # integral of the bump over one period
        println("      error of the integral over one period ",
                round(abs(first_period - exact), sigdigits = 2))
        @test abs(first_period - exact) < 1e-8
        @test abs(first_period - second_period) < 1e-10
    end

    @testset "resampling periodic data" begin
        println("    - convolution_resample with periodic ghosts...")
        x = range(0.0, 2pi, length = 201)
        x_new = range(0.0, 2pi, length = 1000)
        resampled = convolution_resample((x,), (x_new,), periodic_bump.(x); kernel = :b5,
                                         bc = :periodic)
        itp = convolution_interpolation(x, periodic_bump.(x); kernel = :b5,
                                        bc = :periodic)
        apart = maximum(abs, resampled .- itp.(x_new))
        println("      largest difference to the periodic interpolant ",
                round(apart, sigdigits = 2))
        @test apart < 1e-10
    end

    @testset "element types" begin
        println("    - Float32 and BigFloat...")
        x32 = range(0.0f0, 2.0f0, length = 65)
        etp32 = convolution_interpolation(x32, Float32.(periodic_values(5, 65, 32));
                                          kernel = :b5, bc = :periodic,
                                          extrap = :periodic, period = 1.0f0)
        @test etp32(0.3f0) isa Float32
        @test etp32(100.3f0) isa Float32
        xbig = range(big(0.0), big(2.0), length = 33)
        etpbig = convolution_interpolation(xbig, big.(periodic_values(6, 33, 16));
                                           kernel = :b5, bc = :periodic,
                                           extrap = :periodic, period = big(1.0))
        @test etpbig(big(0.3)) isa BigFloat
        @test etpbig(big(7.3)) isa BigFloat
        @test etpbig.itp.period == (16,)
    end

    @testset "input that is rejected" begin
        println("    - input that is rejected...")
        x = range(0.0, 4pi, length = 801)
        v = periodic_bump.(x)
        # a periodic dimension is periodic on both sides
        @test_throws ArgumentError convolution_interpolation(x, v; bc = (:periodic, :poly))
        @test_throws ArgumentError ConvolutionInterpolation(x, v; bc = (:linear, :periodic))
        # a period needs a periodic boundary condition or periodic extrapolation
        @test_throws ArgumentError convolution_interpolation(x, v; period = 2pi)
        # a period is positive, at most the data width and a whole number of spacings
        for period in (0.0, -2pi, 6pi, 1.0, Inf)
            @test_throws ArgumentError convolution_interpolation(x, v; bc = :periodic,
                                                                 period = period)
        end
        # one entry per dimension
        @test_throws ArgumentError convolution_interpolation(x, v; bc = :periodic,
                                                             period = (2pi, 2pi))
        # no antiderivative outside the grid
        @test_throws ArgumentError convolution_interpolation(x, v; extrap = :periodic,
                                                             derivative = -1)
        # nonuniform grids: no periodic ghosts and no period
        knots = [0.0, 0.1, 0.25, 0.4, 0.5, 0.65, 0.8, 0.9, 1.0]
        w = periodic_bump.(2pi .* knots)
        @test_throws ArgumentError convolution_interpolation(knots, w; kernel = :b5,
                                                             bc = :periodic)
        @test_throws ArgumentError convolution_interpolation(knots, w; kernel = :b5,
                                                             extrap = :periodic,
                                                             period = 0.5)
    end
end