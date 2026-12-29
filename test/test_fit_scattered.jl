println("\n" * "-"^60)
println("Testing fitting scattered points to a grid...")
println("-"^60)

# analytic test functions with closed-form derivatives and integrals
g2(x, y)     = sin(3x) * cos(2y)
g2_dx(x, y)  = 3cos(3x) * cos(2y)
g2_dxx(x, y) = -9sin(3x) * cos(2y)
g2_int(a, b, c, d) = (cos(3a) - cos(3b)) / 3 * (sin(2d) - sin(2c)) / 2
g3(x, y, z)  = sin(3x) * cos(2y) * exp(-z)
g1(x)        = sin(6x) + 0.3cos(11x)

# scattered points in the unit box: the centres of an n_side^dims grid of cells, each moved
# by up to `jitter` cell widths along every axis. The moves come from
# `stable_rand(seed, ...)`, so the points are the same on every Julia version, and no two
# are closer than (1 - 2 jitter) cell widths
function jittered_pts(n_side, jitter, seed; dims = 2)
    pts = Matrix{Float64}(undef, dims, n_side^dims)
    u = stable_rand(seed, dims, n_side^dims)
    for (k, ci) in enumerate(CartesianIndices(ntuple(_ -> n_side, dims)))
        for d in 1:dims
            pts[d, k] = clamp((ci[d] - 0.5) / n_side +
                              jitter / n_side * (2u[d, k] - 1), 0.0, 1.0)
        end
    end
    pts
end

@testset "fit_scattered" begin

    @testset "exactness at the data (1D/2D/3D)" begin
        println("    - Testing exactness at fitting scattered 1D/2D/3D")
        for (dims, n_side, tol) in ((1, 200, 1e-9), (2, 25, 1e-9), (3, 8, 1e-8))
            pts = jittered_pts(n_side, 0.35, 7; dims)
            f = dims == 1 ? g1.(vec(pts)) :
                dims == 2 ? [g2(pts[1,i], pts[2,i]) for i in 1:size(pts,2)] :
                            [g3(pts[1,i], pts[2,i], pts[3,i]) for i in 1:size(pts,2)]
            itp = interpolate_scattered_fit(pts, f; mode = :exact)
            res = maximum(abs(itp(pts[:, i]...) - f[i]) for i in 1:size(pts, 2))
            @test res < tol
        end
    end

    @testset "perturbed grid ~ true grid (consistency)" begin
        println("    - Testing perturbed grid consistency")
        n = 21
        xg = range(0.0, 1.0, length = n)
        itp_grid = ConvolutionInterpolation((xg, xg),
                    [g2(x, y) for x in xg, y in xg]; kernel = :b5, bc = :poly)
        h = step(xg)
        pts = Matrix{Float64}(undef, 2, n^2)
        u = stable_rand(11, 2, n^2)                 # the perturbation of each grid point
        for (k, ci) in enumerate(CartesianIndices((n, n)))
            pts[1, k] = clamp(xg[ci[1]] + 1e-3h * (2u[1, k] - 1), 0.0, 1.0)
            pts[2, k] = clamp(xg[ci[2]] + 1e-3h * (2u[2, k] - 1), 0.0, 1.0)
        end
        vals = [g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
        itp_sc = interpolate_scattered_fit(pts, vals; kernel = :b5, mode = :exact)
        ev = range(0.1, 0.9, length = 21)
        dmax = maximum(abs(itp_sc(x, y) - itp_grid(x, y)) for x in ev, y in ev)
        @test dmax < 1e-3          # O(perturbation * f') + both fit errors
    end

    @testset "accuracy improves with density (2D, :b5)" begin
        println("    - Testing scattered fit accuracy at two densities")
        # the error must fall clearly from 20 to 40 points per side; the rate itself is not
        # a clean power law for a scattered fit (the completion, not the kernel, sets it),
        # so the test asserts the error levels rather than a slope
        rmss = Float64[]
        for n_side in (20, 40)
            pts = jittered_pts(n_side, 0.35, 3)
            vals = [g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
            itp = interpolate_scattered_fit(pts, vals; kernel = :b5, mode = :exact)
            ev = range(0.1, 0.9, length = 31)
            push!(rmss, sqrt(mean((itp(x, y) - g2(x, y))^2 for x in ev, y in ev)))
        end
        @test rmss[2] < rmss[1] / 5
    end

    @testset "derivatives vs analytic (2D, :b5)" begin
        println("    - Testing scattered fit derivatives")
        pts = jittered_pts(40, 0.35, 3)
        vals = [g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
        knots, gvals, _ = fit_scattered(pts, vals; kernel = :b5, mode = :exact)
        ev = range(0.1, 0.9, length = 31)
        d1 = ConvolutionInterpolation(knots, gvals; kernel = :b5, bc = :poly,
                                        derivative = (1, 0))
        @test sqrt(mean((d1(x, y) - g2_dx(x, y))^2 for x in ev, y in ev)) < 1e-4
        d2 = ConvolutionInterpolation(knots, gvals; kernel = :b5, bc = :poly,
                                        derivative = (2, 0))
        @test sqrt(mean((d2(x, y) - g2_dxx(x, y))^2 for x in ev, y in ev)) < 1e-2
    end

    @testset "box integrals vs analytic (2D, :b5)" begin
        println("    - Testing scattered fit boxed integrals")
        pts = jittered_pts(57, 0.35, 3)
        vals = [g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
        knots, gvals, _ = fit_scattered(pts, vals; kernel = :b5, mode = :exact)
        Ixy = ConvolutionInterpolation(knots, gvals; kernel = :b5, bc = :poly,
                                        derivative = (-1, -1))
        for (a, b, c, d) in ((0.1, 0.9, 0.1, 0.9), (0.2, 0.5, 0.3, 0.8))
            num = Ixy(b, d) - Ixy(a, d) - Ixy(b, c) + Ixy(a, c)
            @test abs(num - g2_int(a, b, c, d)) < 1e-9
        end
    end

    @testset "the sparse solvers agree" begin
        println("    - Testing that the sparse solvers of the scattered fit agree")
        # 60 scattered points on [0, 1], in increasing order
        pts = jittered_pts(60, 0.35, 5; dims = 1)
        xs = vec(pts)
        vals = g1.(xs)
        _, v_cholesky, _ = fit_scattered(pts, vals; mode = :exact, solver = :cholesky,
                                         gridsize = 96)
        _, v_qr, _ = fit_scattered(pts, vals; mode = :exact, solver = :qr, gridsize = 96)
        @test maximum(abs, v_cholesky .- v_qr) < 1e-4
    end

    @testset "ill-conditioned normal equations" begin
        println("    - Testing the fallback of :cholesky for wide kernels")
        # inverse iteration finds the smallest eigenvalue of a matrix that is known
        entries = [1.0, 0.5, 3e-4, 1e-9]
        matrix = ConvolutionInterpolations.sparse(1:4, 1:4, entries)
        factor = ConvolutionInterpolations._scattered_spd_factorize(matrix)
        smallest = ConvolutionInterpolations._smallest_eigenvalue(factor, 4, Float64)
        @test isapprox(smallest, 1e-9; rtol = 1e-6)

        # with a wide kernel on a fine grid the normal equations are close to singular: the
        # fit would reproduce the data and be wrong between the points
        pts = halton_points(2, 200)
        vals = [g2(pts[1, i], pts[2, i]) for i in 1:200]
        ev = range(0.1, 0.9, length = 31)
        # largest error between the data points
        function error_between(solver, kernel)
            knots, gvals, viol = fit_scattered(pts, vals; mode = :exact, solver, kernel,
                                               gridsize = 24)
            itp = convolution_interpolation(knots, gvals; kernel, bc = :poly)
            @test viol < 1e-9
            return maximum(abs(itp(x, y) - g2(x, y)) for x in ev, y in ev)
        end
        for kernel in (:b5, :b7, :b9)
            error_cholesky = error_between(:cholesky, kernel)
            error_qr = error_between(:qr, kernel)
            println("      $kernel: error between the points, :cholesky ",
                    round(error_cholesky; sigdigits = 2), ", :qr ",
                    round(error_qr; sigdigits = 2))
            @test error_cholesky < 3 * error_qr
        end
    end

    @testset ":smooth fits noisy data" begin
        println("    - Testing scattered fit with smoothing (:smooth)")
        pts = jittered_pts(40, 0.35, 9)
        clean = [g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
        sigma = 0.05
        noisy = clean .+ sigma .* stable_randn(19, length(clean))
        ev = range(0.1, 0.9, length = 31)

        # noise reduction and noise estimate
        knots, gvals, info = fit_scattered(pts, noisy; kernel = :b5, mode = :smooth)
        itp = ConvolutionInterpolation(knots, gvals; kernel = :b5, bc = :poly)
        rms = sqrt(mean((itp(x, y) - g2(x, y))^2 for x in ev, y in ev))
        @test rms < 0.5 * sigma                      # must beat raw noise decisively
        @test keys(info) == (:lambda, :noise)
        @test info.lambda > 0
        @test abs(info.noise - sigma) < 0.2 * sigma  # estimated noise level

        # the returned lambda reproduces the fit on the same grid
        _, gvals2, info2 = fit_scattered(pts, noisy; kernel = :b5, mode = :smooth,
                                         lambda = info.lambda, gridsize = length(knots[1]))
        @test maximum(abs, gvals2 .- gvals) < 1e-10
        @test info2.lambda ≈ info.lambda

        # a given gridsize is used as is
        knots3, gvals3, _ = fit_scattered(pts, noisy; kernel = :b5, mode = :smooth,
                                          gridsize = 20)
        @test length.(knots3) == (20, 20)
        @test size(gvals3) == (20, 20)

        # noise-free data: the fit approaches interpolation, and the capped grid warns
        knots4, gvals4, info4 =
            @test_logs (:warn, r"limited by `oversample`") match_mode = :any fit_scattered(
                pts, clean; kernel = :b5, mode = :smooth)
        itp4 = ConvolutionInterpolation(knots4, gvals4; kernel = :b5, bc = :poly)
        rms4 = sqrt(mean((itp4(x, y) - g2(x, y))^2 for x in ev, y in ev))
        @test rms4 < 1e-3
        @test info4.noise < 1e-3

        # the convenience constructor uses the same fit
        itp5 = interpolate_scattered_fit(pts, noisy; kernel = :b5, mode = :smooth)
        @test maximum(abs(itp5(x, y) - itp(x, y)) for x in ev, y in ev) < 1e-10

        # 1D: noise reduction with grid refinement
        # 400 scattered points on [0, 1], in increasing order
        xs = vec(jittered_pts(400, 0.35, 29; dims = 1))
        clean1 = g1.(xs)
        noisy1 = clean1 .+ sigma .* stable_randn(39, length(xs))
        # the default kernel of :smooth, :b5
        knots1, gvals1, info1 = fit_scattered(reshape(xs, 1, :), noisy1; mode = :smooth)
        itp1 = ConvolutionInterpolation(knots1, gvals1; kernel = :b5, bc = :poly)
        ev1 = range(0.1, 0.9, length = 201)
        rms1 = sqrt(mean((itp1(x) - g1(x))^2 for x in ev1))
        @test rms1 < 0.5 * sigma
        @test abs(info1.noise - sigma) < 0.2 * sigma

        # element type: Float32 data give a Float32 grid
        _, gvals32, _ = fit_scattered(Float32.(pts), Float32.(noisy); kernel = :b5,
                                      mode = :smooth)
        @test eltype(gvals32) == Float32

        # the defaults of :smooth are kernel :b5 and q = 5, and the result carries the
        # kernel and the boundary condition that the interpolant needs
        fit6 = fit_scattered(pts, noisy; mode = :smooth)
        fit7 = fit_scattered(pts, noisy; mode = :smooth, kernel = :b5, q = 5)
        @test fit6 == fit7
        @test (fit6.kernel, fit6.bc) == (:b5, :poly)
        itp6 = interpolate_scattered_fit(pts, noisy; mode = :smooth)
        itp7 = ConvolutionInterpolation(fit6.knots, fit6.values; kernel = :b5, bc = :poly)
        @test maximum(abs(itp6(x, y) - itp7(x, y)) for x in ev, y in ev) < 1e-12

        # a small cap is accepted; whether it warns depends on the fitted smoothing (the
        # noise-free case above warns). The result names what the interpolant needs
        fit = fit_scattered(pts, noisy; mode = :smooth, oversample = 0.2)
        @test keys(fit) == (:knots, :values, :info, :kernel, :bc)

        # errors: the removed :lsq mode and invalid smoothing parameters
        @test_throws ArgumentError fit_scattered(pts, noisy; mode = :lsq)
        @test_throws ArgumentError fit_scattered(pts, noisy; mode = :smooth, lambda = -1.0)
        @test_throws ArgumentError fit_scattered(pts, noisy; mode = :smooth, lambda = 0)
        @test_throws ArgumentError fit_scattered(pts, noisy; mode = :smooth, lambda = :auto)
    end

    @testset "per-dimension kernels" begin
        println("    - Testing scattered fit per-dimension kernels")
        pts = jittered_pts(25, 0.35, 13)
        vals = [g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
        itp = interpolate_scattered_fit(pts, vals; kernel = (:b7, :b5), mode = :exact)
        res = maximum(abs(itp(pts[1,i], pts[2,i]) - vals[i]) for i in 1:size(pts, 2))
        @test res < 1e-9
    end

    @testset "eltypes" begin
        println("    - Testing scattered fit element types")
        pts = jittered_pts(10, 0.35, 4)
        for T in (Float32, BigFloat)
            vals = T[g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
            knots, gvals, viol = fit_scattered(T.(pts), vals; kernel = :b5, mode = :exact)
            @test eltype(gvals) == T
            @test Float64(viol) < 1e-8
        end
    end

    @testset "non-unit domain" begin
        println("    - Testing scattered fit non-unit domain")
        pts = jittered_pts(30, 0.35, 9)
        pts[1, :] .= 2 .* pts[1, :]              # [0, 2]
        pts[2, :] .= 2 .* pts[2, :] .- 1         # [-1, 1]
        gg(x, y) = sin(2x) * cos(1.5y)
        vals = [gg(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
        itp = interpolate_scattered_fit(pts, vals; kernel = :b5, mode = :exact)
        res = maximum(abs(itp(pts[1,i], pts[2,i]) - vals[i]) for i in 1:size(pts, 2))
        @test res < 1e-9
    end

    @testset "default kernels" begin
        println("    - Testing the default kernel by mode, grid and dimension")
        default_kernel = ConvolutionInterpolations._default_scattered_kernel
        # one kernel per dimension, from 1D to 6D
        defaults(mode, nonuniform) = [default_kernel(D, mode, nonuniform) for D in 1:6]
        @test defaults(:exact, false) == [:b5, :a4, :a4, :a3, :a3, :a3]
        @test defaults(:exact, true) == [:b5, :a4, :a3, :a3, :a3, :a3]
        @test defaults(:smooth, false) == [:b5, :b5, :b5, :a4, :a4, :a3]
        @test defaults(:smooth, true) == [:b5, :b5, :b5, :a3, :a3, :a3]
        # an exact fit on an adaptive grid in 2D has a first derivative by default
        pts = halton_points(2, 400)
        vals = [g2(pts[1, i], pts[2, i]) for i in 1:400]
        fit = fit_scattered(pts, vals; grid = :adaptive)
        @test fit.kernel == :a4
        itp_dx = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc,
                                           derivative = (1, 0))
        ev = range(0.1, 0.9, length = 31)
        @test maximum(abs(itp_dx(x, y) - g2_dx(x, y)) for x in ev, y in ev) < 1e-3
    end

    @testset "guardrails" begin
        println("    - Testing scattered fit errors thrown correctly")
        pts = halton_points(2, 100)
        vals = vec(sum(pts; dims = 1))
        # transposed input: fewer points than dimensions
        @test_throws ArgumentError fit_scattered(collect(pts'), vec(vals[1:2]))
        # length mismatch
        @test_throws ArgumentError fit_scattered(pts, vals[1:50])
        # unsupported kernel (no polynomial BC table)
        @test_throws ArgumentError fit_scattered(pts, vals; kernel = :gaussian)
        # bad mode / solver symbols
        @test_throws ArgumentError fit_scattered(pts, vals; mode = :magic)
        @test_throws ArgumentError fit_scattered(pts, vals; solver = :abacus)
        # the removed solver is rejected like any other unknown symbol
        @test_throws ArgumentError fit_scattered(pts, vals; mode = :exact,
                                                 solver = :nullspace)
        # :smooth needs more points than the penalty's null space (5^D with q = 5)
        few = halton_points(2, 25)
        fewv = vec(sum(few; dims = 1))
        @test_throws ArgumentError fit_scattered(few, fewv; mode = :smooth)
        @test_throws ArgumentError fit_scattered(few, fewv; mode = :smooth, q = 5)
        # :exact, the default, still fits them
        @test fit_scattered(few, fewv).info < 1e-8
        # and refuses the options of the smoothing fit
        @test_throws ArgumentError fit_scattered(few, fewv; lambda = 1e-6)
        @test_throws ArgumentError fit_scattered(few, fewv; bc = :linear)
        # the weight of the data must be positive; another one gives the same fit
        @test_throws ArgumentError fit_scattered(few, fewv; weight = 0.0)
        @test fit_scattered(few, fewv; weight = 1e5).info < 1e-8
    end

    @testset "duplicates and warnings" begin
        println("    - Testing scattered fit duplicates and warnings")
        pts = halton_points(2, 80)
        pts = hcat(pts, pts[:, 1])               # exact duplicate, same value
        vals = [g2(pts[1,i], pts[2,i]) for i in 1:size(pts, 2)]
        knots, gvals, viol = fit_scattered(pts, vals; kernel = :b5, mode = :exact)
        @test viol < 1e-8                        # consistent duplicate is harmless
        # conflicting duplicate: provably infeasible, warning fires deterministically
        pts2 = hcat(pts, pts[:, 1])
        vals2 = vcat(vals, vals[1] + 0.1)
        @test_logs (:warn, r"constraint violation") match_mode = :any begin
            _, _, viol = fit_scattered(pts2, vals2; kernel = :b5, mode = :exact)
            @test viol > 0.01            # ~|Δv|/2, the LSQ compromise
        end
    end

end # fit_scattered