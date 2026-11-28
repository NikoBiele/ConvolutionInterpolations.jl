println("\n" * "-"^60)
println("Testing the exact scattered fit with the :a1 kernel...")
println("-"^60)

# test functions of any dimension, called with a point (a column of the points matrix)
a1_wave(p)   = prod(sin(2 * x) for x in p)
a1_linear(p) = 1 + sum(d * p[d] for d in eachindex(p)) / 2

# scattered points in [-1, 1]^D: Halton points, the same on every Julia version;
# `skip` selects a set that shares no point with the default one
a1_points(D, Np; skip = 0) = 2 .* halton_points(D, Np; skip = skip) .- 1

# the multilinear interpolant of a fitted grid
a1_interpolant(knots, vals) = convolution_interpolation(knots, vals; kernel = :a1)

# largest deviation of the interpolant of a fitted grid from the data values
function a1_at_data(knots, vals, pts, f)
    itp = a1_interpolant(knots, vals)
    return maximum(abs(itp(p...) - f[i]) for (i, p) in enumerate(eachcol(pts)))
end

# largest error of a fitted grid against `fun` at scattered test points of the data's box
function a1_error(knots, vals, fun; n_test = 1000)
    D = length(knots)
    lo = [first(k) for k in knots]
    hi = [last(k) for k in knots]
    # apart from any data set
    tests = lo .+ (hi .- lo) .* halton_points(D, n_test; skip = 100_000)
    itp = a1_interpolant(knots, vals)
    return maximum(abs(itp(p...) - fun(p)) for p in eachcol(tests))
end

@testset "fit_scattered: :a1 kernel" begin

    @testset "reproduces the data (1D to 4D)" begin
        println("    - Testing that the :a1 fit reproduces the data (1D to 4D)")
        bound = 1e-9
        for (D, Np) in ((1, 40), (2, 300), (3, 500), (4, 400))
            pts = a1_points(D, Np)
            f = [a1_wave(p) for p in eachcol(pts)]
            knots, vals, viol = fit_scattered(pts, f; kernel = :a1, mode = :exact)
            at_data = a1_at_data(knots, vals, pts, f)
            println("      $(D)D, $Np points: misfit $(round(viol, sigdigits = 2)), " *
                    "interpolant at the data $(round(at_data, sigdigits = 2))")
            @test size(vals) == length.(knots)
            @test viol < bound
            @test at_data < 10 * bound
        end
    end

    @testset "linear data are reproduced everywhere (1D to 4D)" begin
        println("    - Testing that the :a1 fit reproduces a linear function (1D to 4D)")
        for (D, Np) in ((1, 30), (2, 200), (3, 300), (4, 300))
            pts = a1_points(D, Np)
            f = [a1_linear(p) for p in eachcol(pts)]
            knots, vals, viol = fit_scattered(pts, f; kernel = :a1, mode = :exact)
            err = a1_error(knots, vals, a1_linear)
            println("      $(D)D, $Np points: error away from the data " *
                    "$(round(err, sigdigits = 2)), misfit $(round(viol, sigdigits = 2))")
            @test err < 1e-6
        end
    end

    @testset "every solver takes :a1 (2D)" begin
        println("    - Testing :cholesky, :qr and :dual with the :a1 kernel (2D)")
        pts = a1_points(2, 300)
        f = [a1_wave(p) for p in eachcol(pts)]
        knots_c, vals_c, viol_c = fit_scattered(pts, f; kernel = :a1, mode = :exact,
                                                solver = :cholesky)
        err_c = a1_error(knots_c, vals_c, a1_wave)
        println("      :cholesky: error away from the data " *
                "$(round(err_c, sigdigits = 2)), misfit $(round(viol_c, sigdigits = 2))")
        @test viol_c < 1e-9
        @test err_c < 5e-2
        for solver in (:qr, :dual)
            knots, vals, viol = fit_scattered(pts, f; kernel = :a1, mode = :exact,
                                              solver = solver)
            err = a1_error(knots, vals, a1_wave)
            println("      :$solver: error away from the data " *
                    "$(round(err, sigdigits = 2)), misfit $(round(viol, sigdigits = 2))")
            @test knots == knots_c                              # the same grid
            @test viol < 1e-9
            @test err < 3 * err_c
        end
    end

    @testset "one-call interpolant (3D)" begin
        println("    - Testing convolution_interpolation(points, values) with :a1 (3D)")
        pts = a1_points(3, 500)
        f = [a1_wave(p) for p in eachcol(pts)]
        itp = convolution_interpolation(pts, f; kernel = :a1, mode = :exact)
        at_data = maximum(abs(itp(p...) - f[i]) for (i, p) in enumerate(eachcol(pts)))
        println("      interpolant at the data $(round(at_data, sigdigits = 2))")
        @test at_data < 1e-8
    end

    @testset "input the :a1 fit rejects" begin
        println("    - Testing the input the :a1 fit rejects")
        pts = a1_points(2, 300)
        f = [a1_wave(p) for p in eachcol(pts)]
        # no ghost points: the smoothing fit does not take :a1
        @test_throws ArgumentError fit_scattered(pts, f; kernel = :a1, mode = :smooth)
        # the uniform kernel :a1 is not one of the nonuniform kernels
        @test_throws ArgumentError fit_scattered(pts, f; kernel = :a1, mode = :exact,
                                                 grid = :adaptive)
        # fewer than q + 1 knots on an axis
        @test_throws ArgumentError fit_scattered(pts, f; kernel = :a1, mode = :exact,
                                                 gridsize = 5)
        @test_throws ArgumentError fit_scattered(pts, f; kernel = :a1, mode = :exact,
                                                 q = 3, gridsize = 3)
    end
end