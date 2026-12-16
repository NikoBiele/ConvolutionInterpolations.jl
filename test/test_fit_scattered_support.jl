println("\n" * "-"^60)
println("Testing the support of the exact scattered fit (support = :data)...")
println("-"^60)

# a Runge bump on the unit box, called with a point (a column of the points matrix)
support_bump(p) = 1 / (1 + 25 * sum(abs2, p .- 0.4))

# whether a point lies in the region where at least one coordinate is at most 0.2: an
# L-shaped region in 2D, a corner of three slabs in 3D
support_inside(p) = minimum(p) <= 0.2

# the first `Np` Halton points of that region; `skip` selects a set that shares no point
# with the default one
function support_points(D, Np; skip = 0)
    candidates = halton_points(D, 8 * Np; skip = skip)
    inside = [i for i in 1:size(candidates, 2) if support_inside(view(candidates, :, i))]
    return candidates[:, inside[1:Np]]
end

# up to `n_test` Halton points of the region inside the grid `knots`, apart from any data
function support_tests(knots, n_test)
    D = length(knots)
    candidates = halton_points(D, 8 * n_test; skip = 100_000)
    inside = Int[]
    for i in 1:size(candidates, 2)
        p = view(candidates, :, i)
        in_grid = all(first(knots[d]) <= p[d] <= last(knots[d]) for d in 1:D)
        if in_grid && support_inside(p)
            push!(inside, i)
        end
    end
    return candidates[:, inside[1:min(n_test, length(inside))]]
end

# the interpolant of a fitted grid, with the kernel the exact fit chose by default
function support_interpolant(knots, vals; derivative = 0)
    kernel = ConvolutionInterpolations._default_scattered_kernel(length(knots), :exact,
                                                                 false)
    return convolution_interpolation(knots, vals; kernel = kernel, bc = :poly,
                                     derivative = derivative)
end

# the local spacings by a search over all pairs, with the package's definition
function support_brute_spacings(pts)
    D, Np = size(pts)
    m = min(ConvolutionInterpolations._SUPPORT_NEIGHBOURS, Np - 1)
    scale = (ConvolutionInterpolations._unit_ball_volume(D) / m)^(1 / D)
    spacings = zeros(Np)
    for p in 1:Np
        d2 = [sum(abs2, pts[:, q] .- pts[:, p]) for q in 1:Np]
        spacings[p] = sqrt(partialsort!(d2, m + 1)) * scale
    end
    return spacings
end

@testset "fit_scattered: support = :data" begin

    @testset "local spacing of the data" begin
        println("    - Testing the local spacing estimate")
        spacing_of = ConvolutionInterpolations._scattered_local_spacings
        # a square lattice returns its own spacing, to a few percent
        a = 0.05
        lattice = [d == 1 ? a * (i - 1) : a * (j - 1) for d in 1:2, i in 1:20, j in 1:20]
        spacings = sort(spacing_of(reshape(lattice, 2, 400), Val(2)))
        middle = spacings[200]
        println("      lattice spacing $a, estimate $(round(middle, sigdigits = 4))")
        @test isapprox(middle, a; rtol = 0.05)
        # the bucket search agrees with a search over all pairs
        for D in (2, 3)
            pts = support_points(D, 500)
            fast = spacing_of(pts, Val(D))
            slow = support_brute_spacings(pts)
            difference = maximum(abs.(fast .- slow) ./ slow)
            println("      $(D)D, 500 points: largest relative difference to the search " *
                    "over all pairs $(round(difference, sigdigits = 2))")
            @test difference < 1e-12
        end
    end

    @testset "knots near the data are kept" begin
        println("    - Testing the knots that the support keeps")
        kernels = (:a4, :a4)
        pts = support_points(2, 500)
        axes = ntuple(d -> range(minimum(pts[d, :]), maximum(pts[d, :]), length = 80), 2)
        At = ConvolutionInterpolations._scattered_interior_collocation(pts, kernels, axes)
        keep = ConvolutionInterpolations._scattered_support(pts, kernels, axes, 1.5, At)
        wide = ConvolutionInterpolations._scattered_support(pts, kernels, axes, 3.0, At)
        used = vec(sum(abs, At; dims = 2)) .> 0             # knots with a data weight
        println("      kept $(count(keep)) of $(length(keep)) knots at margin 1.5, " *
                "$(count(wide)) at margin 3")
        @test all(keep[used])
        @test count(keep) < 0.8 * length(keep)              # the empty part is left out
        @test all(wide[keep])                               # a wider margin keeps more
        @test count(wide) > count(keep)
    end

    @testset "fits an L-shaped region (2D)" begin
        println("    - Testing support = :data on an L-shaped region (2D)")
        pts = support_points(2, 2000)
        f = [support_bump(p) for p in eachcol(pts)]

        # the fit on every knot may lose positive definiteness on this grid; if it does,
        # its message names the support
        message = try
            fit_scattered(pts, f; mode = :exact, oversample = 6.0)
            ""
        catch err
            sprint(showerror, err)
        end
        if isempty(message)
            println("      support = :box solved this grid")
        else
            println("      support = :box failed, as expected on this grid")
            @test occursin("support = :data", message)
        end

        knots, vals, viol = fit_scattered(pts, f; mode = :exact, support = :data,
                                          oversample = 6.0)
        itp = support_interpolant(knots, vals)
        slope = support_interpolant(knots, vals; derivative = (1, 0))
        tests = support_tests(knots, 2000)
        values = [itp(p...) for p in eachcol(tests)]
        slopes = [slope(p...) for p in eachcol(tests)]
        worst = maximum(abs(values[i] - support_bump(p))
                        for (i, p) in enumerate(eachcol(tests)))
        at_data = maximum(abs(itp(p...) - f[i]) for (i, p) in enumerate(eachcol(pts)))
        println("      $(count(isfinite, vals)) of $(length(vals)) knots fitted, misfit " *
                "$(round(viol, sigdigits = 2)), error in the region " *
                "$(round(worst, sigdigits = 2)), at the data " *
                "$(round(at_data, sigdigits = 2))")
        @test size(vals) == length.(knots)
        @test viol < 1e-9
        @test at_data < 1e-8
        @test count(isfinite, vals) < div(length(vals), 2)  # most of the box is left out
        @test all(isfinite, values)                         # finite in the region,
        @test all(isfinite, slopes)                         # derivatives included
        @test worst < 1e-4
        @test isnan(itp(0.7, 0.7))                          # NaN away from the data
    end

    @testset "a margin that reaches every knot gives the fit of :box" begin
        println("    - Testing support = :data when every knot is kept")
        pts = halton_points(2, 400)
        f = [support_bump(p) for p in eachcol(pts)]
        knots_b, vals_b, viol_b = fit_scattered(pts, f; mode = :exact)
        knots_d, vals_d, viol_d = fit_scattered(pts, f; mode = :exact, support = :data,
                                                margin = 10.0)
        @test knots_d == knots_b
        @test vals_d == vals_b
        @test viol_d == viol_b
    end

    @testset "corner of three slabs (3D): solved by :cholesky" begin
        println("    - Testing support = :data in 3D")
        pts = support_points(3, 300)
        f = [support_bump(p) for p in eachcol(pts)]
        knots, vals, viol = fit_scattered(pts, f; mode = :exact, support = :data)
        itp = support_interpolant(knots, vals)
        at_data = maximum(abs(itp(p...) - f[i]) for (i, p) in enumerate(eachcol(pts)))
        println("      $(count(isfinite, vals)) of $(length(vals)) knots fitted, misfit " *
                "$(round(viol, sigdigits = 2)), interpolant at the data " *
                "$(round(at_data, sigdigits = 2))")
        @test viol < 1e-8
        @test at_data < 1e-7
        @test any(isnan, vals)
    end

    @testset "one-call interpolant" begin
        println("    - Testing convolution_interpolation(points, values; support = :data)")
        pts = support_points(2, 500)
        f = [support_bump(p) for p in eachcol(pts)]
        itp_direct = convolution_interpolation(pts, f; mode = :exact, support = :data)
        knots, vals, _ = fit_scattered(pts, f; mode = :exact, support = :data)
        itp_manual = support_interpolant(knots, vals)
        probes = support_tests(knots, 20)
        @test all(isapprox(itp_direct(p...), itp_manual(p...)) for p in eachcol(probes))
        # an antiderivative needs every knot
        @test_throws ArgumentError convolution_interpolation(pts, f; mode = :exact,
                                                             support = :data,
                                                             derivative = -1)
    end

    @testset "input the support rejects" begin
        println("    - Testing the input that support = :data rejects")
        pts = support_points(2, 200)
        f = [support_bump(p) for p in eachcol(pts)]
        # an unknown support, a margin that is not positive
        @test_throws ArgumentError fit_scattered(pts, f; mode = :exact, support = :sphere)
        @test_throws ArgumentError fit_scattered(pts, f; mode = :exact, support = :data,
                                                 margin = 0.0)
        # a smoothing fit, a nonuniform grid
        @test_throws ArgumentError fit_scattered(pts, f; mode = :smooth, support = :data)
        @test_throws ArgumentError fit_scattered(pts, f; mode = :exact, support = :data,
                                                 grid = :adaptive)
        # the solvers that keep every knot
        @test_throws ArgumentError fit_scattered(pts, f; mode = :exact, support = :data,
                                                 solver = :dual)
        @test_throws ArgumentError fit_scattered(pts, f; mode = :exact, support = :data,
                                                 solver = :qr)
        # data on a line
        x = reshape(collect(range(0.0, 1.0, length = 50)), 1, :)
        @test_throws ArgumentError fit_scattered(x, sin.(vec(x)); mode = :exact,
                                                 support = :data)
    end
end