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

# the first `Np` Halton points of the disc of the given centre and radius; `skip` selects a
# set that shares no point with the default one
function support_disc(centre, radius, Np; skip = 0)
    candidates = halton_points(2, 4 * Np; skip = skip)
    pts = zeros(2, Np)
    found = 0
    for i in 1:size(candidates, 2)
        offset = 2 .* candidates[:, i] .- 1        # a point of the square around the disc
        if found < Np && sum(abs2, offset) <= 1
            found += 1
            pts[1, found] = centre[1] + radius * offset[1]
            pts[2, found] = centre[2] + radius * offset[2]
        end
    end
    found == Np || error("support_disc: found only $found of $Np points")
    return pts
end

@testset "fit_scattered: support = :data on separate regions" begin

    @testset "groups of unknowns" begin
        println("    - Testing the groups of unknowns of a support in separate parts")
        CI = ConvolutionInterpolations
        # two data points, on the unknowns 1, 2 and 4, 5; unknown 3 is touched by neither
        A = CI.sparse([1, 1, 2, 2], [1, 2, 4, 5], ones(4), 2, 5)
        labels, groups = CI._support_groups(A, CI.spzeros(0, 5))
        @test groups == 3
        @test labels == [1, 1, 2, 3, 3]
        # a roughness row on the unknowns 2, 3 and 4 joins them all
        R = CI.sparse([1, 1, 1], [2, 3, 4], ones(3), 1, 5)
        labels, groups = CI._support_groups(A, R)
        @test groups == 1
        @test labels == [1, 1, 1, 1, 1]
    end

    @testset "points that determine the polynomials" begin
        println("    - Testing which points determine the polynomials of the roughness")
        determine = ConvolutionInterpolations._points_determine_polynomials
        # 2D, order 5: spread points do, points on a line do not, however many
        spread = halton_points(2, 40)
        @test determine(spread, collect(1:40), 5)
        @test determine(spread, collect(11:30), 5)
        t = range(0.0, 1.0, length = 30)
        oblique = vcat((0.7 .+ 0.2 .* t)', (0.15 .+ 0.15 .* t)')
        @test !determine(oblique, collect(1:30), 5)
        level = vcat(collect(t)', fill(0.3, 1, 30))
        @test !determine(level, collect(1:30), 5)
        # 3D, order 5: spread points do, points on a plane do not
        spread3 = halton_points(3, 60)
        @test determine(spread3, collect(1:60), 5)
        plane = vcat(spread[:, 1:40], (spread[1, 1:40] .+ spread[2, 1:40])')
        @test !determine(plane, collect(1:40), 5)
    end

    @testset "two regions with enough points" begin
        println("    - Testing a fit on two discs far apart")
        pts = hcat(support_disc((0.25, 0.25), 0.15, 400),
                   support_disc((0.75, 0.75), 0.15, 400; skip = 5000))
        f = [support_bump(p) for p in eachcol(pts)]
        knots, vals, viol = fit_scattered(pts, f; mode = :exact, support = :data)
        itp = support_interpolant(knots, vals)
        at_data = maximum(abs(itp(pts[:, i]...) - f[i]) for i in eachindex(f))
        println("      misfit $(round(viol, sigdigits = 2)), interpolant at the data " *
                "$(round(at_data, sigdigits = 2))")
        @test viol < 1e-8
        @test at_data < 1e-7
        @test any(isnan, vals)
    end

    @testset "a region that does not determine its fit" begin
        println("    - Testing the error for a region with too few or collinear points")
        disc = support_disc((0.25, 0.25), 0.15, 400)
        # ten points in a small disc far from the first: fewer than the 15 polynomials of
        # total degree below 5 in 2D
        few = hcat(disc, support_disc((0.8, 0.2), 0.03, 10; skip = 5000))
        f_few = [support_bump(p) for p in eachcol(few)]
        @test_throws ArgumentError fit_scattered(few, f_few; mode = :exact,
                                                 support = :data)
        @test_throws "it needs at least 15 points" fit_scattered(few, f_few; mode = :exact,
                                                                 support = :data)
        # thirty points on a line far from the disc: enough of them, but on a line
        t = range(0.0, 1.0, length = 30)
        collinear = hcat(disc, vcat((0.7 .+ 0.2 .* t)', (0.15 .+ 0.15 .* t)'))
        f_line = [support_bump(p) for p in eachcol(collinear)]
        @test_throws ArgumentError fit_scattered(collinear, f_line; mode = :exact,
                                                 support = :data)
        @test_throws "lie on a line" fit_scattered(collinear, f_line; mode = :exact,
                                                   support = :data)
    end
end