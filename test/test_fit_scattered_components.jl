println("\n" * "-"^60)
println("Testing the exact scattered fit of values with components...")
println("-"^60)

using StaticArrays

# three scalar fields of a point (a column of the points matrix): a Runge bump, a wave and
# a polynomial
fitc_bump(p) = 1 / (1 + 25 * sum(abs2, p .- 0.5))
fitc_wave(p) = sin(3 * p[1]) * cos(2 * p[end])
fitc_poly(p) = sum(p)^2

# the three fields as one static vector per point
fitc_values(pts) = [SVector(fitc_bump(p), fitc_wave(p), fitc_poly(p)) for p in eachcol(pts)]

# the Halton points of an L-shaped region: the unit square without its upper right quarter
function fitc_L_points(Np)
    candidates = halton_points(2, Np)
    inside = [i for i in 1:Np if !(candidates[1, i] > 0.5 && candidates[2, i] > 0.5)]
    return candidates[:, inside]
end

# whether the fit of all components at once equals the fit of every component on its own:
# the same knots, the same grid (NaN knots included) and the largest of their violations;
# also returns the fitted grid
function fitc_equal_to_scalar_fits(pts, vals; kwargs...)
    knots, grid, viol = fit_scattered(pts, vals; mode = :exact, kwargs...)
    same = true
    worst = zero(viol)
    for m in 1:length(eltype(vals))
        ks, gs, vs = fit_scattered(pts, [v[m] for v in vals]; mode = :exact, kwargs...)
        same = same && ks == knots && isequal([g[m] for g in grid], gs)
        worst = max(worst, vs)
    end
    return same && viol == worst, grid
end

@testset "fit_scattered: values with components" begin

    @testset "equal to the fits of the components" begin
        println("    - every solver, an adaptive grid and the support against scalar fits")
        p1 = halton_points(1, 300)
        p2 = halton_points(2, 1000)
        p2_small = halton_points(2, 400)
        p3 = halton_points(3, 800)
        cases = (("1D :cholesky", p1, (;)),
                 ("2D :cholesky", p2, (;)),
                 ("2D :qr", p2_small, (; solver = :qr)),
                 ("2D adaptive grid", p2_small, (; grid = :adaptive)),
                 ("2D :dual", p2, (; solver = :dual)),
                 ("3D :dual by default", p3, (;)))
        for (label, pts, kwargs) in cases
            same, grid = fitc_equal_to_scalar_fits(pts, fitc_values(pts); kwargs...)
            println("      $label: equal to the scalar fits: $same")
            @test same
            @test eltype(grid) == SVector{3,Float64}
        end
        # the support leaves knots out: NaN in every component of those knots
        pL = fitc_L_points(1600)
        same, grid = fitc_equal_to_scalar_fits(pL, fitc_values(pL); support = :data)
        @test same
        @test any(v -> any(isnan, v), grid)
        @test all(v -> all(isnan, v) || !any(isnan, v), grid)
    end

    @testset "element types" begin
        println("    - matrices, and components of another precision than the points")
        pts = halton_points(2, 400)
        matrices = [SMatrix{2,2}(fitc_bump(p), fitc_wave(p), fitc_poly(p),
                                 fitc_bump(p) * fitc_wave(p)) for p in eachcol(pts)]
        same, grid = fitc_equal_to_scalar_fits(pts, matrices)
        @test same
        @test eltype(grid) == SMatrix{2,2,Float64,4}
        # Float32 components at Float64 points: the grid is promoted, as for scalar values
        vals32 = [SVector{3,Float32}(v) for v in fitc_values(pts)]
        same, grid = fitc_equal_to_scalar_fits(pts, vals32)
        @test same
        @test eltype(grid) == SVector{3,Float64}
        # Float32 points and components: solved in Float64, returned in Float32
        pts32 = Float32.(pts)
        knots, grid, viol = fit_scattered(pts32, vals32; mode = :exact)
        @test eltype(grid) == SVector{3,Float32}
        @test eltype(knots[1]) == Float32
        @test viol isa Float32
    end

    @testset "interpolant of a fitted vector field" begin
        println("    - values at the data points, and the curl and divergence of a " *
                "rotation")
        pts = halton_points(2, 500)
        vals = fitc_values(pts)
        itp = convolution_interpolation(pts, vals; mode = :exact)
        @test itp(0.4, 0.6) isa SVector{3,Float64}
        # the data are reproduced
        misfit = maximum(maximum(abs, itp(pts[1, i], pts[2, i]) - vals[i])
                         for i in 1:size(pts, 2))
        @test misfit < 1e-8
        # every component is the interpolant of its own fit
        for m in 1:3
            scalar = convolution_interpolation(pts, [v[m] for v in vals]; mode = :exact)
            @test isapprox(itp(0.4, 0.6)[m], scalar(0.4, 0.6); atol = 1e-12)
        end
        # a rotation about the origin: curl -2 and divergence 0 everywhere
        rotation = [SVector(p[2], -p[1]) for p in eachcol(pts)]
        itp_r = convolution_interpolation(pts, rotation; mode = :exact)
        @test isapprox(itp_r(0.4, 0.6), SVector(0.6, -0.4); atol = 1e-8)
        @test isapprox(convolution_curl(itp_r)(0.4, 0.6), -2; atol = 1e-5)
        @test isapprox(convolution_divergence(itp_r)(0.4, 0.6), 0; atol = 1e-5)
        # an antiderivative of a fit that left knots out is refused, also for components
        pL = fitc_L_points(1600)
        @test_throws ArgumentError convolution_interpolation(pL, fitc_values(pL);
                                                             mode = :exact,
                                                             support = :data,
                                                             derivative = (-1, 0))
    end

    @testset "what is refused, and the warning per component" begin
        println("    - mode = :smooth, other element types, a component that is not " *
                "reproduced")
        pts = halton_points(2, 400)
        vals = fitc_values(pts)
        # the smoothing fit is the default mode of both functions
        @test_throws ArgumentError fit_scattered(pts, vals)
        @test_throws ArgumentError convolution_interpolation(pts, vals)
        @test_throws ArgumentError fit_scattered(pts, vals; mode = :smooth,
                                                 grid = :adaptive)
        # vectors that are not static arrays
        plain = [[fitc_bump(p), fitc_wave(p)] for p in eachcol(pts)]
        @test_throws ArgumentError fit_scattered(pts, plain; mode = :exact)
        # a duplicated point whose values differ in component 2 only: that component is
        # fitted in the least-squares sense and the warning names it
        doubled = hcat(pts, pts[:, 1])
        conflicting = vcat(vals, [vals[1] + SVector(0.0, 1.0, 0.0)])
        result = @test_logs (:warn, r"of component 2") match_mode = :any fit_scattered(
            doubled, conflicting; mode = :exact, solver = :cholesky)
        @test result[3] > 0.1
    end
end