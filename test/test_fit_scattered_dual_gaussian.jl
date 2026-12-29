println("\n" * "-"^60)
println("Testing the sum of Gaussians in the dual solver of the exact scattered fit...")
println("-"^60)

using SparseArrays

# a test function of any dimension, called with a point (a column of the points matrix)
gaussian_runge(p) = 1 / (1 + sum(abs2, p))

# scattered points in [-1, 1]^D, the same on every Julia version
gaussian_points(D, Np) = 2 .* halton_points(D, Np) .- 1

# `A M⁺ A'` for `Np` points on a grid of `n` knots per axis with the weights of the sum of
# Gaussians, assembled in two ways: from the sum, and with a pass over the grid per point
function gaussian_matrices(D, Np, n, kernel, q)
    CI = ConvolutionInterpolations
    pts = gaussian_points(D, Np)
    knots = ntuple(d -> range(extrema(view(pts, d, :))..., length = n), D)
    kernels = ntuple(d -> kernel, D)
    modes = ntuple(d -> CI._dual_axis_modes(kernel, n, q, Float64), D)
    coefs, factors = CI._dual_gaussian_factors(modes, q, Float64)
    # the weights of every point along each axis, in the modes of that axis
    U = [Matrix(modes[d].V' *
                CI._scattered_axis_collocation(view(pts, d, :), kernel, knots[d]))
         for d in 1:D]
    from_sum = Matrix{Float64}(undef, Np, Np)
    CI._dual_gaussian_assemble!(from_sum, U, coefs, factors)
    # the operators that the pass over the grid needs
    sys = (A = sparse(CI._scattered_interior_collocation(pts, kernels, knots)'), U = U,
           w_inv = CI._dual_gaussian_weights(coefs, factors),
           Vt = ntuple(d -> Matrix(transpose(modes[d].V)), D),
           n_int = ntuple(d -> n, D))
    from_grid = Matrix{Float64}(undef, Np, Np)
    CI._dual_assemble_points!(from_grid, 1:Np, sys)
    return from_sum, from_grid
end

@testset "fit_scattered: sum of Gaussians in the dual solver" begin

    @testset "the two assemblies give the same matrix" begin
        println("    - Testing the assembly against a pass over the grid (3D to 5D)")
        # more points than one block of the matrix holds, and fewer
        for (D, Np, n, kernel, q) in ((3, 300, 7, :a4, 5), (4, 300, 6, :a3, 5),
                                      (4, 300, 6, :a1, 2), (5, 100, 5, :a1, 2))
            from_sum, from_grid = gaussian_matrices(D, Np, n, kernel, q)
            difference = maximum(abs, from_sum .- from_grid) / maximum(abs, from_grid)
            println("      $(D)D :$kernel, q = $q, $Np points: relative difference ",
                    round(difference, sigdigits = 2))
            @test difference < 1e-12
        end
    end

    @testset "the fit is the one of the sparse solver (4D)" begin
        # the grid is small, since the sparse factorization scales poorly from 4D
        println("    - Testing the 4D fit against :cholesky on a small grid")
        pts = gaussian_points(4, 150)
        f = [gaussian_runge(p) for p in eachcol(pts)]
        for (kernel, q) in ((:a1, 2), (:a3, 2), (:a3, 5))
            fits = map((:cholesky, :dual)) do solver
                fit_scattered(pts, f; kernel = kernel, mode = :exact, q = q, gridsize = 6,
                              solver = solver)
            end
            difference = maximum(abs, fits[1][2] .- fits[2][2])
            println("      :$kernel, q = $q: largest grid difference ",
                    round(difference, sigdigits = 2), ", :dual misfit ",
                    round(fits[2][3], sigdigits = 2))
            @test difference < 1e-4
            @test fits[2][3] < 1e-12
        end
    end

    @testset "six dimensions" begin
        println("    - Testing the 6D fit of a curved and of a linear function")
        pts = gaussian_points(6, 200)
        # points clear of the bounds of the data, apart from the data points
        inside = 0.8 .* (2 .* halton_points(6, 100; skip = 1000) .- 1)
        gaussian_plane(p) = 1 + sum(d * p[d] for d in eachindex(p))
        for (name, fun) in (("Runge", gaussian_runge), ("linear", gaussian_plane))
            f = [fun(p) for p in eachcol(pts)]
            itp = interpolate_scattered_fit(pts, f; kernel = :a1, mode = :exact, q = 2,
                                            gridsize = 4)
            at_data = maximum(abs(itp(p...) - fun(p)) for p in eachcol(pts))
            away = maximum(abs(itp(p...) - fun(p)) for p in eachcol(inside))
            println("      $name: error at the data ", round(at_data, sigdigits = 2),
                    ", away from the data ", round(away, sigdigits = 2))
            @test at_data < 1e-10
            if name == "linear"
                # no roughness of order 2: reproduced everywhere
                @test away < 1e-9
            end
        end
    end
end