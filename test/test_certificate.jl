# The certificate of the Lean proofs (formal/certificate.toml) against the package: the
# proofs are about the numbers the package uses, and the interpolant has the error the
# certificate states, up to the boundary.

using TOML

println("\n" * "-"^60)
println("Testing the package against the certificate of the Lean proofs...")
println("-"^60)

# an exact rational number of the certificate, stored as a string such as "-5//2"
certificate_rational(s::String) = parse(Rational{BigInt}, s)

# the polynomial pieces of a kernel in the package, as exact rationals
function package_pieces(kernel::Symbol)
    coefs = getfield(ConvolutionInterpolations, Symbol(kernel, "_coefs"))
    return [Rational{BigInt}.(coefs[Symbol("eq", i)]) for i in 1:length(coefs)]
end

# The error of the interpolant of x^n at position t of a grid cell, divided by the leading
# error term E(t) * h^n * n!, for a kernel of order n. For x^n there are no further terms,
# so the ratio is one wherever the certificate describes the error.
function error_ratio(kernel, order, error_term, bc, cell, t; lazy = false)
    x = range(big(1.0), big(2.0), length = 33)
    h = step(x)
    itp = convolution_interpolation(x, x .^ order; kernel, bc, lazy)
    point = x[cell] + t * h
    leading = evalpoly(t, error_term) * h^order * factorial(order)
    return (itp(point) - point^order) / leading
end

@testset "Certificate of the Lean proofs" begin
    path = joinpath(pkgdir(ConvolutionInterpolations), "formal", "certificate.toml")
    certificate = TOML.parsefile(path)
    CI = ConvolutionInterpolations

    @testset "every kernel with polynomial ghosts is covered" begin
        println("    - Testing which kernels the certificate covers")
        names = [Symbol(entry["name"]) for entry in certificate["kernel"]]
        @test issubset(keys(CI.GHOST_WIDTHS), names)
        @test :a1 in names
    end

    @testset "ghost point matrices" begin
        println("    - Testing the ghost point matrices")
        matrices = Dict(entry["width"] => reduce(vcat, permutedims.(entry["weights"]))
                        for entry in certificate["ghost_matrix"])
        @test matrices == CI.GHOST_MATRICES
        @test matrices[2] == CI.LINEAR_GHOST_MATRIX
        @test matrices[3] == CI.QUADRATIC_GHOST_MATRIX
    end

    for entry in certificate["kernel"]
        kernel = Symbol(entry["name"])
        println("    - Testing the certificate of :$kernel")
        order = entry["order"]
        error_term = certificate_rational.(entry["error_term"])

        @testset "numbers of :$kernel" begin
            pieces = [certificate_rational.(piece) for piece in entry["pieces"]]
            @test pieces == package_pieces(kernel)
            @test entry["max_derivative"] == CI._max_derivative_order(kernel, false)
            @test entry["first_nonzero_moment"] == CI._max_integral_order[kernel]
            if kernel != :a1
                @test entry["narrow_ghost_width"] == CI.GHOST_WIDTHS[kernel].narrow
                @test entry["wide_ghost_width"] == CI.GHOST_WIDTHS[kernel].wide
            end
        end

        @testset "error term of :$kernel" begin
            # the first, a middle and the last of the 32 cells
            for cell in (1, 16, 32), t in (big(3) / 10, big(4) / 5), lazy in (false, true)
                ratio = error_ratio(kernel, order, error_term, :detect, cell, t; lazy)
                @test ratio ≈ 1 rtol = 1e-20
            end
            # :poly has the same error in the interior
            ratio = error_ratio(kernel, order, error_term, :poly, 16, big(3) / 10)
            @test ratio ≈ 1 rtol = 1e-20
        end
    end
end

@testset "Narrow and wide ghost point matrices" begin
    CI = ConvolutionInterpolations

    @testset ":poly keeps the narrow matrix" begin
        println("    - Testing that :poly keeps the narrow matrix")
        for (kernel, widths) in CI.GHOST_WIDTHS
            widths.wide > widths.narrow || continue
            # x^narrow is beyond the narrow matrix and within the wide one
            x = range(big(1.0), big(2.0), length = 33)
            exact(p) = p^widths.narrow
            poly = convolution_interpolation(x, exact.(x); kernel, bc = :poly)
            ghost = 2 * x[1] - x[2]                  # the first ghost point
            narrow = CI.GHOST_MATRICES[widths.narrow][1, :]
            wide = CI.GHOST_MATRICES[widths.wide][1, :]
            @test !isapprox(sum(narrow .* exact.(x[1:widths.narrow])), exact(ghost);
                            rtol = 1e-20)
            @test sum(wide .* exact.(x[1:widths.wide])) ≈ exact(ghost) rtol = 1e-20
            # the two rules differ in the first cell
            detect = convolution_interpolation(x, exact.(x); kernel, bc = :detect)
            point = x[1] + step(x) / 3
            @test !isapprox(poly(point), detect(point); rtol = 1e-20)
        end
    end

    @testset ":detect falls back to the narrow matrix on short axes" begin
        println("    - Testing :detect on short axes")
        for (kernel, widths) in CI.GHOST_WIDTHS, lazy in (false, true)
            # one value too few for the wide matrix, and enough for the test of :detect
            n = widths.wide - 1
            n > widths.narrow || continue
            x = range(1.0, 2.0, length = n)
            poly = convolution_interpolation(x, exp.(x); kernel, bc = :poly, lazy)
            detect = convolution_interpolation(x, exp.(x); kernel, bc = :detect, lazy)
            @test all(poly(p) == detect(p) for p in range(1.0, 2.0, length = 23))
        end
    end
end