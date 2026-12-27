println("\n" * "-"^60)
println("Testing vector- and matrix-valued data...")
println("-"^60)

using StaticArrays

# The principle under test: an interpolant of data whose elements have components equals the
# scalar interpolants of the components, ghost values included.

# three scalar fields on the tensor grid `knots`: a smooth one, an oscillating one (whose
# boundaries the :detect rule rejects) and unrelated numbers
function vector_fields(knots::NTuple{N,Any}) where {N}
    smooth = [1 / (1 + 25 * sum(abs2, p)) for p in Iterators.product(knots...)]
    wavy = [sin(40 * sum(p)) + p[1]^2 for p in Iterators.product(knots...)]
    noise = stable_rand(N, length.(knots)...)
    return (smooth, wavy, noise)
end

# the scalar arrays `comps` as one array of static vectors
as_static_vectors(comps::NTuple{M,Any}) where {M} = SVector{M,Float64}.(comps...)

# whether every component of `value` agrees with its scalar in `scalars`, to `tol` relative
# to the scalar (absolute where the scalar is below one)
function components_agree(value, scalars, tol)
    return all(abs(value[m] - scalars[m]) <= tol * max(abs(scalars[m]), 1)
               for m in eachindex(scalars))
end

# the vector interpolant of the fields `comps` and the scalar interpolant of each field,
# built with the same keywords
function vector_and_scalars(knots, comps; kwargs...)
    vector = convolution_interpolation(knots, as_static_vectors(comps); kwargs...)
    scalars = map(c -> convolution_interpolation(knots, c; kwargs...), comps)
    return vector, scalars
end

# bytes allocated by one call, after a warm-up call and behind a function barrier
function vector_call_bytes(itp, x::NTuple{N,Float64}) where {N}
    itp(x...)
    return @allocated itp(x...)
end

@testset "vector-valued data" begin

    @testset "coefficients are those of the components" begin
        println("    - eager coefficients against the scalar coefficients, bit for bit...")
        k1 = (range(-1.0, 1.0, length = 41),)
        k2 = (range(-1.0, 1.0, length = 41), range(0.0, 1.0, length = 23))
        for knots in (k1, k2), kernel in (:a3, :b5, :b7),
            bc in (:detect, :poly, :linear, :quadratic, :periodic)
            vector, scalars = vector_and_scalars(knots, vector_fields(knots);
                                                 kernel = kernel, bc = bc, lazy = false)
            @test eltype(vector.itp.coefs) == SVector{3,Float64}
            @test vector.itp.coefs == as_static_vectors(map(s -> s.itp.coefs, scalars))
        end
    end

    @testset ":detect decides per component" begin
        println("    - a smooth and an oscillating component under :detect...")
        knots = ntuple(_ -> range(-1.0, 1.0, length = 41), 2)
        smooth, wavy, _ = vector_fields(knots)
        # for :a7 the polynomial rule of :detect is the one of :poly
        coefs(v, bc) = convolution_interpolation(knots, v; kernel = :a7, bc = bc,
                                                 lazy = false).itp.coefs
        # the two fields separate the rules: the smooth one takes the polynomial rule on
        # every line, the oscillating one the linear rule
        @test coefs(smooth, :detect) == coefs(smooth, :poly)
        @test coefs(wavy, :detect) == coefs(wavy, :linear)
        @test coefs(wavy, :linear) != coefs(wavy, :poly)
        # together in one array, each keeps the rule it has on its own
        both = coefs(SVector{2,Float64}.(smooth, wavy), :detect)
        @test both == SVector{2,Float64}.(coefs(smooth, :detect), coefs(wavy, :detect))
    end

    @testset "values and derivatives on uniform grids" begin
        println("    - values and derivatives against the scalar interpolants, 1D to 4D...")
        x = (0.3031, -0.2071, 0.1113, 0.0517)
        sizes = (101, 41, 21, 13)
        # dimension, keywords, tolerance (derivatives amplify rounding by 1/h per order)
        cases = ((1, (kernel = :a0,), 1e-13),
                 (1, (kernel = :a1,), 1e-13),
                 (1, (kernel = :b7, lazy = false), 1e-13),
                 (1, (kernel = :b7, derivative = 1, lazy = false), 1e-10),
                 (2, (kernel = :b7, lazy = false), 1e-13),
                 (2, (kernel = :b7, derivative = (1, 0), lazy = false), 1e-10),
                 (2, (kernel = (:b5, :a3), lazy = false), 1e-13),
                 (2, (kernel = (:a1, :b5), lazy = false), 1e-13),
                 (2, (kernel = :b7, lazy = true), 1e-13),
                 (3, (kernel = :a1,), 1e-13),
                 (3, (kernel = :b5, lazy = false), 1e-13),
                 (3, (kernel = :b5, lazy = true), 1e-13),
                 (4, (kernel = :a1,), 1e-13),
                 (4, (kernel = :a3, lazy = false), 1e-13),
                 (4, (kernel = :a3, lazy = true), 1e-13))
        for (N, kw, tol) in cases
            knots = ntuple(_ -> range(-1.0, 1.0, length = sizes[N]), N)
            vector, scalars = vector_and_scalars(knots, vector_fields(knots); kw...)
            point = x[1:N]
            value = vector(point...)
            @test value isa SVector{3,Float64}
            @test components_agree(value, map(s -> s(point...), scalars), tol)
        end
    end

    @testset "nonuniform grids" begin
        println("    - coefficients and values on nonuniform and mixed grids...")
        warped(n) = [u + 0.1 * sin(pi * u) for u in range(-1.0, 1.0, length = n)]
        x = (0.3031, -0.2071)
        # grid, keywords, tolerance
        cases = (((warped(61),), (kernel = :a0,), 1e-13),
                 ((warped(61),), (kernel = :a1,), 1e-13),
                 ((warped(61),), (kernel = :n3,), 1e-13),
                 ((warped(61),), (kernel = :b7,), 1e-13),
                 ((warped(61),), (kernel = :b7, derivative = 1), 1e-10),
                 ((warped(31), warped(27)), (kernel = :n3,), 1e-13),
                 ((warped(31), warped(27)), (kernel = :b5,), 1e-13),
                 ((range(-1.0, 1.0, length = 31), warped(27)), (kernel = :b5,), 1e-13))
        for (knots, kw, tol) in cases
            vector, scalars = vector_and_scalars(knots, vector_fields(knots); kw...)
            point = x[1:length(knots)]
            @test vector.itp.coefs == as_static_vectors(map(s -> s.itp.coefs, scalars))
            @test components_agree(vector(point...), map(s -> s(point...), scalars), tol)
        end
    end

    @testset "lazy boundary cells" begin
        println("    - lazy ghost values per component, against scalar lazy and eager...")
        cases = ((1, :b7, 101), (1, :a3, 101), (2, :b7, 41), (3, :b5, 21), (4, :a3, 13))
        worst = 0.0
        for (N, kernel, n) in cases, bc in (:detect, :poly, :periodic)
            knots = ntuple(_ -> range(-1.0, 1.0, length = n), N)
            comps = vector_fields(knots)
            lazy, lazy_scalars = vector_and_scalars(knots, comps; kernel = kernel,
                                                    bc = bc, lazy = true)
            eager, _ = vector_and_scalars(knots, comps; kernel = kernel, bc = bc,
                                          lazy = false)
            # the first and the last cell of every axis
            for corner in (-0.9993, 0.9993)
                point = ntuple(_ -> corner, N)
                value = lazy(point...)
                scalar_values = map(s -> s(point...), lazy_scalars)
                # each component has the ghost values of its scalar interpolant; the sum
                # over the stencil may run in another order, so they agree to rounding
                @test components_agree(value, scalar_values, 16 * eps())
                worst = max(worst, maximum(abs(value[m] - scalar_values[m]) for m in 1:3))
                @test components_agree(value, Tuple(eager(point...)), 1e-11)
            end
        end
        println("      largest difference to the scalar lazy interpolants: $worst")
    end

    @testset "antiderivatives" begin
        println("    - antiderivative values and stored tails against the components...")
        x = (0.3031, -0.2071, 0.1113)
        sizes = (101, 41, 21)
        cases = ((1, (kernel = :b7, derivative = -1)),
                 (1, (kernel = :b7, derivative = -2)),
                 (1, (kernel = :a1, derivative = -1)),
                 (1, (kernel = :b7, derivative = -1, fast = false)),
                 (2, (kernel = :b7, derivative = (-1, -1))),
                 (2, (kernel = :b7, derivative = (-1, 1))),
                 (3, (kernel = :b5, derivative = (-1, -1, -1))))
        for (N, kw) in cases
            knots = ntuple(_ -> range(-1.0, 1.0, length = sizes[N]), N)
            vector, scalars = vector_and_scalars(knots, vector_fields(knots); kw...)
            point = x[1:N]
            @test components_agree(vector(point...), map(s -> s(point...), scalars), 1e-9)
            # the stored tails: every moment array of every region, bit for bit
            tails = vector.itp.integral_tails
            scalar_tails = map(s -> s.itp.integral_tails, scalars)
            @test all(tails[r][q] == as_static_vectors(map(t -> t[r][q], scalar_tails))
                      for r in eachindex(tails) for q in eachindex(tails[r]))
        end
    end

    @testset "extrapolation" begin
        println("    - every extrapolation rule outside the grid...")
        x = (1.05, -0.2071)
        for N in (1, 2), extrap in (:flat, :line, :natural, :periodic)
            knots = ntuple(_ -> range(-1.0, 1.0, length = 41), N)
            vector, scalars = vector_and_scalars(knots, vector_fields(knots);
                                                 extrap = extrap)
            point = x[1:N]
            @test components_agree(vector(point...), map(s -> s(point...), scalars), 1e-10)
        end
        # the default rule throws outside the grid
        knots = (range(-1.0, 1.0, length = 41),)
        vector, _ = vector_and_scalars(knots, vector_fields(knots))
        @test_throws Exception vector(1.05)
    end

    @testset "call forms" begin
        println("    - keyword-free calls, bare knots, broadcast and array calls...")
        xs = range(-1.0, 1.0, length = 41)
        v1 = as_static_vectors(vector_fields((xs,)))
        # without keywords, knots as a bare range or a tuple: as with the default kernel
        reference = convolution_interpolation(xs, v1; kernel = :b7)
        @test convolution_interpolation(xs, v1)(0.3031) == reference(0.3031)
        @test convolution_interpolation((xs,), v1)(0.3031) == reference(0.3031)
        # integer knots are converted to the type of the components
        ki = (0:40, 0:40)
        itp_i = convolution_interpolation(ki, as_static_vectors(vector_fields(ki)))
        @test eltype(itp_i.itp.knots[1]) == Float64
        @test itp_i(12.3, 27.8) isa SVector{3,Float64}
        # broadcast and the array call return arrays of static vectors
        etp = convolution_interpolation(xs, v1; extrap = :line)
        q = [-0.71, 0.0, 0.33, 1.2]
        @test etp.(q) == [etp(p) for p in q]
        @test etp(q) == [etp(p) for p in q]
        @test eltype(etp(q)) == SVector{3,Float64}
        etp2 = convolution_interpolation((xs, xs), as_static_vectors(vector_fields((xs, xs)));
                                         extrap = :flat)
        r = [-0.5, 0.25]
        @test etp2(q, r) == [etp2(a, b) for a in q, b in r]
    end

    @testset "matrix-valued data" begin
        println("    - 2x2 static matrices as elements...")
        knots = ntuple(_ -> range(-1.0, 1.0, length = 41), 2)
        smooth, wavy, noise = vector_fields(knots)
        comps = (smooth, wavy, noise, smooth .+ wavy)
        data = SMatrix{2,2,Float64,4}.(comps...)
        itp = convolution_interpolation(knots, data; kernel = :b7, lazy = false)
        scalars = map(c -> convolution_interpolation(knots, c; kernel = :b7, lazy = false),
                      comps)
        @test itp.itp.coefs == SMatrix{2,2,Float64,4}.(map(s -> s.itp.coefs, scalars)...)
        value = itp(0.3031, -0.2071)
        @test value isa SMatrix{2,2,Float64,4}
        @test components_agree(value, map(s -> s(0.3031, -0.2071), scalars), 1e-13)
    end

    @testset "Gaussian interpolant, smoothing and resampling" begin
        println("    - convolution_gaussian, convolution_smooth, convolution_resample...")
        xs = range(-1.0, 1.0, length = 81)
        x = (0.3031, -0.2071)
        for knots in ((xs,), (xs, xs))
            comps = vector_fields(knots)
            data = as_static_vectors(comps)
            point = x[1:length(knots)]
            # the Gaussian interpolant, evaluated between the knots
            gauss = convolution_gaussian(knots, data, 0.1)
            expected = map(c -> convolution_gaussian(knots, c, 0.1)(point...), comps)
            @test components_agree(gauss(point...), expected, 1e-13)
            # smoothing on the knots
            smoothed = map(c -> convolution_smooth(knots, c, 0.05), comps)
            @test convolution_smooth(knots, data, 0.05) == as_static_vectors(smoothed)
            # resampling to a finer grid, without and with keywords
            fine = map(k -> range(first(k), last(k), length = 97), knots)
            resampled = map(c -> convolution_resample(knots, fine, c), comps)
            @test convolution_resample(knots, fine, data) == as_static_vectors(resampled)
            resampled_b5 = map(c -> convolution_resample(knots, fine, c; kernel = :b5),
                               comps)
            @test convolution_resample(knots, fine, data; kernel = :b5) ==
                  as_static_vectors(resampled_b5)
        end
    end

    @testset "evaluation does not allocate" begin
        println("    - allocations of vector evaluation, eager and lazy boundary...")
        knots = ntuple(_ -> range(-1.0, 1.0, length = 41), 2)
        data = as_static_vectors(vector_fields(knots))
        eager = convolution_interpolation(knots, data; kernel = :b7, lazy = false).itp
        lazy = convolution_interpolation(knots, data; kernel = :b7, lazy = true).itp
        @test vector_call_bytes(eager, (0.3031, -0.2071)) == 0
        @test vector_call_bytes(lazy, (-0.9993, -0.9993)) == 0
    end

    @testset "unsupported element types" begin
        println("    - elements that are neither numbers nor static arrays are rejected...")
        xs = range(0.0, 1.0, length = 21)
        # ordinary vectors and tuples as elements
        nested = [[sin(x), cos(x)] for x in xs]
        tuples = [(sin(x), cos(x)) for x in xs]
        for data in (nested, tuples)
            @test_throws ArgumentError convolution_interpolation(xs, data)
            @test_throws ArgumentError convolution_interpolation(xs, data; kernel = :b5)
            @test_throws ArgumentError ConvolutionInterpolation(xs, data)
            @test_throws ArgumentError convolution_gaussian(xs, data, 0.1)
            @test_throws ArgumentError convolution_resample((xs,), (xs,), data;
                                                            kernel = :b5)
        end
    end
end