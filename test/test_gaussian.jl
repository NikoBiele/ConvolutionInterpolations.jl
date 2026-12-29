println("\n" * "-"^60)
println("Testing smoothing kernels...")
println("-"^60)

println("    - Gaussian smoothing kernel")
@testset "Gaussian kernel" begin
    xs = range(0.0, 2π, length=50)
    vs = sin.(xs)

    for B in (0.3, 0.2, 0.1)
        itp = convolution_gaussian(xs, vs, B)
        # should be smooth and reasonably close to sin
        @test abs(itp(1.5) - sin(1.5)) < 0.1
    end

    # 2D
    xs2 = range(0.0, 2π, length=50)
    ys2 = range(0.0, 2π, length=50)
    vs2 = [sin(x)*cos(y) for x in xs2, y in ys2]
    B = 0.1
    itp2 = convolution_gaussian((xs2, ys2), vs2, B)
    @test maximum(abs.(itp2.(xs2, ys2') - vs2)) < 0.1
end

println("    - extrapolation of the Gaussian interpolant...")
@testset "Gaussian extrapolation" begin
    xs = range(0.0, 1.0, length = 60)
    vs = sin.(2 * pi .* xs)
    for extrap in (:line, :flat, :periodic, Line(), Flat())
        # 1D takes the keyword with a plain knot vector, as it does with a tuple
        itp = convolution_gaussian(xs, vs, 0.1; extrap)
        itp_tuple = convolution_gaussian((xs,), vs, 0.1; extrap)
        @test all(itp(x) == itp_tuple(x) for x in (-0.1, 0.4, 1.2))
    end
    # the value at the end of the grid, and one period further
    @test convolution_gaussian(xs, vs, 0.1; extrap = :flat)(1.2) ==
          convolution_gaussian(xs, vs, 0.1)(1.0)
    periodic = convolution_gaussian(xs, vs, 0.1; extrap = :periodic)
    @test isapprox(periodic(1.3), periodic(0.3); atol = 1e-12)
    # outside the grid by default, and the rule that needs a polynomial kernel
    @test_throws DomainError convolution_gaussian(xs, vs, 0.1)(1.2)
    @test_throws ArgumentError convolution_gaussian(xs, vs, 0.1; extrap = :natural)
    @test_throws ArgumentError convolution_gaussian((xs, xs), vs * vs', 0.1;
                                                    extrap = Natural())
end

println("    - Convolution_smooth")
@testset "convolution_smooth" begin
    # root-mean-square of an array: concentrated, unlike the maximum, which measures the
    # tail of the noise distribution and fluctuates strongly between noise draws
    rms(v) = sqrt(sum(abs2, v) / length(v))
    # the noise comes from `stable_randn` (test_helpers.jl), one seed per test set, so every
    # run sees the same numbers on every Julia version

    @testset "1D smooth recovers signal" begin
        xs = range(0.0, 2π, length=200)
        signal = sin.(xs)
        noisy  = signal .+ 0.1 .* stable_randn(1, 200)
        smoothed = convolution_smooth(xs, noisy, 0.05)
        # smoothing must remove most of the noise: error well below the noise level
        # (measured 0.29)
        @test rms(smoothed .- signal) < 0.45 * rms(noisy .- signal)
        @test length(smoothed) == length(xs)
        @test eltype(smoothed) == Float64
    end

    @testset "1D smooth with clean signal" begin
        xs = range(0.0, 2π, length=200)
        signal = cos.(xs)
        smoothed = convolution_smooth(xs, signal, 0.05)
        # clean signal should be nearly unchanged for moderate B
        @test maximum(abs.(smoothed .- signal)) < 0.15
    end

    @testset "2D smooth recovers signal" begin
        xs = range(0.0, 2π, length=100)
        ys = range(0.0, 2π, length=100)
        signal   = [sin(x)*cos(y) for x in xs, y in ys]
        noisy    = signal .+ 0.1 .* stable_randn(2, 100, 100)
        smoothed = convolution_smooth((xs, ys), noisy, 0.05)
        @test size(smoothed) == (100, 100)
        @test eltype(smoothed) == Float64
        # error well below the noise level (measured 0.21)
        @test rms(smoothed .- signal) < 0.35 * rms(noisy .- signal)
    end

    @testset "3D smooth recovers signal" begin
        xs = range(0.0, 2π, length=100)
        signal   = [sin(x)*cos(y)*sin(z) for x in xs, y in xs, z in xs]
        noisy    = signal .+ 0.1 .* stable_randn(3, 100, 100, 100)
        smoothed = convolution_smooth((xs, xs, xs), noisy, 0.05)
        @test size(smoothed) == (100, 100, 100)
        # error well below the noise level (measured 0.20)
        @test rms(smoothed .- signal) < 0.30 * rms(noisy .- signal)
    end

    @testset "smooth preserves array size" begin
        for N in (1, 2, 3)
            n  = 20
            ks = ntuple(_ -> range(0.0, 2π, length=n), N)
            vs = stable_randn(4, ntuple(_ -> n, N)...)
            sm = convolution_smooth(ks, vs, 0.5)
            @test size(sm) == size(vs)
            @test eltype(sm) == Float64
        end
    end

    @testset "stronger smoothing gives smoother result" begin
        xs = range(0.0, 2π, length=200)
        noisy = sin.(xs) .+ 0.3 .* stable_randn(5, 200)
        sm_weak   = convolution_smooth(xs, noisy, 0.5)
        sm_strong = convolution_smooth(xs, noisy, 0.05)
        # stronger smoothing (smaller B) should have smaller max second difference
        roughness(v) = maximum(abs.(diff(diff(v))))
        @test roughness(sm_strong) < roughness(sm_weak)
    end

end

@testset "constant preservation" begin
    println("    - constants to rounding, on and between the knots...")
    # The weights are divided by their sum, so a constant must come back to
    # rounding at every point, at the boundary as well as in the interior.
    # Also a regression test for an off-by-one that left the ghost slot
    # adjacent to the data at zero, dropping one kernel tap per boundary
    # (16% of the weight at B=0.1).
    for T in (Float64, Float32), B in (0.05, 0.1, 0.3, 0.5), C in (1, 100)
        xs = range(T(0), T(2 * pi), length = 161)
        itp = convolution_gaussian(xs, fill(T(C), 161), B)
        points = range(T(0), T(2 * pi), length = 401)
        @test maximum(abs.(itp.(points) .- T(C))) <= 50 * eps(T) * C
    end
    xs = range(0.0, 2 * pi, length = 161)
    @test_throws ArgumentError convolution_gaussian(xs, fill(1.0, 161), 0.6)
end

@testset "a straight line between the knots" begin
    println("    - the shift of a straight line between the knots...")
    # The weighted mean of the knot positions differs from the point itself
    # by up to 2*pi*q/B cells, with q = exp(-pi^2/B) (Poisson summation)
    xs = range(0.0, 2 * pi, length = 161)
    points = range(0.0, 2 * pi, length = 401)
    for B in (0.05, 0.1, 0.3, 0.5)
        itp = convolution_gaussian(xs, collect(xs), B)
        shift = 2 * pi * exp(-pi^2 / B) / B * step(xs)
        @test maximum(abs.(itp.(points) .- points)) <= 2 * shift + 1e-12
    end
end

@testset "linear reproduction" begin
    # The ghost fallback fits a line and extrapolates it, and the kernel
    # is symmetric with weights summing to one, so an exactly linear
    # input must come back unchanged everywhere. Fails if the ghost
    # count, the ghost values, or the mean offset are wrong.
    xs = range(0.0, 2π, length=161)
    for B in (0.05, 0.1, 0.5), (a, b) in ((0.0, 1.0), (5.0, -2.0))
        y  = a .+ b .* collect(xs)
        sm = convolution_smooth(xs, y, B)
        @test maximum(abs.(sm .- y)) < 1e-10 * maximum(abs, y)
    end

    xs2 = range(0.0, 2π, length=60)
    y2  = [1.0 + 2x - 3yv for x in xs2, yv in xs2]
    sm2 = convolution_smooth((xs2, xs2), y2, 0.1)
    @test maximum(abs.(sm2 .- y2)) < 1e-10 * maximum(abs, y2)
end

@testset "offset invariance" begin
    # Smoothing commutes with adding a constant. Fails if any ghost value
    # carries a stray mean term.
    xs = range(0.0, 2π, length=161)
    base = sin.(xs) .+ 0.3 .* sin.(4 .* xs)
    for B in (0.05, 0.1, 0.5), C in (1.0, 1e3, 1e6)
        s0 = convolution_smooth(xs, base, B)
        sC = convolution_smooth(xs, base .+ C, B)
        @test maximum(abs.(sC .- C .- s0)) < 1e-9 * max(1.0, C)
    end
end

@testset "boundary symmetry" begin
    # Left and right boundaries must be handled identically: reversing the
    # input must reverse the output.
    xs = range(0.0, 2π, length=101)
    y  = exp.(-collect(xs)) .+ 0.2 .* sin.(3 .* collect(xs))
    for B in (0.05, 0.1, 0.5)
        @test maximum(abs.(reverse(convolution_smooth(xs, y, B)) .-
                            convolution_smooth(xs, reverse(y), B))) < 1e-12
    end
end

@testset "rounded knots do not shift the evaluation" begin
    println("    - knots given as a vector, Float32...")
    # On a long Float32 grid the difference of two neighbouring knots is far from the
    # spacing. A range holds the spacing itself, so it is the reference.
    xs = range(1.0f0, 2.0f0, length = 10001)
    x = collect(xs)
    from_range = convolution_gaussian(xs, x, 0.1f0)
    from_vector = convolution_gaussian(x, x, 0.1f0)
    for p in (1.1f0, 1.5f0, 1.9f0)
        @test isapprox(from_vector(p), from_range(p); atol = 2e-6)
    end

    # the ghost knots continue the grid with its mean spacing, to one rounding
    x = collect(range(1000.0f0, 1001.0f0, length = 1001))
    extended = ConvolutionInterpolations.extend_vector(x, 9)
    @test abs(Float64(extended[1]) - (1000 - 0.009)) <= eps(1000.0f0)
    @test abs(Float64(extended[end]) - (1001 + 0.009)) <= eps(1000.0f0)

    # Float64 knots with Float32 data
    itp = convolution_gaussian(range(0.0, 1.0, length = 50), ones(Float32, 50), 0.1)
    @test itp(0.5) isa Float32
end