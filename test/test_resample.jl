println("\n" * "-"^60)
println("Testing convolution_resample...")
println("-"^60)

@testset "convolution_resample" begin

    @testset "1D resample preserves signal" begin
        println("    - 1D resample preserves signal")
        xs_in  = range(0.0, 2π, length=50)
        xs_out = range(0.0, 2π, length=100)
        signal = sin.(xs_in)
        result = convolution_resample((xs_in,), (xs_out,), signal)
        analytical = sin.(xs_out)
        @test length(result) == 100
        @test eltype(result) == Float64
        @test maximum(abs.(result .- analytical)) < 1e-5
    end

    @testset "1D resample kernel accuracy ordering" begin
        println("    - 1D resample kernel accuracy ordering")
        xs_in  = range(0.0, 2π, length=50)
        xs_out = range(0.0, 2π, length=100)
        signal = sin.(xs_in)
        analytical = sin.(xs_out)
        errors = map((:a1, :a3, :a4, :b5)) do k
            r = convolution_resample((xs_in,), (xs_out,), signal; kernel=k)
            maximum(abs.(r .- analytical))
        end
        # higher order kernels should be at least as accurate
        @test errors[1] >= errors[2] >= errors[3] >= errors[4]
    end

    @testset "1D resample with keywords and plain knots" begin
        println("    - 1D resample with keywords and plain knots")
        xs_in = range(0.0, 1.0, length = 41)
        xs_out = range(0.0, 1.0, length = 81)
        signal = sin.(2 .* xs_in)
        for keywords in ((; kernel = :b5), (; derivative = 1), (; bc = (:linear, :poly)),
                         (; kernel = :a4, derivative = 1, bc = :poly))
            @test convolution_resample(xs_in, xs_out, signal; keywords...) ==
                  convolution_resample((xs_in,), (xs_out,), signal; keywords...)
        end
        # and they take effect
        slope = convolution_resample(xs_in, xs_out, signal; derivative = 1)
        @test maximum(abs.(slope .- 2 .* cos.(2 .* xs_out))) < 1e-6
    end

    @testset "2D resample preserves signal" begin
        println("    - 2D resample preserves signal")
        xs_in  = range(0.0, 2π, length=50)
        xs_out = range(0.0, 2π, length=60)
        signal = [sin(x)*cos(y) for x in xs_in, y in xs_in]
        result = convolution_resample((xs_in, xs_in), (xs_out, xs_out), signal)
        analytical = [sin(x)*cos(y) for x in xs_out, y in xs_out]
        @test size(result) == (60, 60)
        @test eltype(result) == Float64
        @test maximum(abs.(result .- analytical)) < 1e-4
    end

    @testset "3D resample preserves signal" begin
        println("    - 3D resample preserves signal")
        xs_in  = range(0.0, 2π, length=40)
        xs_out = range(0.0, 2π, length=60)
        signal = [sin(x)*cos(y)*sin(z) for x in xs_in, y in xs_in, z in xs_in]
        result = convolution_resample((xs_in, xs_in, xs_in),
                    (xs_out, xs_out, xs_out), signal; kernel=:b7)
        analytical = [sin(x)*cos(y)*sin(z) for x in xs_out, y in xs_out, z in xs_out]
        @test size(result) == (60, 60, 60)
        @test maximum(abs.(result .- analytical)) < 1e-4
    end

    @testset "resample output size" begin
        println("    - Resample output size")
        for N in (1, 2, 3)
            n_in  = 20
            n_out = 35
            ks_in  = ntuple(_ -> range(0.0, 2π, length=n_in),  N)
            ks_out = ntuple(_ -> range(0.0, 2π, length=n_out), N)
            vs     = stable_randn(1, ntuple(_ -> n_in, N)...)
            result = convolution_resample(ks_in, ks_out, vs)
            @test size(result) == ntuple(_ -> n_out, N)
            @test eltype(result) == Float64
        end
    end

    @testset "resample derivative" begin
        println("    - Resample derivative")
        xs_in  = range(0.0, 2π, length=50)
        xs_out = range(0.0, 2π, length=100)
        signal = sin.(xs_in)
        result = convolution_resample((xs_in,), (xs_out,), signal; kernel=:b7, derivative=1)
        analytical = cos.(xs_out)
        @test maximum(abs.(result .- analytical)) < 1e-3
    end

end