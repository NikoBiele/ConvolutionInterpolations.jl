println("\n" * "-"^60)
println("Testing the ChainRules rules for calling an interpolant...")
println("-"^60)

using ChainRulesCore
using ForwardDiff
using StaticArrays

# Runge function in any number of dimensions
chain_runge(x...) = 1 / (1 + 25 * sum(abs2, x))

# the value from the reverse rule at the point `x`, and its pullback applied to one
function chain_reverse(etp, x::Tuple)
    v, pullback = rrule(etp, x...)
    return v, pullback(1.0)
end

# bytes allocated by the reverse rule and its pullback, after a warm-up call and behind a
# function barrier
function chain_reverse_bytes(etp, x::Tuple)
    chain_reverse(etp, x)
    return @allocated chain_reverse(etp, x)
end

@testset "ChainRules" begin
    xs = range(-1.0, 1.0, length = 201)
    v1 = chain_runge.(xs)
    v2 = [chain_runge(a, b) for a in xs, b in xs]
    etp1 = convolution_interpolation(xs, v1)
    etp2 = convolution_interpolation((xs, xs), v2)
    x = 0.3031
    p = (0.3031, -0.2071)
    gradient2 = ForwardDiff.gradient(q -> etp2(q[1], q[2]), collect(p))

    @testset "reverse rule" begin
        println("    - value, cotangents of the coordinates, the marker for the data")
        v, back = chain_reverse(etp1, (x,))
        @test isapprox(v, etp1(x); rtol = 1e-14)
        @test isapprox(back[2], ForwardDiff.derivative(etp1, x); rtol = 1e-13)
        # the derivative with respect to the data is marked as missing, not as zero
        @test back[1] isa ChainRulesCore.NotImplemented
        v, back = chain_reverse(etp2, p)
        @test isapprox(v, etp2(p...); rtol = 1e-14)
        @test isapprox(collect(back[2:3]), gradient2; rtol = 1e-13)
        # the pullback scales with the cotangent of the value
        _, pullback = rrule(etp2, p...)
        @test isapprox(collect(pullback(2.5)[2:3]), 2.5 .* gradient2; rtol = 1e-13)
        @test pullback(ZeroTangent())[2:3] == (ZeroTangent(), ZeroTangent())
        # arguments of mixed type
        _, back = chain_reverse(etp2, (x, 0))
        @test isapprox(back[2], ForwardDiff.derivative(a -> etp2(a, 0.0), x);
                       rtol = 1e-13)
    end

    @testset "forward rule" begin
        println("    - the tangent of the value along a direction")
        v, dv = frule((NoTangent(), 1.0, 0.0), etp2, p...)
        @test isapprox(v, etp2(p...); rtol = 1e-14)
        @test isapprox(dv, gradient2[1]; rtol = 1e-13)
        _, dv = frule((NoTangent(), 0.3, -0.7), etp2, p...)
        @test isapprox(dv, 0.3 * gradient2[1] - 0.7 * gradient2[2]; rtol = 1e-12)
        # a coordinate without a tangent
        _, dv = frule((NoTangent(), 1.0, ZeroTangent()), etp2, p...)
        @test isapprox(dv, gradient2[1]; rtol = 1e-13)
        # a tangent of the interpolant itself would be a derivative in the data
        @test_throws ArgumentError frule((1.0, 1.0, 0.0), etp2, p...)
    end

    @testset "data with components" begin
        println("    - columns of the Jacobian forward, its rows in reverse")
        field = [SVector(chain_runge(a, b), sin(3 * a) * cos(2 * b)) for a in xs, b in xs]
        etp = convolution_interpolation((xs, xs), field)
        J = convolution_jacobian(etp)(p...)
        v, dv = frule((NoTangent(), 0.0, 1.0), etp, p...)
        @test v isa SVector{2,Float64}
        @test isapprox(dv, J[:, 2]; rtol = 1e-13)
        _, pullback = rrule(etp, p...)
        @test isapprox(collect(pullback(SVector(1.0, 0.0))[2:3]), J[1, :]; rtol = 1e-13)
        cotangent = SVector(0.3, -0.7)
        @test isapprox(collect(pullback(cotangent)[2:3]), J' * cotangent; rtol = 1e-12)
    end

    @testset "outside the grid, and where there is no derivative" begin
        println("    - the extrapolation rules, nonuniform grids, :throw")
        flat = convolution_interpolation(xs, v1; extrap = :flat)
        @test chain_reverse(flat, (1.3,))[2][2] == 0
        for rule in (:line, :periodic, :natural)
            etp = convolution_interpolation(xs, v1; extrap = rule)
            @test isapprox(chain_reverse(etp, (1.3,))[2][2],
                           ForwardDiff.derivative(etp, 1.3); rtol = 1e-13)
        end
        xn = [u + 0.1 * sin(pi * u) for u in xs]
        nonuniform = convolution_interpolation(xn, chain_runge.(xn))
        @test_throws ArgumentError rrule(nonuniform, x)
        @test_throws ArgumentError frule((NoTangent(), 1.0), nonuniform, x)
        @test_throws DomainError rrule(etp1, 1.3)
    end

    @testset "no allocations" begin
        println("    - the reverse rule and its pullback do not allocate")
        @test chain_reverse_bytes(etp1, (x,)) == 0
        @test chain_reverse_bytes(etp2, p) == 0
    end
end