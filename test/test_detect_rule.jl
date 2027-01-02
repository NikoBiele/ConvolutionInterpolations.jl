println("\n" * "-"^60)
println("Testing the choice of bc = :detect between its three ghost rules...")
println("-"^60)

# The rule with the smallest estimated error at the left end of `values`, straight from the
# definition: no mean is subtracted, and everything is computed in BigFloat
function expected_detect_rule(values::Vector{Float64}, kernel::Symbol)
    CI = ConvolutionInterpolations
    order = CI.GHOST_WIDTHS[kernel].narrow
    y = big.(values)
    # the difference of a given order that starts at value `first`
    difference(k, first) = sum((-1)^i * binomial(k, i) * y[first + i] for i in 0:k)
    n = length(values)
    positions = 1:min(3, n - 3)
    quadratic = maximum(abs(difference(3, first)) for first in positions)
    linear = maximum(abs(difference(2, first)) for first in positions)
    if n <= order
        # too few values for the polynomial rule
        return quadratic < linear ? :quadratic : :linear
    end
    noise = maximum(abs(difference(order, first)) for first in 1:min(3, n - order))
    # noise of size s has differences of the size s * sqrt(binomial(2k, k))
    typical_size = sqrt(binomial(big(2 * order), order))
    polynomial = CI.GHOST_AMPLIFICATION[kernel] * noise / typical_size
    lowest, highest = extrema(y[1:min(n, order + 3)])

    if polynomial <= min(quadratic, linear) && noise <= highest - lowest
        return :detect
    elseif quadratic < linear
        return :quadratic
    else
        return :linear
    end
end

# The coefficients of 1D data on [0, 1], with the same rule on both sides
function detect_test_coefs(values::Vector{Float64}, kernel::Symbol, rule::Symbol)
    CI = ConvolutionInterpolations
    eqs = CI.get_equations_for_degree(kernel)
    step = 1 / (length(values) - 1)
    return CI.create_convolutional_coefs(values, (step,), (eqs,), ((rule, rule),),
                                         (kernel,), Val(false))
end

# The values of `f` at `n` points per axis on the unit cube, plus normal noise of the given
# size, and the knots
function detect_test_data(f, ::Val{N}, n::Int; noise = 0.0, seed = 1) where {N}
    knots = ntuple(_ -> range(0.0, 1.0, length = n), Val(N))
    values = [f(x) for x in Iterators.product(knots...)]
    return knots, values .+ noise .* stable_randn(seed, size(values)...)
end

# Points in the corner cell of the unit cube at the origin, for `n` data points per axis
function corner_cell(::Val{N}, n::Int) where {N}
    return Iterators.product(ntuple(_ -> range(0.0, 1 / (n - 1), length = 7), Val(N))...)
end

@testset "choice of :detect" begin
    kernels = (:a3, :a4, :a5, :a7, :b5, :b7, :b9, :b11, :b13, :c7, :c9, :c13)

    @testset "the rule with the smallest estimated error" begin
        println("    - every kernel takes the rule with the smallest estimated error...")
        axis = range(0.0, 1.0, length = 40)
        chosen = Set{Symbol}()
        for kernel in kernels
            num_ghost = ConvolutionInterpolations.get_equations_for_degree(kernel) - 1
            agree = true
            for noise in (0.0, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1), seed in 1:10
                values = exp.(axis) .* cos.(4 .* axis) .+ noise .* stable_randn(seed, 40)
                rule = expected_detect_rule(values, kernel)
                push!(chosen, rule)
                ghosts = detect_test_coefs(values, kernel, :detect)[1:num_ghost]
                # :linear and :quadratic must give exactly these ghost points, and where the
                # polynomial rule is expected neither of them may
                for other in (:linear, :quadratic)
                    same = ghosts == detect_test_coefs(values, kernel, other)[1:num_ghost]
                    agree &= same == (other === rule)
                end
            end
            @test agree
        end
        # the data call for each of the three rules
        @test chosen == Set((:detect, :quadratic, :linear))
    end

    @testset "axes with few points" begin
        println("    - short axes choose between the quadratic and the linear rule...")
        chosen = Set{Symbol}()
        for kernel in kernels
            num_ghost = ConvolutionInterpolations.get_equations_for_degree(kernel) - 1
            width = ConvolutionInterpolations.GHOST_WIDTHS[kernel].narrow
            agree = true
            lazy_agrees = true
            for n in 4:width, noise in (0.0, 1e-2, 1.0), seed in 1:5
                axis = range(0.0, 1.0, length = n)
                values = exp.(axis) .* cos.(3 .* axis) .+ noise .* stable_randn(seed, n)
                rule = expected_detect_rule(values, kernel)
                push!(chosen, rule)
                ghosts = detect_test_coefs(values, kernel, :detect)[1:num_ghost]
                agree &= ghosts == detect_test_coefs(values, kernel, rule)[1:num_ghost]
                # a lazy interpolant makes the same choice, at both ends
                f = convolution_interpolation(axis, values; kernel)
                f_lazy = convolution_interpolation(axis, values; kernel, lazy = true)
                lazy_agrees &= isapprox(f.(0.0:0.05:1.0), f_lazy.(0.0:0.05:1.0);
                                        rtol = 1e-12)
            end
            @test agree
            @test lazy_agrees
            # three points leave no choice
            values = [1.0, 2.0, 4.0]
            @test detect_test_coefs(values, kernel, :detect) ==
                  detect_test_coefs(values, kernel, :linear)
        end
        @test chosen == Set((:quadratic, :linear))

        # a parabola is exact with four points per axis, corners included
        parabola(x) = sum(x)^2 + x[1]
        for dims in (Val(1), Val(2), Val(3)), kernel in (:a4, :b7, :c13),
            lazy in (false, true)

            knots, values = detect_test_data(parabola, dims, 4)
            f = convolution_interpolation(knots, values; kernel, lazy)
            x = ntuple(d -> 0.05 * d, dims)
            @test f(x...) ≈ parabola(x) rtol = 1e-12
        end
    end

    @testset "amplification of noise" begin
        println("    - the amplification of noise in the table is that of the kernels...")
        # A change of one data value, too small to change the rule, gives the weight of this
        # value. The cubic is reproduced by the polynomial rule of every kernel.
        axis = range(big(0.0), big(1.0), length = 20)
        cubic = collect(axis) .^ 3
        change = big(1e-20)
        cell = range(big(0.0), step(axis), length = 41)
        for kernel in kernels
            unchanged = convolution_interpolation(axis, cubic; kernel, bc = :detect)
            sums = zeros(BigFloat, length(cell))
            for j in eachindex(cubic)
                values = copy(cubic)
                values[j] += change
                changed = convolution_interpolation(axis, values; kernel, bc = :detect)
                sums .+= abs.(changed.(cell) .- unchanged.(cell)) ./ change
            end
            tabulated = ConvolutionInterpolations.GHOST_AMPLIFICATION[kernel]
            @test maximum(sums) ≈ tabulated rtol = 0.01
        end
    end

    @testset "integral of :c13 over a cube" begin
        println("    - :detect keeps the accuracy of :c13 in the corners of a cube...")
        # integral of exp(x) cos(4x) over [0, 1]
        exact = (exp(1.0) * (cos(4.0) + 4 * sin(4.0)) - 1) / 17
        smooth(x) = prod(t -> exp(t) * cos(4 * t), x)
        for (n, tolerance) in ((17, 1e-11), (33, 1e-12))
            knots, values = detect_test_data(smooth, Val(3), n)
            F = convolution_interpolation(knots, values; kernel = :c13, bc = :detect,
                                          derivative = -1)
            @test F(1.0, 1.0, 1.0) ≈ exact^3 rtol = tolerance
        end
    end

    @testset "noise in the corners" begin
        println("    - in noisy corners :detect is close to the best of its three rules...")
        smooth(x) = exp(x[1]) * cos(4 * sum(x))
        for (dims, n) in ((Val(2), 33), (Val(3), 18)), kernel in (:b7, :c9, :c13),
            noise in (1e-8, 1e-6, 1e-4, 1e-2)

            # the largest error in the corner cell with each rule, over ten sets of noise
            worst = Dict(bc => 0.0 for bc in (:detect, :poly, :quadratic, :linear))
            lazy_agrees = true
            for seed in 1:10
                knots, values = detect_test_data(smooth, dims, n; noise, seed)
                for bc in keys(worst)
                    f = convolution_interpolation(knots, values; kernel, bc)
                    for x in corner_cell(dims, n)
                        worst[bc] = max(worst[bc], abs(f(x...) - smooth(x)))
                    end
                end
                # a lazy interpolant makes the same choice
                f = convolution_interpolation(knots, values; kernel, bc = :detect)
                f_lazy = convolution_interpolation(knots, values; kernel, bc = :detect,
                                                   lazy = true)
                x = ntuple(_ -> 0.3 / (n - 1), dims)
                lazy_agrees &= isapprox(f(x...), f_lazy(x...); rtol = 1e-12)
            end
            best = min(worst[:poly], worst[:quadratic], worst[:linear])
            @test worst[:detect] < 10 * best
            @test lazy_agrees
        end
    end

    @testset "steps and kinks in the corners" begin
        println("    - steps and kinks near a corner do not blow up...")
        # planes at several distances from the corner and with several slopes
        planes = [(offset, slope) for offset in 0.01:0.04:0.6, slope in (0.3, 1.0, 2.0)]
        for (dims, n) in ((Val(2), 33), (Val(3), 18)), kernel in (:b7, :c9, :c13),
            (shape, tolerance) in ((:step, 0.45), (:kink, 0.05))

            # how far the values leave the range of the data, in units of this range
            overshoot = 0.0
            for (offset, slope) in planes
                height(x) = x[1] + slope * x[2] + 0.7 * sum(x[3:end]; init = 0.0) - offset
                f(x) = shape === :step ? Float64(height(x) > 0) : max(height(x), 0.0)
                knots, values = detect_test_data(f, dims, n)
                lowest, highest = extrema(values)
                interpolant = convolution_interpolation(knots, values; kernel,
                                                        bc = :detect)
                for x in corner_cell(dims, n)
                    y = interpolant(x...)
                    outside = max(y - highest, lowest - y) / (highest - lowest)
                    overshoot = max(overshoot, outside)
                end
            end
            @test overshoot < tolerance
        end
    end
end
