println("\n" * "-"^60)
println("Testing column polynomials...")
println("-"^60)

# The exact column polynomials must equal the kernel itself exactly: on every column c
# (offset o = c − 1 − eqs), the column polynomial at τ equals K⁽ᵈ⁾(o + τ). Both sides are
# evaluated in exact rational arithmetic, for every kernel and every derivative order from
# −1 (antiderivative) up, at points spread over the column including both ends.
@testset "Column polynomials equal the kernels exactly" begin
    println("    - column polynomials equal the kernels")
    CI = ConvolutionInterpolations
    # Exact positions within a column, including both ends
    τs = [big(0)//1, big(1)//7, big(1)//3, big(1)//2, big(5)//8, big(9)//10, big(1)//1]
    # Every derivative order each kernel supports (−1 = antiderivative)
    derivatives = Dict(:a1 => -1:0,
                       :a3 => -1:1, :a4 => -1:1, :a5 => -1:1, :a7 => -1:1,
                       :b5 => -1:3, :b7 => -1:5, :b9 => -1:5, :b11 => -1:5, :b13 => -1:5,
                       :c7 => -1:4, :c9 => -1:5, :c13 => -1:8)
    for (kernel, ds) in derivatives, d in ds
        eqs = CI.get_equations_for_degree(kernel)
        # The kernel (or its derivative / antiderivative), evaluated exactly
        K = CI.ConvolutionKernel(Val(kernel), Val(d))
        # The exact column polynomials of the same kernel and order
        columns = CI._column_polynomials_exact(kernel, d)
        @test all(CI._poly_eval(columns[c], τ) == K(big(c - 1 - eqs) // 1 + τ)
                  for c in 1:2eqs, τ in τs)
    end
end

# The kernel weights at evaluation, in Float64, must be the exact column polynomials to
# rounding: for every kernel and derivative order the largest error is a few units in the
# last place of the largest weight. Weights computed from powers of the distance from an end
# of the interval, whose terms nearly cancel for wide kernels, do not pass.
@testset "Kernel weights are exact to rounding" begin
    println("    - rounding of the kernel weights")
    CI = ConvolutionInterpolations
    # positions within the interval that Float64 holds exactly, both ends included
    positions = 0//1:1//64:1//1
    for (kernel, max_order) in CI._max_derivative_uniform
        if kernel == :a0
            continue    # its weights are not polynomials
        end
        for derivative in 0:max_order
            columns = CI._column_polynomials_exact(kernel, derivative)
            largest_error = 0.0
            largest_weight = 0.0
            for t in positions
                exact = [CI._poly_eval(column, t) for column in columns]
                weights = CI._kernel_weights(Val(kernel), Val(derivative), Float64(t))
                errors = [abs(Rational{BigInt}(w) - e) for (w, e) in zip(weights, exact)]
                largest_error = max(largest_error, Float64(maximum(errors)))
                largest_weight = max(largest_weight, Float64(maximum(abs, exact)))
            end
            @test largest_error <= 5 * eps(Float64) * largest_weight
        end
    end
end

# Exact integral kernel values at integer offsets, for every order up to each kernel's cap.
# Order 1 must equal the antiderivative kernel itself; inside the support every order must
# equal the column polynomials; and at the support boundary the far-field formula must
# continue the column polynomials exactly, which confirms the per-kernel order caps.
@testset "Exact integral kernel values at integer offsets" begin
    CI = ConvolutionInterpolations
    println("    - exact integral kernel values at integer offsets")
    for (kernel, max_order) in CI._max_integral_order
        kernel == :a0 && continue                   # closed form, checked below
        eqs = CI.get_equations_for_degree(kernel)
        # order 1 against the antiderivative kernel, inside and outside the support
        K1 = CI.ConvolutionKernel(Val(kernel), Val(-1))
        @test all(CI._kernel_value_exact(kernel, 1, σ) == K1(big(σ) // 1)
                  for σ in -eqs-2:eqs+2)
        for q in 1:max_order
            columns = CI._column_polynomials_exact(kernel, -q)
            # inside the support, and at σ = −eqs: column c = σ + eqs + 1 at τ = 0
            @test all(CI._kernel_value_exact(kernel, q, σ) ==
                      CI._poly_eval(columns[σ + eqs + 1], big(0) // 1)
                      for σ in -eqs:eqs-1)
            # at σ = eqs the far field must equal the last column at τ = 1
            @test CI._kernel_value_exact(kernel, q, eqs) ==
                CI._poly_eval(columns[2eqs], big(1) // 1)
        end
    end
    # :a0 in closed form: K₁ = clamp(s, −½, ½); K₂ = s²/2 + 1/8 inside, |s|/2 outside
    @test [CI._kernel_value_exact(:a0, 1, σ) for σ in -2:2] == [-1//2, -1//2, 0, 1//2, 1//2]
    @test [CI._kernel_value_exact(:a0, 2, σ) for σ in -2:2] == [1, 1//2, 1//8, 1//2, 1]
end