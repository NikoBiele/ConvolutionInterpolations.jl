println("\n" * "-"^60)
println("Testing nonuniform convergence of 0th, 1st, and 2nd derivatives in 1D...")
println("-"^60)

convergence_nu_kernels = [:b5]
expected_order_nonuniform = Dict(:b5 => 7)
# knots per grid, each about twice as fine as the one before
convergence_nu_sizes = [28, 56, 112]

# shared helper
function make_nonuniform_grid_convergence(n; a=0.0, b=1.0, strength=0.3)
    x = collect(range(a, b, length=n))
    h = (b - a) / (n - 1)
    for i in 2:n-1
        x[i] += strength * h * sin(3 * pi * (x[i] - a) / (b - a))
    end
    sort!(x)
    return x
end

@testset "1D nonuniform convergence d0" begin
    for kernel in convergence_nu_kernels
        println("    - 1D nonuniform convergence d0: ", kernel)
        errs = Float64[]
        for n in convergence_nu_sizes
            x_nu = make_nonuniform_grid_convergence(n)
            vals = sin.(2 * pi .* x_nu)
            itp = convolution_interpolation(x_nu, vals; kernel=kernel)
            test_pts = range(x_nu[1], x_nu[end], length=100)
            err = maximum(abs.(itp.itp.(test_pts) .- sin.(2 * pi .* test_pts)))
            push!(errs, err)
        end
        min_ratio = 2.0^(expected_order_nonuniform[kernel] - 1)
        @test errs[2] / errs[3] > min_ratio
        @test errs[1] / errs[2] > min_ratio
    end
end

@testset "1D nonuniform convergence d1" begin
    for kernel in convergence_nu_kernels
        println("    - 1D nonuniform convergence d1: ", kernel)
        errs = Float64[]
        for n in convergence_nu_sizes
            x_nu = make_nonuniform_grid_convergence(n; a=0.0, b=2*pi)
            vals = sin.(x_nu)
            itp_d1 = convolution_interpolation(x_nu, vals; kernel=kernel, derivative=1)
            test_pts = range(x_nu[1], x_nu[end], length=100)
            err = maximum(abs.(Float64[itp_d1(x) for x in test_pts] .- cos.(test_pts)))
            push!(errs, err)
        end
        min_ratio = 2.0^(expected_order_nonuniform[kernel] - 2)
        @test errs[2] / errs[3] > min_ratio
        @test errs[1] / errs[2] > min_ratio
    end
end

@testset "1D nonuniform convergence d2" begin
    for kernel in convergence_nu_kernels
        println("    - 1D nonuniform convergence d2: ", kernel)
        errs = Float64[]
        for n in convergence_nu_sizes
            x_nu = make_nonuniform_grid_convergence(n; a=0.0, b=2*pi)
            vals = sin.(x_nu)
            itp_d2 = convolution_interpolation(x_nu, vals; kernel=kernel, derivative=2)
            test_pts = range(x_nu[1], x_nu[end], length=100)
            err = maximum(abs.(Float64[itp_d2(x) for x in test_pts] .- (-sin.(test_pts))))
            push!(errs, err)
        end
        min_ratio = 2.0^(expected_order_nonuniform[kernel] - 3)
        @test errs[2] / errs[3] > min_ratio
        @test errs[1] / errs[2] > min_ratio
    end
end