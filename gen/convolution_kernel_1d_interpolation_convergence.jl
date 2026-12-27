using ConvolutionInterpolations
using CairoMakie
using Interpolations
using FastChebInterp
using LaTeXStrings

kernel = :b5
G = Float64
functions = [
    "Sinusoid"                       => x -> sin(x),
    "High-degree polynomial"         => x -> sum([(-1)^i*x^i for i in 1:15]),
    "Runge, peak at left end"        => x -> 1 / (1 + 25 * (x + 1)^2),
    "Runge, peak near left end"      => x -> 1 / (1 + 25 * (x + 0.8)^2),
    "Boundary layer"                 => x -> exp(-20 * (x + 1)),
    "Oscillation"                    => x -> cos(20 * x),
    "Steep in the middle"            => x -> tanh(10 * x)]
xf = [G(-1) + 2*G(i)/G(11_000) for i in 0:11_000]

n = 100
ns = unique(trunc.(Int, 10.0 .^([1 + 3.0 * i/(n-1) for i in 0:(n-1)])))

itp_kernel_poly_errors = zeros(G, length(ns), length(keys(functions)))
itp_kernel_detect_errors = zeros(G, length(ns), length(keys(functions)))

for key in 1:length(functions)
    yf = functions[key][2].(xf)
    count = 0
    for n in ns
        count += 1
        println("n = $n")

        xr = [G(-1.0)+G(2*i)/G(n-1) for i in 0:(n-1)]

        itp_kernel_poly = convolution_interpolation(xr, functions[key][2].(xr); kernel=kernel, bc=:poly);
        itp_kernel_detect = convolution_interpolation(xr, functions[key][2].(xr); kernel=kernel, bc=:detect);

        itp_kernel_poly_errors[count, key] = maximum(abs.(itp_kernel_poly.(xf) - yf))
        itp_kernel_detect_errors[count, key] = maximum(abs.(itp_kernel_detect.(xf) - yf))
    end
end

fig = Makie.Figure(; size=(1200, 800))
ax = Makie.Axis(fig[1, 1],
    xlabel = L"\text{Total Number of Sample Points}",
    ylabel = L"\text{Maximum Absolute Error}",
    title = L"Convergence of interpolation on $f(x),\; x \in [-1;1]$", # 1/(1 + 25x²)
    titlesize = 24,
    xlabelsize = 20,
    ylabelsize = 20,
    xscale = log10,
    yscale = log10,
    limits = ((10, 10^4), (1e-16, 1e0))
)

# Plot the lines
# thicker lines with markers
Makie.lines!(ax, ns, itp_kernel_poly_errors[:,1], label="'$kernel' (poly, $(functions[1][1]))", linewidth=3, color=:green, linestyle=:dash)
Makie.lines!(ax, ns, itp_kernel_detect_errors[:,1], label="'$kernel' (detect, $(functions[1][1]))", linewidth=3, color=:green, linestyle=:solid)
Makie.lines!(ax, ns, itp_kernel_poly_errors[:,2], label="'$kernel' (poly, $(functions[2][1]))", linewidth=3, color=:red, linestyle=:dash)
Makie.lines!(ax, ns, itp_kernel_detect_errors[:,2], label="'$kernel' (detect, $(functions[2][1]))", linewidth=3, color=:red, linestyle=:solid)
Makie.lines!(ax, ns, itp_kernel_poly_errors[:,3], label="'$kernel' (poly, $(functions[3][1]))", linewidth=3, color=:yellow, linestyle=:dash)
Makie.lines!(ax, ns, itp_kernel_detect_errors[:,3], label="'$kernel' (detect, $(functions[3][1]))", linewidth=3, color=:yellow, linestyle=:solid)
Makie.lines!(ax, ns, itp_kernel_poly_errors[:,4], label="'$kernel' (poly, $(functions[4][1]))", linewidth=3, color=:blue, linestyle=:dash)
Makie.lines!(ax, ns, itp_kernel_detect_errors[:,4], label="'$kernel' (detect, $(functions[4][1]))", linewidth=3, color=:blue, linestyle=:solid)
Makie.lines!(ax, ns, itp_kernel_poly_errors[:,5], label="'$kernel' (poly, $(functions[5][1]))", linewidth=3, color=:magenta, linestyle=:dash)
Makie.lines!(ax, ns, itp_kernel_detect_errors[:,5], label="'$kernel' (detect, $(functions[5][1]))", linewidth=3, color=:magenta, linestyle=:solid)
Makie.lines!(ax, ns, itp_kernel_poly_errors[:,6], label="'$kernel' (poly, $(functions[6][1]))", linewidth=3, color=:purple, linestyle=:dash)
Makie.lines!(ax, ns, itp_kernel_detect_errors[:,6], label="'$kernel' (detect, $(functions[6][1]))", linewidth=3, color=:purple, linestyle=:solid)
Makie.lines!(ax, ns, itp_kernel_poly_errors[:,7], label="'$kernel' (poly, $(functions[7][1]))", linewidth=3, color=:brown, linestyle=:dash)
Makie.lines!(ax, ns, itp_kernel_detect_errors[:,7], label="'$kernel' (detect, $(functions[7][1]))", linewidth=3, color=:brown, linestyle=:solid)

# Makie.lines!(ax, ns, cerrors[:,1], label="Chebyshev", linewidth=3, color=:blue)

Makie.lines!(ax, [10, 10000], [1e-5*(1000/100)^7, 1e-5*(100/10000)^7],
       color=:black, linestyle=:dash, label=    L"\mathcal{O}(h^7)", linewidth=3)

# Add legend
Legend(fig[1, 2], ax, labelsize=20)

fig

# save("fig/convergence_interpolation_1d_runge.png", fig, px_per_unit=3)