using ConvolutionInterpolations
using CairoMakie

# The :b7 logo kernel
b_kernel = :b7

# An impulse shows the underlying kernel
x_knots = -9:1:9
y_knots = [xi == 0.0 ? 1.0 : zero(Float64) for xi in x_knots]

# Fine evaluation grid for smooth kernel plots
x_eval = range(-3, 3, length=2001)

mm2pt(mm) = mm * 72 / 25.4

fig = Figure(
    size = (mm2pt(180), mm2pt(180)),   # width × height of the printed figure
    fontsize = 20,                      # base size, in points on the poster
)

# --- B-series (bottom) ---
ax = Axis(fig[1, 1],
    xlabelsize = 20, ylabelsize = 20, titlesize = 24,
    backgroundcolor=:transparent,
    xgridvisible=false,
    ygridvisible=false,
    leftspinevisible=false,
    rightspinevisible=false,
    topspinevisible=false,
    bottomspinevisible=false,
    xticksvisible=false,
    yticksvisible=false,
    xticklabelsvisible=false,
    yticklabelsvisible=false)

itp = convolution_interpolation(x_knots, y_knots; kernel=b_kernel, fast=false)
kernel_vals = [itp.itp(xi) for xi in x_eval]
lines!(ax, collect(x_eval), kernel_vals, label="Interpolating", linewidth=20, color=:black)

display(fig)

# save("aauPoster/figures/logo_black_no_text.pdf", fig, px_per_unit=3)