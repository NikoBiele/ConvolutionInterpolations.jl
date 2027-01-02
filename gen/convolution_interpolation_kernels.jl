using ConvolutionInterpolations, CairoMakie;

# The function that is sampled and interpolated
test_function(x) = cos(x^2 / 9);

# One panel: the samples, the true function and the interpolant of every kernel
function kernel_panel!(position, title, kernels, x_data, x_fine)
    y_data = test_function.(x_data)
    ax = Axis(position; title, xlabel = "x", ylabel = "y")
    # the data points come first, so that the lines can be followed across them
    scatter!(ax, x_data, y_data; color = :red, strokecolor = :black, strokewidth = 1,
             markersize = 12, label = "Data points")
    lines!(ax, x_fine, test_function.(x_fine); color = :black, linewidth = 2,
           label = "True function")
    # the strongest color goes to the last kernel, whose curve lies on top
    palette = [Makie.wong_colors()[1:6]; Makie.RGBAf(0.6, 0.6, 0.6, 1.0);
               Makie.RGBAf(0.55, 0.35, 0.2, 1.0)]
    colors = reverse(palette[1:length(kernels)])
    for (color, kernel) in zip(colors, kernels)
        itp = convolution_interpolation(x_data, y_data; kernel)
        lines!(ax, x_fine, itp.(x_fine); color, linewidth = 1.5, label = ":$kernel")
    end
    axislegend(ax; position = :lb)
    return ax
end;

function kernel_figure()
    x_data = range(0, 10, length = 9)
    x_fine = range(0, 10, length = 1000)
    fig = Figure(size = (1100, 450), fontsize = 16)
    kernel_panel!(fig[1, 1], "Lower order kernels", (:a0, :a1, :a3, :a4, :a5, :a7),
                  x_data, x_fine)
    kernel_panel!(fig[1, 2], "Higher order kernels",
                  (:b5, :b7, :b9, :b11, :b13, :c7, :c9, :c13), x_data, x_fine)
    return fig
end;

fig = kernel_figure();
display(fig);

# one pixel per unit keeps the file small, since it is part of every download
# save("fig/convolution_interpolation_kernels.png", fig; px_per_unit = 1);