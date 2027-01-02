# ConvolutionInterpolations.jl

High-order interpolation, differentiation, integration and smoothing on discrete samples in arbitrary dimensions.

[![Convolution kernels](fig/convolution_interpolation_kernels.png)](fig/convolution_interpolation_kernels.png)

ConvolutionInterpolations.jl interpolates data by convolution with a piecewise-polynomial kernel, from nearest-neighbour to 14th-order accuracy. It works on uniform and nonuniform grids in any number of dimensions. The interpolant is differentiated and integrated analytically, smoothed, or built from scattered points by fitting a grid to them, all through one interface.

- **High-order kernels**: up to 14th-order convergence on uniform and nonuniform grids
- **Exact evaluation**: kernel weights computed exactly from the polynomial pieces, in any precision
- **Fast evaluation**: allocation-free, and independent of the grid size on uniform grids
- **Any dimension**: separable kernels, with lazy construction for large grids
- **High-order derivatives**: continuous up to the 8th on uniform and nonuniform grids
- **Repeated integrals up to 14th order** on uniform grids, mixed per axis with derivatives, from the same samples
- **Scattered data**: smoothing fits with automatically chosen smoothing, or exact interpolation, with derivatives and integrals
- **Vector fields**: static vectors or matrices as values, on grids and from scattered points, with derivatives and integrals
- **Vector calculus**: gradient, Hessian, Laplacian, Jacobian, divergence and curl of the interpolant
- **Automatic differentiation**: ForwardDiff and ChainRules rules that read the analytic derivatives, and Enzyme without rules
- **Gaussian smoothing** of noisy gridded data and **grid-to-grid resampling**

## Documentation

The documentation lives at [convinterp.org](https://convinterp.org): concept pages for each capability, [benchmarks](https://convinterp.org/benchmarks/julia/) against Interpolations.jl, BSplineKit.jl, Dierckx.jl and the scattered-data packages, the [theory](https://convinterp.org/theory.html) behind the kernels, the [API reference](https://convinterp.org/julia/api.html) and the [release notes](https://convinterp.org/julia/releases.html). The same site documents [convinterp](https://github.com/NikoBiele/convinterp), the Python port with a Rust core by the same author.

## Installation

```julia
using Pkg
Pkg.add("ConvolutionInterpolations")
```

## A first example

A sine sampled at fifty points, interpolated with the default `:b7` kernel and evaluated between the samples, with its derivative and its integral from the same fifty values:

```julia
using ConvolutionInterpolations

x = range(0, 2π, length = 50)                             # fifty uniformly spaced samples
y = sin.(x)                                               # the values at the samples

itp = convolution_interpolation(x, y)                     # the interpolant, default kernel :b7
d_itp = convolution_interpolation(x, y; derivative = 1)   # the derivative of the interpolant
i_itp = convolution_interpolation(x, y; derivative = -1)  # its integral, zero at x = 0

itp(1.0), d_itp(1.0), i_itp(1.0)                          # evaluate between the samples
```

| | f(1) | f′(1) | ∫₀¹ f |
|:--|--:|--:|--:|
| from fifty samples | 0.841470984879974 | 0.540302305515489 | 0.459697694104658 |
| exact | 0.841470984807897 | 0.540302305868140 | 0.459697694131860 |

Nine to ten correct digits from fifty samples per period, and the error of the interpolant keeps falling as the 7th power of the spacing as samples are added.

## The interface at a glance

Every capability is a keyword of `convolution_interpolation`, or one of a few companion functions. Each call below is complete:

```julia
using ConvolutionInterpolations

# gridded data: a vector or range of knots per axis, and an array of values
xs = range(-1, 1, length = 41)                            # a uniform axis
ys = range(0, 2, length = 61)                             # another
z = [sin(3x) * cos(2y) for x in xs, y in ys]              # values on the 2D grid

itp = convolution_interpolation((xs, ys), z)              # 2D interpolant, default kernel :b7
itp(0.3, 1.2)                                             # evaluate anywhere inside the grid

itp_x = convolution_interpolation((xs, ys), z; derivative = (1, 0))    # ∂/∂x of the interpolant
itp_I = convolution_interpolation((xs, ys), z; derivative = (-1, -1))  # ∫∫ from the corner of the grid
itp_a4 = convolution_interpolation((xs, ys), z; kernel = :a4)          # a narrower kernel, cheaper in many dimensions

xn = sort(rand(30))                                       # nonuniform knots are detected automatically
itp_n = convolution_interpolation(xn, sin.(2π .* xn))     # default kernel :b5
itp_e = convolution_interpolation(xs, sin.(xs); extrap = :line)   # linear extrapolation outside the grid
xp = range(0, 2π, length = 65)                            # one period of periodic data, first value repeated as the last
itp_p = convolution_interpolation(xp, sin.(xp); bc = :periodic, extrap = :periodic)   # periodic at the ends, and repeating outside the grid

xl = range(0, 1, length = 400)                            # a large grid is built lazily by default:
itp_3d = convolution_interpolation((xl, xl, xl), rand(400, 400, 400))   # ghost points computed on the fly at the boundaries

z_smooth = convolution_smooth((xs, ys), z .+ 0.05 .* randn(41, 61), 0.1)   # Gaussian smoothing of noisy gridded data
z_fine = convolution_resample((xs, ys), (range(-1, 1, length = 201), range(0, 2, length = 301)), z)   # resample to a finer grid

# scattered data: a d × n matrix of points, one per column, and a vector of values
pts = rand(2, 800)
vals = [sin(3p[1]) * cos(2p[2]) for p in eachcol(pts)]
fit = fit_scattered(pts, vals)                            # fit a grid that reproduces every value
itp_s = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc)   # interpolate it with the settings of the fit
itp_sx = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc, derivative = (1, 0))   # and its derivative
noisy = vals .+ 0.05 .* randn(800)                        # noisy measurements
fit_n = fit_scattered(pts, noisy; mode = :smooth)         # smoothing fit, smoothing chosen by cross-validation
fit_n.info                                                # the chosen smoothing and the estimated noise
```

The docstrings (`?convolution_interpolation`, `?fit_scattered`, `?convolution_smooth`, `?convolution_resample`, `?convolution_gaussian`, and `?convolution_gradient` with the other calculus operators) describe every keyword; the [concept pages](https://convinterp.org) show each capability worked through.

## Vector fields, calculus and automatic differentiation

The values may be static vectors or matrices from StaticArrays.jl. The interpolant then returns that type, and every component is interpolated exactly as its own array would be. On a uniform grid the derivatives of an interpolant are available as operators that share its coefficients, and the same derivatives answer ForwardDiff and ChainRules, so an interpolant can sit inside code that is differentiated automatically:

```julia
using ConvolutionInterpolations, StaticArrays, ForwardDiff

xs = range(-1, 1, length = 101)                           # a uniform axis
f = [exp(-x^2 - y^2) for x in xs, y in xs]                # a scalar field on the 2D grid
v = [SVector(-y, x) for x in xs, y in xs]                 # a vector field: one static vector per grid point

itp = convolution_interpolation((xs, xs), f)              # the scalar interpolant
vtp = convolution_interpolation((xs, xs), v)              # the vector interpolant, which returns an SVector
vtp(0.3, 0.2)                                             # close to (-0.2, 0.3)

grad = convolution_gradient(itp)                          # the gradient of the interpolant, as a function
grad(0.3, 0.2)                                            # an SVector of the two partial derivatives
convolution_hessian(itp)(0.3, 0.2)                        # the 2 × 2 matrix of second derivatives
convolution_laplacian(itp)(0.3, 0.2)                      # its trace
convolution_jacobian(vtp)(0.3, 0.2)                       # a 2 × 2 matrix, one row per component
convolution_divergence(vtp)(0.3, 0.2)                     # 0 for this rotation
convolution_curl(vtp)(0.3, 0.2)                           # 2 for this rotation: the scalar curl in 2D

d2 = convolution_interpolation(itp; derivative = (2, 0))  # another derivative order, on the same coefficients

pts = rand(2, 500)                                        # scattered points, one per column
w = [SVector(-p[2], p[1]) for p in eachcol(pts)]          # the same vector field at the points
fit = fit_scattered(pts, w)                               # all components fitted at once
wtp = convolution_interpolation(fit.knots, fit.values; fit.kernel, fit.bc)   # the interpolant of the fitted grid
convolution_curl(wtp)(0.4, 0.6)                           # close to 2

ForwardDiff.gradient(p -> itp(p[1], p[2]), [0.3, 0.2])    # the same numbers as grad(0.3, 0.2)
ForwardDiff.derivative(t -> itp(t, 2t), 0.1)              # the interpolant inside differentiated code
```

The operators and the automatic-differentiation rules need a uniform grid and a kernel with the derivative; Hessian and Laplacian need a `b` kernel. Outside the grid, automatic differentiation returns the derivative of the extrapolated function, while the operators apply the extrapolation rule to each derivative. The ForwardDiff and ChainRules rules are with respect to the coordinates: derivatives with respect to the data are not implemented there, and Zygote reports them as `nothing`. Scattered vector fields are fitted with `mode = :exact`, the default of `fit_scattered`; `:smooth` is for scalar data.

Enzyme needs no rules: it differentiates an interpolant as it is, with respect to the coordinates on uniform and nonuniform grids, and with respect to the data on uniform grids. Two cases need care. On a nonuniform grid, derivatives with respect to the data fail with an error, because Enzyme cannot differentiate the construction of the interpolant. A lazy interpolant evaluated near a boundary requires Enzyme's runtime activity, and with it the derivatives with respect to the data are returned as zero, without an error. Build the interpolant with `lazy = false` when those derivatives are needed.

## Kernels

Uniform grids:

| Kernel | Degree | Continuity | Derivative range | Convergence | Stencil |
|--------|--------|------------|------------------|-------------|---------|
| `:a0`  | 0      | —          | -2..0            | 1st order   | 2ᴺ      |
| `:a1`  | 1      | C⁰         | -2..0            | 2nd order   | 2ᴺ      |
| `:a3`  | 3      | C¹         | -4..1            | 3rd order   | 4ᴺ      |
| `:a4`  | 3      | C¹         | -4..1            | 4th order   | 6ᴺ      |
| `:a5`  | 5      | C³         | -4..1            | 3rd order   | 6ᴺ      |
| `:a7`  | 7      | C⁵         | -4..1            | 3rd order   | 8ᴺ      |
| `:b5`  | 5      | C³         | -6..3            | 6th order   | 10ᴺ     |
| `:b7`  | 7      | C⁵         | -8..5            | 7th order   | 12ᴺ     |
| `:b9`  | 9      | C⁷         | -8..5            | 7th order   | 14ᴺ     |
| `:b11` | 11     | C⁹         | -8..5            | 7th order   | 16ᴺ     |
| `:b13` | 13     | C¹¹        | -8..5            | 7th order   | 18ᴺ     |
| `:c7`  | 7      | C⁴         | -8..4            | 8th order   | 10ᴺ     |
| `:c9`  | 9      | C⁵         | -10..5           | 10th order  | 12ᴺ     |
| `:c13` | 13     | C⁸         | -14..8           | 14th order  | 16ᴺ     |

As a rule, derivative `k` converges at `k` orders below the convergence order in the table. The range stops where a derivative would no longer be continuous or would converge below second order.

The cardinality and continuity of these kernels, as well as the degree of the polynomials they reproduce, which gives the convergence order, are proved in Lean for every kernel except `:a0`. The proofs and their scope are described in [formal/README.md](formal/README.md).

Nonuniform grids:

| Kernel | Degree | Continuity | Derivative range | Convergence | Stencil |
|--------|--------|------------|------------------|-------------|---------|
| `:a0`  | 0      | —          | —                | 1st order   | 2ᴺ      |
| `:a1`  | 1      | C⁰         | 0..0             | 2nd order   | 2ᴺ      |
| `:n3`  | 3      | C¹         | 0..0             | 3rd order   | 4ᴺ      |
| `:n4`  | 3      | C¹         | 0..1             | 4th order   | 6ᴺ      |
| `:n5`  | 5      | C²         | 0..2             | 6th order   | 10ᴺ     |
| `:n7`  | 7      | C³         | 0..3             | 8th order   | 10ᴺ     |
| `:n9`  | 9      | C⁴         | 0..4             | 10th order  | 12ᴺ     |
| `:b11` | 11     | C⁰         | 0..5             | 12th order  | 16ᴺ     |
| `:b13` | 13     | C⁰         | 0..7             | 14th order  | 18ᴺ     |
| `:c7`  | 7      | C⁴         | 0..4             | 8th order   | 10ᴺ     |
| `:c9`  | 9      | C⁵         | 0..5             | 10th order  | 12ᴺ     |
| `:c13` | 13     | C⁸         | 0..8             | 14th order  | 16ᴺ     |

`:n3`, `:n4`, `:n5`, `:n7` and `:n9` are the nonuniform forms of `:a3`, `:a4`, `:b5`, `:b7` and `:b9`. The two names are interchangeable, because the grid decides which form is used. A grid with a nonuniform axis uses these forms on every axis. Their weights are given in closed form by the knots around each point, which makes them fast to construct and keeps the continuity in the table on any grid.

`:c7`, `:c9` and `:c13` also have closed-form weights, and they keep the same order and continuity on uniform and nonuniform grids. `:c7` and `:c9` use the same stencils as `:n7` and `:n9` and have one more continuous derivative. In return, `:n7` and `:n9` usually give more accurate values on fine nonuniform grids.

The weights of `:b11` and `:b13` are instead computed for each interval on its own, so the derivatives of the interpolant jump from one interval to the next. The jumps are about as large as the error of the derivative and shrink with it as the grid is refined.

All these kernels work best when the spacing changes gradually. Where it changes abruptly, noise in the data is amplified, and more so the wider the kernel, so `:a4` or `:b5` is the safer choice there.

Derivative `k` again converges at `k` orders below the convergence order in the table, but the highest derivatives need fine grids to reach that rate. Rounding in the data is amplified by `h^-k` for every kernel and grid, so high orders on fine grids need `BigFloat` data.

The default kernel depends on the grid and the dimension. On uniform grids it is `:b7` in 1D and 2D, `:b5` in 3D, `:a4` in 4D and 5D, and `:a3` above. With a nonuniform axis it is `:b5` up to 3D, `:a4` in 4D and 5D, and `:a3` above, or a wider kernel if the requested derivative needs one. Derivatives work on both kinds of grid and in any dimension, while integrals and lazy mode need a uniform grid.

## Choosing a kernel

- **`:b7` on uniform grids, `:b5` on nonuniform ones**: the defaults in 1D and 2D, high order and high-order derivatives
- **Lazy mode for large grids**: chosen automatically when eager expansion would be costly; saves memory and construction time
- **Use `:a0`, `:a1` or `:a3` in high dimensions**: evaluation time of narrower kernels scales better with dimension
- **Use a `b` or `c` kernel for Hessians and Laplacians**: second derivatives need `:b5` or wider, the `a` kernels stop at the first
- **Try `:c7` on uniform grids in 3D**: evaluates about as fast as `:b5`, with values about as accurate as `:b7`
- **Try `:c9` for smooth data on fine uniform grids**: evaluates about as fast as `:b7` with smaller errors, but amplifies noise more at the boundaries
- **Use `:c13` for very smooth data and high accuracy**: 14th order on every grid, most useful with `BigFloat`; the widest `c` kernel, and the most sensitive to noise
- **Use a `c` kernel for continuous high derivatives on nonuniform grids**: continuous up to the 4th, 5th and 8th derivative with `:c7`, `:c9` and `:c13`
- **Any precision works out of the box**: `Float32` and `BigFloat` interpolants use the exact kernel coefficients rounded to their own precision
- **Orthogonal grids assumption**: the separable kernel design requires mutually orthogonal grid axes
- **Use `fit_scattered` for scattered data**: an exact fit on a grid, ready for `convolution_interpolation`
- **Keep the default kernel in `fit_scattered`**: narrow kernels fit scattered data as well as wide ones, faster and more stably
- **Add `mode = :smooth` for noisy scattered data**: smoothing chosen automatically, with an estimate of the noise level
- **Add `support = :data` when scattered data leave part of their box empty**: fits only near the data, `NaN` elsewhere
- **Use `convolution_smooth` before interpolating noisy gridded data**: separable Gaussian smoothing with B ≈ 0.1 recommended
- **Use `convolution_resample` for grid-to-grid operations**: faster than construct + evaluate, exploits separability

## Citing

If you use this package in your work, please cite it. Every release is archived on Zenodo; the DOI below always refers to the latest version, and the Zenodo record lists the DOIs of the individual versions. `CITATION.cff` in this repository has the details, also under "Cite this repository" on GitHub.

> Bielefeld, N. M. (2026). *ConvolutionInterpolations.jl: high-order convolution interpolation*. Zenodo. <https://doi.org/10.5281/zenodo.23354656>

```bibtex
@software{bielefeld_convolutioninterpolations,
  author    = {Bielefeld, Nikolaj Maack},
  title     = {ConvolutionInterpolations.jl: high-order convolution interpolation},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.23354656},
  url       = {https://convinterp.org}
}
```

## Acknowledgments

ConvolutionInterpolations.jl draws significant inspiration from [Interpolations.jl](https://github.com/JuliaMath/Interpolations.jl) in terms of API design and interface patterns. This package originally started as a PR for Interpolations.jl before evolving into a standalone implementation.

The theoretical foundation builds on:

- R. G. Keys, "Cubic Convolution Interpolation for Digital Image Processing," *IEEE Trans. Acoustics, Speech, and Signal Processing*, vol. 29, no. 6, 1981.
- E. H. W. Meijering, K. J. Zuiderveld, and M. A. Viergever, "Image Reconstruction by Convolution with Symmetrical Piecewise nth-Order Polynomial Kernels," *IEEE Trans. Image Processing*, vol. 8, no. 2, 1999.

## Declaration of AI Assistance

ConvolutionInterpolations.jl was started by the author, who derived its `b` series of kernels and designed the package around them. It has since been developed in collaboration with Claude, Anthropic's AI model. Ideas were proposed and challenged in both directions, and Claude contributed substantially to the code, the tests and the documentation. The closed-form kernels for nonuniform grids, the `c` series and the Lean proofs came out of this collaboration.

The author directed the project, made the final decisions, and reviewed the changes himself. He is responsible for the code, the methods and the scientific content. The package is validated by its test suite, and the main properties of its kernels on uniform grids are proved in Lean, as described in [formal/README.md](formal/README.md).

## License

MIT, see [LICENSE](LICENSE).