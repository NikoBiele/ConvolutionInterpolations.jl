# Formal proofs

This folder contains [Lean](https://lean-lang.org) proofs about the convolution kernels of ConvolutionInterpolations.jl. The proofs use exact rational arithmetic, on coefficients generated directly from the package source.

## What is proved

For each of the kernels `:a1`, `:a3`, `:a4`, `:a5`, `:a7`, `:b5`, `:b7`, `:b9`, `:b11` and `:b13` on a uniform grid:

- **Cardinality:** the kernel is one at zero and zero at every other integer, so the interpolant passes through the data.
- **Continuity:** the number of continuous derivatives, and that the next derivative is not continuous.
- **Order:** the degree up to which polynomials are reproduced, and that the next degree is not.
- **Moments:** the integral of the kernel is one, and which moment is the first that is not zero.
- **Ghost points:** the polynomial boundary condition is exact for every polynomial the kernel reproduces.

For the linear and quadratic boundary conditions, the highest degree for which they are exact is proved as well.

## The error term

Lean also computes the leading error term of each kernel from the same coefficients. Away from the boundary, the interpolant minus the function is

    E(t) * h^n * f^(n)(x) + terms of higher order in h

where `n` is the order of the kernel, `h` is the grid spacing, `f^(n)` is the derivative of order `n`, and `t` is the position of `x` within its grid cell, from 0 to 1. E is an exact polynomial. For linear interpolation it is the well-known `t * (1 - t) / 2`.

## What is not proved

- The step from these properties to the behaviour of the interpolant, including the Taylor expansion behind the error term. This is standard mathematics, but it is not yet formalized here.
- Floating-point rounding, and the Julia code that evaluates the kernels.
- Nonuniform grids, and the kernel `:a0`.

## Files

- `certificate.toml` lists the results for each kernel, in a form that other programs can read.
- `ConvolutionKernels/Checks.lean` defines the properties. Read this file to see exactly what is claimed.
- `ConvolutionKernels/Certificates.lean` states the values for each kernel, together with their proofs.
- `ConvolutionKernels/Coefficients/` holds the generated coefficients, which are not edited by hand.
- `WriteCertificate.lean` writes `certificate.toml` from the proved certificates.

## Checking the proofs

Install [Lean](https://lean-lang.org/install/), and run this in the `formal` folder:

    lake build

The build fails if any proof fails, is left out, or relies on anything beyond the three standard axioms of Lean.

## After a change to a kernel or a ghost point matrix

Generate the coefficients again, in the root of the repository:

    julia --project=. gen/generate_lean_coefficients.jl

Then check the proofs and write the certificate again, in the `formal` folder:

    lake build
    lake env lean --run WriteCertificate.lean