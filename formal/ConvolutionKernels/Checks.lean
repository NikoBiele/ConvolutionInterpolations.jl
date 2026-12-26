/-!
# What is checked

The properties that the certificate states about a kernel K and a ghost point matrix. Each
one is a finite computation with exact rational numbers.

A kernel is even, K(-s) = K(s), and zero outside its support. It is given by its pieces for
s >= 0: piece `i`, counted from zero, is a polynomial in s on `i <= s <= i + 1`.
-/

namespace ConvolutionKernels

/-! ## Polynomials -/

/-- A polynomial, given by its coefficients: entry `k` multiplies `x^k`. -/
abbrev Poly := List Rat

/-- The value of `p` at `x`, by Horner's scheme. -/
def evalPoly (p : Poly) (x : Rat) : Rat :=
  p.foldr (fun coef rest => coef + x * rest) 0

/-- The derivative of `p`: `coef * x^k` becomes `k * coef * x^(k - 1)`. -/
def derivPoly (p : Poly) : Poly :=
  (p.zipIdx.map fun (coef, k) => (k : Rat) * coef).tail

/-- The sum of two polynomials. -/
def addPoly : Poly -> Poly -> Poly
  | [], q => q
  | p, [] => p
  | a :: p, b :: q => (a + b) :: addPoly p q

/-- The product `(a + b * t) * p(t)`. -/
def mulLinear (a b : Rat) (p : Poly) : Poly :=
  addPoly (p.map fun coef => a * coef) (0 :: p.map fun coef => b * coef)

/-- The polynomial `p(a + b * t)` in `t`. -/
def substLinear (a b : Rat) (p : Poly) : Poly :=
  p.foldr (fun coef rest => addPoly [coef] (mulLinear a b rest)) []

/-- Whether every coefficient of `p` is zero. -/
def isZeroPoly (p : Poly) : Bool :=
  p.all fun coef => coef == 0

/-! ## Cardinality -/

/-- K(0) = 1, and K is zero at every other integer, from both sides. -/
def isCardinal (K : List Poly) : Bool :=
  K.zipIdx.all fun (p, i) =>
    evalPoly p i == (if i = 0 then 1 else 0) && evalPoly p (i + 1) == 0

/-! ## Continuity -/

/-- Neighbouring pieces have the same value where they meet, and the last piece is zero at
the end of the support. -/
def piecesMeet (K : List Poly) : Bool :=
  K.zipIdx.all fun (p, i) =>
    evalPoly p (i + 1) == evalPoly (K.getD (i + 1) []) (i + 1)

/-- Derivative `d` of K is continuous: its pieces meet, and at s = 0 it agrees with its
mirror image. The mirror image of an odd derivative has the opposite sign, so an odd
derivative must be zero there. -/
def isDerivContinuous (K : List Poly) (d : Nat) : Bool :=
  let pieces := K.map (Nat.repeat derivPoly d)
  piecesMeet pieces && (d % 2 == 0 || evalPoly (pieces.getD 0 []) 0 == 0)

/-- K and its derivatives up to order `c` are continuous. -/
def isSmooth (K : List Poly) (c : Nat) : Bool :=
  (List.range (c + 1)).all fun d => isDerivContinuous K d

/-! ## Order of accuracy -/

/-- The sum of `(x - j)^m * K(x - j)` over all integers `j`, as a polynomial in the position
`t` of `x` within its grid cell, `0 <= t <= 1`. For every piece `i` there are two integers
`j`: one at the distance `i + t` to the left of `x`, and one at the distance `i + 1 - t` to
the right. -/
def discreteMoment (K : List Poly) (m : Nat) : Poly :=
  let terms := K.zipIdx.map fun (p, i) =>
    let left := Nat.repeat (mulLinear i 1) m (substLinear i 1 p)
    let right := Nat.repeat (mulLinear (-(i + 1)) 1) m (substLinear (i + 1) (-1) p)
    addPoly left right
  terms.foldl addPoly []

/-- The discrete moment `m` has the value it needs everywhere in the cell: one for `m = 0`,
and zero otherwise. -/
def isDiscreteMomentExact (K : List Poly) (m : Nat) : Bool :=
  isZeroPoly (addPoly (discreteMoment K m) [if m = 0 then -1 else 0])

/-- The discrete moments below `n` are exact. This is the same as reproducing every
polynomial of degree below `n`, which makes the interpolation accurate to order `n`. -/
def hasOrder (K : List Poly) (n : Nat) : Bool :=
  (List.range n).all fun m => isDiscreteMomentExact K m

/-- The leading error term of a kernel of order `n`, as a polynomial E in the position `t`
of `x` within its grid cell. With the grid spacing `h`, the interpolant minus `f` at `x` is
`E(t) * h^n * f^(n)(x)`, where `f^(n)` is the derivative of order `n`, plus terms of higher
order in `h`. When `f` is a polynomial of degree `n` those terms vanish, and E gives the
whole error. It comes from the Taylor series of `f` around `x`: the terms below `n` cancel,
and E is the discrete moment `n` times `(-1)^n / n!`. -/
def errorTerm (K : List Poly) (n : Nat) : Poly :=
  let factorial : Rat := (List.range n).foldl (fun product k => product * (k + 1 : Nat)) 1
  let scaled := (discreteMoment K n).map fun coef => (-1)^n * coef / factorial
  -- leave out the zeros at the end
  (scaled.reverse.dropWhile fun coef => coef == 0).reverse

/-- Linear interpolation has the error term known from textbooks, `t * (1 - t) / 2`. -/
example : errorTerm [[1, -1]] 2 = [0, 1 / 2, -1 / 2] := by decide +kernel

/-! ## Moments -/

/-- The integral of `s^m * K(s)` over the whole line. The two halves cancel for odd `m` and
are equal for even `m`. -/
def moment (K : List Poly) (m : Nat) : Rat :=
  if m % 2 = 1 then
    0
  else
    2 * (K.zipIdx.map fun (p, i) =>
      (p.zipIdx.map fun (coef, k) =>
        coef * ((i + 1 : Rat)^(k + m + 1) - (i : Rat)^(k + m + 1)) / (k + m + 1)).sum).sum

/-- The integral of K is one, and its moments 1 to `m - 1` are zero. -/
def hasMoments (K : List Poly) (m : Nat) : Bool :=
  (List.range m).all fun j => moment K j == (if j = 0 then 1 else 0)

/-! ## Ghost points -/

/-- The ghost values are exact when the data are a polynomial of degree below `n`. Row `j`
gives the value `j + 1` steps outside the boundary from the data `0, 1, 2, ...` steps
inside it, so for the data `x^k` it must give `(-(j + 1))^k`. -/
def areGhostsExact (G : List (List Int)) (n : Nat) : Bool :=
  G.zipIdx.all fun (row, j) => (List.range n).all fun k =>
    (row.zipIdx.map fun (weight, i) => weight * (i : Int)^k).sum == (-(j + 1 : Int))^k

/-! ## Limits of the package -/

/-- The highest derivative the package allows on a uniform grid for a kernel with `c`
continuous derivatives and order `n`: the derivative must be continuous, and converge at
least at second order. -/
def maxDerivative (c n : Nat) : Nat := min c (n - 2)

/-! ## Examples

The hat function `1 - s` of linear interpolation, where everything can be checked by hand:
it is cardinal and continuous, but its derivative jumps. It has order 2, and its first
nonzero moment is the second, 1/6. -/

example : isCardinal [[1, -1]] = true := by decide +kernel
example : isSmooth [[1, -1]] 0 = true := by decide +kernel
example : isSmooth [[1, -1]] 1 = false := by decide +kernel
example : hasOrder [[1, -1]] 2 = true := by decide +kernel
example : hasOrder [[1, -1]] 3 = false := by decide +kernel
example : hasMoments [[1, -1]] 2 = true := by decide +kernel
example : moment [[1, -1]] 2 = 1 / 6 := by decide +kernel

/-! With a wrong slope, `1 - 2 * s`, every property fails. -/

example : isCardinal [[1, -2]] = false := by decide +kernel
example : isSmooth [[1, -2]] 0 = false := by decide +kernel
example : hasOrder [[1, -2]] 1 = false := by decide +kernel
example : hasMoments [[1, -2]] 1 = false := by decide +kernel

/-! Linear extrapolation, `2 * f0 - f1`, is exact for straight lines, not for parabolas. -/

example : areGhostsExact [[2, -1]] 2 = true := by decide +kernel
example : areGhostsExact [[2, -1]] 3 = false := by decide +kernel

end ConvolutionKernels
