import Lean
import ConvolutionKernels.Checks
import ConvolutionKernels.Coefficients.Ghosts
import ConvolutionKernels.Coefficients.Kernels

/-!
# The certificates

A certificate holds the properties of a kernel or a ghost point rule together with their
proofs. Lean accepts it only if every proof succeeds, so a wrong number below is an error
when the project is built.
-/

namespace ConvolutionKernels

/-- The proved properties of a kernel on a uniform grid. The proofs are filled in by exact
computation. -/
structure KernelCertificate where
  /-- The name of the kernel in the package. -/
  name : String
  /-- The generated pieces of the kernel. -/
  pieces : List Poly
  /-- The generated ghost point matrix of `bc = :poly`, empty if none is needed. -/
  narrowGhosts : List (List Int)
  /-- The generated ghost point matrix of `bc = :detect`, empty if none is needed. -/
  wideGhosts : List (List Int)
  /-- The number of continuous derivatives. -/
  continuity : Nat
  /-- The order of accuracy. -/
  order : Nat
  /-- The first moment after the integral that is not zero, which is also the highest
  number of repeated integrals the package allows. -/
  firstMoment : Nat
  /-- The kernel is one at zero, and zero at every other integer. -/
  isCardinal : isCardinal pieces = true := by decide +kernel
  /-- The kernel has this many continuous derivatives. -/
  isSmooth : isSmooth pieces continuity = true := by decide +kernel
  /-- The next derivative is not continuous. -/
  isNotSmoother : isDerivContinuous pieces (continuity + 1) = false := by decide +kernel
  /-- The kernel has this order. -/
  hasOrder : hasOrder pieces order = true := by decide +kernel
  /-- The kernel does not have a higher order. -/
  hasNoHigherOrder : isDiscreteMomentExact pieces order = false := by decide +kernel
  /-- The integral is one, and the moments before `firstMoment` are zero. -/
  hasMoments : hasMoments pieces firstMoment = true := by decide +kernel
  /-- The moment `firstMoment` is not zero. -/
  hasNoMoreMoments : (moment pieces firstMoment == 0) = false := by decide +kernel
  /-- Both matrices have a row for every ghost point the kernel reaches. -/
  hasEnoughNarrowGhosts : pieces.length <= narrowGhosts.length + 1 := by decide +kernel
  hasEnoughWideGhosts : pieces.length <= wideGhosts.length + 1 := by decide +kernel
  /-- The narrow ghost values are exact for every polynomial the kernel reproduces, which
  keeps the order of the kernel up to the boundary. -/
  narrowKeepsOrder : areGhostsExact narrowGhosts order = true := by decide +kernel
  /-- The wide ghost values are exact for one degree more, which also keeps the leading
  error term of the kernel up to the boundary. -/
  wideKeepsErrorTerm : areGhostsExact wideGhosts (order + 1) = true := by decide +kernel

/-- The highest derivative the package allows for the kernel. -/
def KernelCertificate.maxDerivative (c : KernelCertificate) : Nat :=
  ConvolutionKernels.maxDerivative c.continuity c.order

/-- The proved properties of a ghost point matrix. The one that reads two data values is the
rule of `bc = :linear`, and the one that reads three is the rule of `bc = :quadratic`. -/
structure GhostCertificate where
  /-- The number of data values the matrix reads. -/
  width : Nat
  /-- The generated matrix. -/
  ghosts : List (List Int)
  /-- Every row has one weight per data value. -/
  hasWidth : (ghosts.all fun row => row.length == width) = true := by decide +kernel
  /-- The ghost values are exact for polynomials of degree below the width. -/
  isExact : areGhostsExact ghosts width = true := by decide +kernel
  /-- The ghost values are not exact for one degree more. -/
  isNotExactBeyond : areGhostsExact ghosts (width + 1) = false := by decide +kernel

/-! ## The kernels -/

def a1Certificate : KernelCertificate where
  name := "a1"
  pieces := a1
  narrowGhosts := []
  wideGhosts := []
  continuity := 0
  order := 2
  firstMoment := 2

def a3Certificate : KernelCertificate where
  name := "a3"
  pieces := a3
  narrowGhosts := a3NarrowGhosts
  wideGhosts := a3WideGhosts
  continuity := 1
  order := 3
  firstMoment := 4

def a4Certificate : KernelCertificate where
  name := "a4"
  pieces := a4
  narrowGhosts := a4NarrowGhosts
  wideGhosts := a4WideGhosts
  continuity := 1
  order := 4
  firstMoment := 4

def a5Certificate : KernelCertificate where
  name := "a5"
  pieces := a5
  narrowGhosts := a5NarrowGhosts
  wideGhosts := a5WideGhosts
  continuity := 3
  order := 3
  firstMoment := 4

def a7Certificate : KernelCertificate where
  name := "a7"
  pieces := a7
  narrowGhosts := a7NarrowGhosts
  wideGhosts := a7WideGhosts
  continuity := 5
  order := 3
  firstMoment := 4

def b5Certificate : KernelCertificate where
  name := "b5"
  pieces := b5
  narrowGhosts := b5NarrowGhosts
  wideGhosts := b5WideGhosts
  continuity := 3
  order := 6
  firstMoment := 6

def b7Certificate : KernelCertificate where
  name := "b7"
  pieces := b7
  narrowGhosts := b7NarrowGhosts
  wideGhosts := b7WideGhosts
  continuity := 5
  order := 7
  firstMoment := 8

def b9Certificate : KernelCertificate where
  name := "b9"
  pieces := b9
  narrowGhosts := b9NarrowGhosts
  wideGhosts := b9WideGhosts
  continuity := 7
  order := 7
  firstMoment := 8

def b11Certificate : KernelCertificate where
  name := "b11"
  pieces := b11
  narrowGhosts := b11NarrowGhosts
  wideGhosts := b11WideGhosts
  continuity := 9
  order := 7
  firstMoment := 8

def b13Certificate : KernelCertificate where
  name := "b13"
  pieces := b13
  narrowGhosts := b13NarrowGhosts
  wideGhosts := b13WideGhosts
  continuity := 11
  order := 7
  firstMoment := 8

def c7Certificate : KernelCertificate where
  name := "c7"
  pieces := c7
  narrowGhosts := c7NarrowGhosts
  wideGhosts := c7WideGhosts
  continuity := 4
  order := 8
  firstMoment := 8

def c9Certificate : KernelCertificate where
  name := "c9"
  pieces := c9
  narrowGhosts := c9NarrowGhosts
  wideGhosts := c9WideGhosts
  continuity := 5
  order := 10
  firstMoment := 10

def c13Certificate : KernelCertificate where
  name := "c13"
  pieces := c13
  narrowGhosts := c13NarrowGhosts
  wideGhosts := c13WideGhosts
  continuity := 8
  order := 14
  firstMoment := 14

/-- The certificates of all kernels. -/
def kernelCertificates : List KernelCertificate := [
  a1Certificate, a3Certificate, a4Certificate, a5Certificate, a7Certificate,
  b5Certificate, b7Certificate, b9Certificate, b11Certificate, b13Certificate,
  c7Certificate, c9Certificate, c13Certificate ]

/-! ## The ghost point matrices -/

/-- The certificates of all ghost point matrices. -/
def ghostCertificates : List GhostCertificate := [
  { width := 2, ghosts := ghosts2 },
  { width := 3, ghosts := ghosts3 },
  { width := 4, ghosts := ghosts4 },
  { width := 6, ghosts := ghosts6 },
  { width := 8, ghosts := ghosts8 },
  { width := 9, ghosts := ghosts9 },
  { width := 10, ghosts := ghosts10 },
  { width := 11, ghosts := ghosts11 },
  { width := 14, ghosts := ghosts14 },
  { width := 15, ghosts := ghosts15 } ]

/-! ## What the proofs rest on

Only the three standard axioms of Lean. The build fails if a proof is left out or rests on
anything else. -/

open Lean Elab Command in
run_cmd
  for certificates in [``kernelCertificates, ``ghostCertificates] do
    for ax in (<- collectAxioms certificates) do
      unless [``propext, ``Classical.choice, ``Quot.sound].contains ax do
        throwError "{certificates} rests on the axiom {ax}"

end ConvolutionKernels
