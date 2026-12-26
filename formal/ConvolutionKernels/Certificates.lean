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
  /-- The generated matrix of the polynomial ghost point rule, empty if none is needed. -/
  ghosts : List (List Int)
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
  /-- There is a row for every ghost point the kernel reaches. -/
  hasEnoughGhosts : pieces.length <= ghosts.length + 1 := by decide +kernel
  /-- The ghost values are exact for every polynomial the kernel reproduces. -/
  ghostsKeepOrder : areGhostsExact ghosts order = true := by decide +kernel

/-- The highest derivative the package allows for the kernel. -/
def KernelCertificate.maxDerivative (c : KernelCertificate) : Nat :=
  ConvolutionKernels.maxDerivative c.continuity c.order

/-- The proved properties of a ghost point rule that is the same for all kernels. -/
structure GhostCertificate where
  /-- The name of the boundary condition in the package. -/
  name : String
  /-- The generated matrix of the rule. -/
  ghosts : List (List Int)
  /-- The ghost values are exact for polynomials of degree below this number. -/
  exactBelow : Nat
  /-- The ghost values are exact for these polynomials. -/
  isExact : areGhostsExact ghosts exactBelow = true := by decide +kernel
  /-- The ghost values are not exact for one degree more. -/
  isNotExactBeyond : areGhostsExact ghosts (exactBelow + 1) = false := by decide +kernel

/-! ## The kernels -/

def a1Certificate : KernelCertificate where
  name := "a1"
  pieces := a1
  ghosts := []
  continuity := 0
  order := 2
  firstMoment := 2

def a3Certificate : KernelCertificate where
  name := "a3"
  pieces := a3
  ghosts := a3Ghosts
  continuity := 1
  order := 3
  firstMoment := 4

def a4Certificate : KernelCertificate where
  name := "a4"
  pieces := a4
  ghosts := a4Ghosts
  continuity := 1
  order := 4
  firstMoment := 4

def a5Certificate : KernelCertificate where
  name := "a5"
  pieces := a5
  ghosts := a5Ghosts
  continuity := 3
  order := 3
  firstMoment := 4

def a7Certificate : KernelCertificate where
  name := "a7"
  pieces := a7
  ghosts := a7Ghosts
  continuity := 5
  order := 3
  firstMoment := 4

def b5Certificate : KernelCertificate where
  name := "b5"
  pieces := b5
  ghosts := b5Ghosts
  continuity := 3
  order := 6
  firstMoment := 6

def b7Certificate : KernelCertificate where
  name := "b7"
  pieces := b7
  ghosts := b7Ghosts
  continuity := 5
  order := 7
  firstMoment := 8

def b9Certificate : KernelCertificate where
  name := "b9"
  pieces := b9
  ghosts := b9Ghosts
  continuity := 7
  order := 7
  firstMoment := 8

def b11Certificate : KernelCertificate where
  name := "b11"
  pieces := b11
  ghosts := b11Ghosts
  continuity := 9
  order := 7
  firstMoment := 8

def b13Certificate : KernelCertificate where
  name := "b13"
  pieces := b13
  ghosts := b13Ghosts
  continuity := 11
  order := 7
  firstMoment := 8

/-- The certificates of all kernels. -/
def kernelCertificates : List KernelCertificate := [
  a1Certificate, a3Certificate, a4Certificate, a5Certificate, a7Certificate,
  b5Certificate, b7Certificate, b9Certificate, b11Certificate, b13Certificate ]

/-! ## The ghost point rules -/

def linearCertificate : GhostCertificate where
  name := "linear"
  ghosts := linearGhosts
  exactBelow := 2

def quadraticCertificate : GhostCertificate where
  name := "quadratic"
  ghosts := quadraticGhosts
  exactBelow := 3

/-- The certificates of the rules that are the same for all kernels. -/
def ghostCertificates : List GhostCertificate := [linearCertificate, quadraticCertificate]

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
