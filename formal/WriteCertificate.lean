import ConvolutionKernels.Certificates

/-!
# Writing the certificate file

Writes `certificate.toml` from the certificates, for use outside Lean. Run these two
commands in this folder, the second only if the first succeeds:

    lake build
    lake env lean --run WriteCertificate.lean
-/

open ConvolutionKernels

/-- A list in TOML, from entries that are already written as TOML. -/
def tomlList (entries : List String) : String :=
  "[" ++ ", ".intercalate entries ++ "]"

/-- A list in TOML with one entry per line. -/
def tomlLines (entries : List String) : String :=
  "[\n" ++ String.join (entries.map fun entry => "  " ++ entry ++ ",\n") ++ "]"

/-- An exact rational number as a string in the notation of Julia. TOML has no rationals. -/
def tomlRational (x : Rat) : String :=
  s!"\"{x.num}//{x.den}\""

/-- A polynomial as the list of its coefficients. -/
def tomlPoly (p : Poly) : String :=
  tomlList (p.map tomlRational)

/-- A ghost point matrix, one row per line. -/
def tomlGhosts (G : List (List Int)) : String :=
  if G.isEmpty then
    "[]"
  else
    tomlLines (G.map fun row => tomlList (row.map toString))

/-- The entry of one kernel. -/
def tomlKernel (c : KernelCertificate) : String :=
  "\n".intercalate [
    "[[kernel]]",
    s!"name = \"{c.name}\"",
    s!"continuity = {c.continuity}",
    s!"order = {c.order}",
    s!"max_derivative = {c.maxDerivative}",
    s!"first_nonzero_moment = {c.firstMoment}",
    s!"error_term = {tomlPoly (errorTerm c.pieces c.order)}",
    s!"pieces = {tomlLines (c.pieces.map tomlPoly)}",
    s!"ghosts = {tomlGhosts c.ghosts}" ]

/-- The entry of one ghost point rule. -/
def tomlGhostRule (c : GhostCertificate) : String :=
  "\n".intercalate [
    "[[ghost_rule]]",
    s!"name = \"{c.name}\"",
    s!"exact_degree = {c.exactBelow - 1}",
    s!"ghosts = {tomlGhosts c.ghosts}" ]

/-- The whole file. -/
def certificateFile : String :=
  let header := "\n".intercalate [
    "# The proved properties of the kernels of ConvolutionInterpolations.jl.",
    "# Written by formal/WriteCertificate.lean. Do not edit.",
    s!"lean_version = \"{Lean.versionString}\"" ]
  let entries := kernelCertificates.map tomlKernel ++ ghostCertificates.map tomlGhostRule
  "\n\n".intercalate (header :: entries) ++ "\n"

def main : IO Unit := do
  IO.FS.writeFile "certificate.toml" certificateFile
  IO.println "Wrote certificate.toml"
