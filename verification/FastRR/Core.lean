module

public import Mathlib.Analysis.SpecialFunctions.Pow.Real
public import Mathlib.Data.Fintype.Sort
public import Mathlib.Data.Finset.Powerset
public import Mathlib.Order.Prod.Lex.Basic
public import Mathlib.Tactic.FieldSimp
public import Mathlib.Tactic.Linarith
public import Mathlib.Tactic.Ring
public import Mathlib.Tactic.Positivity

@[expose] public section
noncomputable section
namespace FastRR

def average {n : ℕ} (y : Fin n → ℝ) : ℝ := (∑ i, y i) / (n : ℝ)

/-- Model stable sorting by ordering pairs of score and original position. -/
@[instance_reducible] def scoreOrder {d : ℕ} (s : Fin d → WithTop ℝ) : LinearOrder (Fin d) :=
  LinearOrder.lift' (fun i => toLex (s i, i)) (by
    intro a b h
    exact congrArg (fun p => (ofLex p).2) h)

def stableOrder {d : ℕ} (s : Fin d → WithTop ℝ) : Fin d ≃ Fin d :=
  letI := scoreOrder s
  (monoEquivOfFin (Fin d) (Fintype.card_fin d)).toEquiv

end FastRR
