module

public import FastRR.Assignments
public import FastRR.Bounds
public import FastRR.Selection

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {n p k d : ℕ}

/-- The selected score of a checked Monte Carlo row is that row's
Hotelling statistic on the original covariates. The selection and score
identity are simultaneous, even with padding, equal scores and repeats. -/
theorem selected_hotelling (X : Fin n → Fin p → ℝ) (center : Fin p → ℝ)
    (L : Fin p → Fin k → ℝ) (C : Fin p → Fin p → ℝ) (factor : gram L = C)
    (W : Fin d → Fin n → ℝ) (n1 : ℝ) (h₁ : 0 < n1) (h₀ : n1 < n)
    (limit keep : ℕ) (h : limit ≤ d) (hk : keep ≤ limit)
    (valid : ∀ j : Fin d, j.val < limit → ¬ Jax.invalid (W j) n1)
    (i : Fin d) (hi : i.val < keep) :
    let Xw := fun r => transform (fun a => X r a - center a) L
    let f := fun j => Jax.balance Xw (W j) (n - n1) n1
    let row := Jax.sortBalance (scores limit f) i
    row.1.val < limit ∧ Design (W row.1) (n - n1) n1 ∧
      row.2 = (hotelling X (W row.1) (n - n1) n1 C : WithTop ℝ) := by
  intro Xw f row
  obtain ⟨ha, hs⟩ := selected_score limit keep f h hk i hi
  have hw := checked_design _ n1 (valid row.1 ha) h₁ h₀
  refine ⟨ha, hw, hs.trans ?_⟩
  exact congrArg (fun z : ℝ => (z : WithTop ℝ)) (balance_full X _ _ _ hw center L C factor)

/-- The default diagonal preparation, including zero-variance columns.
The real model uses 0⁻¹ = 0, as in the host's explicit variance guard. -/
theorem selected_diagonal (X : Fin n → Fin p → ℝ) (center variance : Fin p → ℝ)
    (hv : ∀ a, 0 ≤ variance a) (W : Fin d → Fin n → ℝ)
    (n1 : ℝ) (h₁ : 0 < n1) (h₀ : n1 < n)
    (limit keep : ℕ) (h : limit ≤ d) (hk : keep ≤ limit)
    (valid : ∀ j : Fin d, j.val < limit → ¬ Jax.invalid (W j) n1)
    (i : Fin d) (hi : i.val < keep) :
    let n0 := (n : ℝ) - n1
    let Xw := fun r a => (X r a - center a) * Real.sqrt (1 / variance a)
    let f := fun j => Jax.balance Xw (W j) n0 n1
    let row := Jax.sortBalance (scores limit f) i
    row.1.val < limit ∧ Design (W row.1) n0 n1 ∧
      row.2 = ((n0 * n1 / (n0 + n1) *
        ∑ a, delta X (W row.1) n0 n1 a ^ 2 / variance a : ℝ) : WithTop ℝ) := by
  intro n0 Xw f row
  obtain ⟨ha, hs⟩ := selected_score limit keep f h hk i hi
  have hw := checked_design _ n1 (valid row.1 ha) h₁ h₀
  refine ⟨ha, hw, hs.trans ?_⟩
  exact congrArg (fun z : ℝ => (z : WithTop ℝ)) (balance_diagonal X _ _ _ hw center variance hv)

/-- Compose real reconstruction, the conditional near-tie repair and the
uniform-index calibration theorem. Approximate statistics may depend on
which row was observed. -/
theorem calibrated_repair (W : Fin d → Fin n → ℝ) (y : Fin n → ℝ)
    (n0 n1 scale alpha tol : ℝ) (hs : scale ≠ 0) (hα : 0 ≤ alpha)
    (fast : Fin d → Fin d → ℝ)
    (bound : ∀ i j, tol < abs (|fast i j| - |contrast (W i) y n0 n1|) →
      |fast i j - contrast (W j) y n0 n1| ≤ tol) :
    let theta := fun i => contrast (W i) y n0 n1
    let a := fun i j => (recovered (W j) y (W i) n0 n1 scale).1
    let p := fun i => Jax.pValue (fun j => repair (fast i j) (a i j) (theta i) tol) (theta i)
    ((Finset.univ.filter fun i => p i ≤ alpha).card : ℝ) / d ≤ alpha := by
  dsimp only
  simp only [recovered_eq _ _ _ _ _ _ hs]
  have he (i : Fin d) := repaired_pValue (fast i) (fun j => contrast (W j) y n0 n1)
    (contrast (W i) y n0 n1) tol (bound i)
  simp only [he]
  exact calibration _ _ hα

end FastRR
