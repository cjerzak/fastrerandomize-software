module

public import FastRR.Contrast

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {n p k : ℕ}

/-- Linear transformation of a row, with no rank or squareness requirement. -/
def transform (a : Fin p → ℝ) (L : Fin p → Fin k → ℝ) (j : Fin k) : ℝ :=
  ∑ i, a i * L i j

def gram (L : Fin p → Fin k → ℝ) (i j : Fin p) : ℝ := ∑ a, L i a * L j a

def quadratic (d : Fin p → ℝ) (C : Fin p → Fin p → ℝ) : ℝ :=
  ∑ j, (∑ i, d i * C i j) * d j

theorem transform_sq (d : Fin p → ℝ) (L : Fin p → Fin k → ℝ) :
    (∑ a, transform d L a ^ 2) = quadratic d (gram L) := by
  unfold transform quadratic gram
  simp only [pow_two, Finset.mul_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun a _ => by ring

variable (X : Fin n → Fin p → ℝ) (w : Fin n → ℝ) (n0 n1 : ℝ)

def delta (j : Fin p) : ℝ := contrast w (fun i => X i j) n0 n1

def hotelling (C : Fin p → Fin p → ℝ) : ℝ :=
  n0 * n1 / (n0 + n1) * quadratic (delta X w n0 n1) C

theorem balance_eq : Jax.balance X w n0 n1 =
    n0 * n1 / (n0 + n1) * ∑ j, delta X w n0 n1 j ^ 2 := by
  unfold Jax.balance delta
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [contrast_dot]
  ring

theorem balance_nonneg (h₀ : 0 < n0) (h₁ : 0 < n1) : 0 ≤ Jax.balance X w n0 n1 := by
  rw [balance_eq]
  exact mul_nonneg (by positivity) (Finset.sum_nonneg fun _ _ => sq_nonneg _)

theorem balance_flip :
    Jax.balance X (fun i => 1 - w i) n1 n0 = Jax.balance X w n0 n1 := by
  simp only [balance_eq, delta, contrast_flip, neg_sq, mul_comm n1 n0, add_comm n1 n0]

/-- The default path uses population variances. A zero variance has zero weight. -/
theorem balance_diagonal (h : Design w n0 n1) (center variance : Fin p → ℝ)
    (hv : ∀ j, 0 ≤ variance j) :
    Jax.balance (fun i j => (X i j - center j) * Real.sqrt (1 / variance j)) w n0 n1 =
      n0 * n1 / (n0 + n1) * ∑ j, delta X w n0 n1 j ^ 2 / variance j := by
  rw [balance_eq]
  congr 1
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold delta
  rw [contrast_mul, contrast_center _ _ _ _ _ h, mul_pow, Real.sq_sqrt (by
    exact div_nonneg zero_le_one (hv j))]
  ring

theorem delta_transform (h : Design w n0 n1) (center : Fin p → ℝ)
    (L : Fin p → Fin k → ℝ) (j : Fin k) :
    delta (fun i => transform (fun a => X i a - center a) L) w n0 n1 j =
      transform (delta X w n0 n1) L j := by
  unfold delta transform
  simp only [contrast, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  change _ = contrast w (fun i => X i a) n0 n1 * L a j
  rw [← contrast_center w _ _ _ (center a) h, ← contrast_mul]
  rfl

/-- Exact whitening identity, also covering a rectangular factor of a pseudoinverse. -/
theorem balance_full (h : Design w n0 n1) (center : Fin p → ℝ)
    (L : Fin p → Fin k → ℝ) (C : Fin p → Fin p → ℝ) (factor : gram L = C) :
    Jax.balance (fun i => transform (fun a => X i a - center a) L) w n0 n1 =
      hotelling X w n0 n1 C := by
  rw [balance_eq, hotelling, ← factor, ← transform_sq]
  simp only [delta_transform X w n0 n1 h center L]

end FastRR
