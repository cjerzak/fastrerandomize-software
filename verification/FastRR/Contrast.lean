module

public import FastRR.Generated

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {n p : ℕ}

def Binary (w : Fin n → ℝ) : Prop := ∀ i, w i = 0 ∨ w i = 1

/-- A contrast with fixed denominators, including the warning path where
a candidate has a different size from the observed assignment. -/
def contrast (w y : Fin n → ℝ) (n0 n1 : ℝ) : ℝ :=
  ∑ i, (w i / n1 - (1 - w i) / n0) * y i

/-- Conditions for the denominators to be the actual nonempty group sizes. -/
structure Design (w : Fin n → ℝ) (n0 n1 : ℝ) : Prop where
  binary : Binary w
  treated : (∑ i, w i) = n1
  control : (∑ i, (1 - w i)) = n0
  pos₀ : 0 < n0
  pos₁ : 0 < n1

theorem sum_div (f : Fin n → ℝ) (c : ℝ) :
    (∑ i, f i) / c = ∑ i, f i / c := by
  simp only [div_eq_mul_inv, Finset.sum_mul]

variable (w y : Fin n → ℝ) (n0 n1 : ℝ)

theorem difference_eq : Jax.difference y w n0 n1 = contrast w y n0 n1 := by
  unfold Jax.difference contrast
  rw [sum_div, sum_div, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem contrast_dot : contrast w y n0 n1 =
    (∑ i, w i * y i) / n1 - ((∑ i, y i) - ∑ i, w i * y i) / n0 := by
  rw [← difference_eq, Jax.difference]
  simp only [mul_sub, mul_one, Finset.sum_sub_distrib, mul_comm]

theorem contrast_center (c : ℝ) (h : Design w n0 n1) :
    contrast w (fun i => y i - c) n0 n1 = contrast w y n0 n1 := by
  have hsum : (∑ i, (w i / n1 - (1 - w i) / n0)) = 0 := by
    rw [Finset.sum_sub_distrib, ← sum_div, ← sum_div, h.treated, h.control,
        div_self h.pos₁.ne', div_self h.pos₀.ne', sub_self]
  simp only [contrast, mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul, hsum, zero_mul, sub_zero]

theorem contrast_mul (v : ℝ) :
    contrast w (fun i => y i * v) n0 n1 = contrast w y n0 n1 * v := by
  simp only [contrast, Finset.sum_mul, mul_assoc]

theorem contrast_flip :
    contrast (fun i => 1 - w i) y n1 n0 = -contrast w y n0 n1 := by
  unfold contrast
  rw [← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem contrast_self (hw : Binary w) :
    contrast w w n0 n1 = (∑ i, w i) / n1 := by
  rw [contrast, sum_div]
  refine Finset.sum_congr rfl ?_
  intro i _
  rcases hw i with hi | hi <;> simp [hi]

/-- On a design, the two weighted sums are the ordinary group means. -/
theorem group_means (h : Design w n0 n1) :
    contrast w y n0 n1 =
      (∑ i ∈ Finset.univ.filter (fun i => w i = 1), y i) / n1 -
      (∑ i ∈ Finset.univ.filter (fun i => w i = 0), y i) / n0 := by
  rw [← difference_eq, Jax.difference, Finset.sum_filter, Finset.sum_filter]
  congr 2 <;> refine Finset.sum_congr rfl ?_ <;> intro i _ <;>
    rcases h.binary i with hi | hi <;> simp [hi]

end FastRR
