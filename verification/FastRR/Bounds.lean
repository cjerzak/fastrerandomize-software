module

public import FastRR.Balance
public import FastRR.Inference

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {b n p : ℕ}

/-- A row error budget propagates through the squared Euclidean norm. -/
theorem square_error (z x e : ℝ) (h : |z - x| ≤ e) :
    |z ^ 2 - x ^ 2| ≤ e * (2 * |x| + e) := by
  have hz : |z| ≤ |x| + e := by
    linarith [abs_sub_abs_le_abs_sub z x]
  rw [sq_sub_sq, abs_mul, mul_comm |z + x|]
  exact mul_le_mul h (by linarith [abs_add_le z x]) (abs_nonneg _)
    ((abs_nonneg _).trans h)

/-- The error in the approximate contrasts and the residual of the final
scaled reduction are hypotheses about a particular finite execution. -/
theorem balance_error (X : Fin n → Fin p → ℝ) (w : Fin n → ℝ) (n0 n1 : ℝ)
    (z e : Fin p → ℝ) (observed eta : ℝ) (h₀ : 0 < n0) (h₁ : 0 < n1)
    (hz : ∀ i, |z i - delta X w n0 n1 i| ≤ e i)
    (hout : |observed - n0 * n1 / (n0 + n1) * ∑ i, z i ^ 2| ≤ eta) :
    |observed - Jax.balance X w n0 n1| ≤ eta +
      n0 * n1 / (n0 + n1) * ∑ i, e i * (2 * |delta X w n0 n1 i| + e i) := by
  rw [balance_eq]
  refine le_trans (abs_sub_le _ _ _) (add_le_add hout ?_)
  rw [← mul_sub, abs_mul, abs_of_pos (by positivity : 0 < n0 * n1 / (n0 + n1)),
      ← Finset.sum_sub_distrib]
  apply mul_le_mul_of_nonneg_left _ (by positivity)
  exact (Finset.abs_sum_le_sum_abs _ _).trans
    (Finset.sum_le_sum fun i _ => square_error _ _ _ (hz i))

theorem rank_preserved (a b x y ea eb : ℝ) (ha : |x - a| ≤ ea) (hb : |y - b| ≤ eb)
    (gap : ea + eb < b - a) : x < y := by
  linarith [(abs_sub_le_iff.mp ha).1, (abs_sub_le_iff.mp hb).2]

theorem centered_sum_error (s t n0 n1 total offset e : ℝ) (h : |s - t| ≤ e) :
    |(s / n1 - (total - s) / n0 + offset) -
     (t / n1 - (total - t) / n0 + offset)| ≤ e * |1 / n1 + 1 / n0| := by
  rw [show s / n1 - (total - s) / n0 + offset - (t / n1 - (total - t) / n0 + offset) =
    (s - t) * (1 / n1 + 1 / n0) by ring, abs_mul]
  exact mul_le_mul_of_nonneg_right h (abs_nonneg _)

/-- The recheck can use any reference (e.g. the R double-precision result).
Only rows outside the recheck band need a proved absolute error bound. -/
def repair (fast ref theta tol : ℝ) : ℝ :=
  if abs (|fast| - |theta|) ≤ tol then ref else fast

theorem repair_tail (fast ref theta tol : ℝ)
    (bound : tol < abs (|fast| - |theta|) → |fast - ref| ≤ tol) :
    (|theta| ≤ |repair fast ref theta tol|) ↔ |theta| ≤ |ref| := by
  unfold repair
  split
  · rfl
  · next h =>
    have hb := bound (lt_of_not_ge h)
    have h₁ := abs_sub_abs_le_abs_sub fast ref
    have h₂ := abs_sub_abs_le_abs_sub ref fast
    rw [abs_sub_comm ref fast] at h₂
    rcases lt_abs.mp (lt_of_not_ge h) with hp | hm
    · exact iff_of_true (by linarith [abs_nonneg (fast - ref)]) (by linarith)
    · exact iff_of_false (by linarith [abs_nonneg (fast - ref)]) (by linarith)

theorem repaired_pValue (fast ref : Fin b → ℝ) (theta tol : ℝ)
    (bound : ∀ i, tol < abs (|fast i| - |theta|) → |fast i - ref i| ≤ tol) :
    Jax.pValue (fun i => repair (fast i) (ref i) theta tol) theta = Jax.pValue ref theta := by
  unfold Jax.pValue
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  simp only [ge_iff_le, repair_tail _ _ _ _ (bound i)]

end FastRR
