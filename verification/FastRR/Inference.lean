module

public import FastRR.Contrast

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {n b : ℕ} (w y obs : Fin n → ℝ) (n0 n1 : ℝ)

/-- Inputs passed to the generated R reconstruction after rescaling the first
moment. In real arithmetic, a nonzero device scaling cancels exactly. -/
def recovered (scale : ℝ) : ℝ × ℝ × ℝ :=
  let g := Jax.moments w (fun i => (y i - average y) / scale) obs
  Jax.components (g.1 * scale, g.2) y obs n0 n1

theorem recovered_eq (scale : ℝ) (hs : scale ≠ 0) :
    recovered w y obs n0 n1 scale =
    (contrast w y n0 n1, (∑ i, w i) / n1 - contrast w obs n0 n1, ∑ i, w i) := by
  have hc : (∑ i, w i * ((y i - average y) / scale)) * scale =
      (∑ i, w i * y i) - (∑ i, w i) * average y := by
    rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib]
    exact Finset.sum_congr rfl fun i _ => by
      rw [mul_assoc, div_mul_cancel₀ _ hs, mul_sub]
  simp only [recovered, Jax.moments, Jax.components, hc, contrast_dot,
    Finset.sum_sub_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  exact Prod.ext (by dsimp; ring) (Prod.ext (by dsimp; ring) rfl)

/-- The real affine statistic whose crossing the R helper computes. -/
def affine (a slope tau : ℝ) : ℝ := a + tau * slope

/-- Evaluate the sharp-null potential outcomes directly. -/
def impute (tau : ℝ) (i : Fin n) : ℝ := y i - obs i * tau + w i * tau

theorem affine_statistic (hw : Binary w) (scale tau : ℝ) (hs : scale ≠ 0) :
    let g := recovered w y obs n0 n1 scale
    affine g.1 g.2.1 tau = contrast w (impute w y obs tau) n0 n1 := by
  rw [recovered_eq w y obs n0 n1 scale hs]
  simp only [affine, ← contrast_self w n0 n1 hw]
  unfold contrast impute
  simp only [Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

theorem slope_nonneg (hw : Binary w) (ho : Binary obs) (h₀ : 0 < n0) (h₁ : 0 < n1)
    (scale : ℝ) (hs : scale ≠ 0) : 0 ≤ (recovered w y obs n0 n1 scale).2.1 := by
  rw [recovered_eq w y obs n0 n1 scale hs]
  simp only [contrast_dot]
  have hle : (∑ i, w i * obs i) ≤ ∑ i, w i := by
    refine Finset.sum_le_sum fun i _ => ?_
    rcases hw i with h | h <;> rcases ho i with g | g <;> simp [h, g]
  have hobs : (∑ i, w i * obs i) ≤ ∑ i, obs i := by
    refine Finset.sum_le_sum fun i _ => ?_
    rcases hw i with h | h <;> rcases ho i with g | g <;> simp [h, g]
  exact sub_nonneg.mpr ((sub_le_self _ (div_nonneg (sub_nonneg.mpr hobs) h₀.le)).trans
    (div_le_div_of_nonneg_right hle h₁.le))

theorem observed_fixed (hw : Binary w) (scale tau : ℝ) (hs : scale ≠ 0) :
    let g := recovered w y w n0 n1 scale
    affine g.1 g.2.1 tau = contrast w y n0 n1 := by
  dsimp only
  rw [affine_statistic w y w n0 n1 hw scale tau hs]
  congr 1
  funext i
  unfold impute
  ring

/-- Every effect passes both inclusive tail tests if the fixed ties alone
already exceed the tail threshold. -/
theorem unbounded (a slope : Fin b → ℝ) (theta cutoff : ℝ)
    (h : cutoff < ((Finset.univ.filter fun i => slope i = 0 ∧ a i = theta).card : ℝ))
    (tau : ℝ) :
    cutoff < ((Finset.univ.filter fun i => affine (a i) (slope i) tau ≤ theta).card : ℝ) ∧
    cutoff < ((Finset.univ.filter fun i => theta ≤ affine (a i) (slope i) tau).card : ℝ) := by
  constructor <;> apply lt_of_lt_of_le h <;> apply Nat.cast_le.mpr <;>
    apply Finset.card_le_card <;> intro i hi <;>
    obtain ⟨hi, hs, ha⟩ := Finset.mem_filter.mp hi <;>
    exact Finset.mem_filter.mpr ⟨hi, by simp [affine, hs, ha]⟩

variable (a : Fin b → ℝ) (theta : ℝ)

def tail (a : Fin b → ℝ) (theta : ℝ) : Finset (Fin b) :=
  Finset.univ.filter fun i => |theta| ≤ |a i|

theorem pValue_eq :
    Jax.pValue a theta = ((tail a theta).card : ℝ) / b := by
  simp [Jax.pValue, tail]

theorem pValue_bounds (hb : 0 < b) : 0 ≤ Jax.pValue a theta ∧ Jax.pValue a theta ≤ 1 := by
  rw [pValue_eq]
  have hb' : (0 : ℝ) < b := by exact_mod_cast hb
  refine ⟨by positivity, (div_le_one hb').mpr (Nat.cast_le.mpr ?_)⟩
  simpa using Finset.card_le_univ (tail a theta)

theorem pValue_recovered (W : Fin b → Fin n → ℝ) (scale : ℝ) (hs : scale ≠ 0) :
    Jax.pValue (fun i => (recovered (W i) y obs n0 n1 scale).1) (contrast obs y n0 n1) =
    ((tail (fun i => contrast (W i) y n0 n1) (contrast obs y n0 n1)).card : ℝ) / b := by
  simp only [recovered_eq _ _ _ _ _ scale hs, pValue_eq]

/-- Finite-sample calibration for a uniform observed *index* in this very pool.
Repeated assignments and ties are allowed. No assumption about MC sampling. -/
theorem calibration (alpha : ℝ) (hα : 0 ≤ alpha) :
    ((Finset.univ.filter fun i => Jax.pValue a (a i) ≤ alpha).card : ℝ) / b ≤ alpha := by
  let rejected := Finset.univ.filter fun i => Jax.pValue a (a i) ≤ alpha
  by_cases h : rejected.Nonempty
  · obtain ⟨j, hj, hmin⟩ := Finset.exists_min_image rejected (fun i => |a i|) h
    have hsub : rejected ⊆ tail a (a j) :=
      fun i hi => Finset.mem_filter.mpr ⟨Finset.mem_univ i, hmin i hi⟩
    have htail := (Finset.mem_filter.mp hj).2
    rw [pValue_eq] at htail
    exact le_trans (div_le_div_of_nonneg_right
      (Nat.cast_le.mpr (Finset.card_le_card hsub)) (Nat.cast_nonneg _)) htail
  · change (rejected.card : ℝ) / b ≤ alpha
    simpa [Finset.not_nonempty_iff_eq_empty.mp h] using hα

end FastRR
