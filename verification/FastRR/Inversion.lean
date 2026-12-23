module

public import FastRR.Ranks
public import FastRR.Balance

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {n b : ℕ}

/-- The exact numerator is valid even when a binary row does not have the
observed number treated. The fast test uses fixed denominators in this case. -/
theorem contrast_rational (w y : Fin n → ℝ) (n0 n1 : ℝ)
    (h₀ : 0 < n0) (h₁ : 0 < n1) :
    Jax.contrastQ (∑ i, w i * y i) (∑ i, y i) (n0 + n1) n1 = contrast w y n0 n1 := by
  rw [Jax.contrastQ, contrast_dot, add_sub_cancel_right]
  field_simp
  ring

theorem numerator_tail (w obs y : Fin n → ℝ) (n0 n1 : ℝ)
    (h₀ : 0 < n0) (h₁ : 0 < n1) :
    |contrast obs y n0 n1| ≤ |contrast w y n0 n1| ↔
    |(n0 + n1) * (∑ i, obs i * y i) - n1 * ∑ i, y i| ≤
    |(n0 + n1) * (∑ i, w i * y i) - n1 * ∑ i, y i| := by
  rw [← contrast_rational obs y n0 n1 h₀ h₁, ← contrast_rational w y n0 n1 h₀ h₁,
    Jax.contrastQ, Jax.contrastQ, add_sub_cancel_right, abs_div, abs_div,
    div_le_div_iff_of_pos_right (abs_pos.mpr (mul_pos h₁ h₀).ne')]

/-- The production shortcut counts every zero-slope row as a copy of
the observed assignment. This also covers unequal candidate counts. -/
theorem zero_slope_iff (w obs y : Fin n → ℝ) (n0 n1 scale : ℝ)
    (hw : Binary w) (ho : Binary obs) (h₀ : 0 < n0) (h₁ : 0 < n1) (hs : scale ≠ 0) :
    (recovered w y obs n0 n1 scale).2.1 = 0 ↔ w = obs := by
  rw [recovered_eq w y obs n0 n1 scale hs]
  let d := fun i => (w i - w i * obs i) / n1 + (obs i - w i * obs i) / n0
  have hd : ∀ i, 0 ≤ d i := by
    intro i
    rcases hw i with h | h <;> rcases ho i with g | g <;>
      simp [d, h, g, h₀.le, h₁.le]
  have he : (∑ i, w i) / n1 - contrast w obs n0 n1 = ∑ i, d i := by
    simp only [contrast_dot, d, Finset.sum_add_distrib, ← sum_div, Finset.sum_sub_distrib]
    ring
  change (∑ i, w i) / n1 - contrast w obs n0 n1 = 0 ↔ _
  rw [he, Finset.sum_eq_zero_iff_of_nonneg (fun i _ => hd i)]
  constructor
  · intro h
    funext i
    have hi := h i (Finset.mem_univ i)
    rcases hw i with a | a <;> rcases ho i with b | b <;>
      simp_all only [d, zero_mul, mul_zero, one_mul, sub_zero, sub_self, zero_div,
        zero_add, add_zero, one_div, inv_eq_zero, h₀.ne', h₁.ne']
  · rintro rfl i _
    rcases hw i with h | h <;> simp [d, h]

/-- On skipped comparisons the error in either operand must fit within
the combined budget. The unresolved case uses both exact operands. -/
theorem screened_tail (a theta fast obs ea et : ℝ)
    (ha : |fast - a| ≤ ea) (ht : |obs - theta| ≤ et) :
    (if abs (|fast| - |obs|) ≤ ea + et then |theta| ≤ |a| else |obs| ≤ |fast|) ↔
       |theta| ≤ |a| := by
  split
  · rfl
  · next h =>
    have h₁ := abs_sub_abs_le_abs_sub fast a
    have h₂ := abs_sub_abs_le_abs_sub a fast
    have h₃ := abs_sub_abs_le_abs_sub obs theta
    have h₄ := abs_sub_abs_le_abs_sub theta obs
    rw [abs_sub_comm a fast] at h₂
    rw [abs_sub_comm theta obs] at h₄
    rcases lt_abs.mp (lt_of_not_ge h) with hp | hm
    · exact iff_of_true (by linarith) (by linarith)
    · exact iff_of_false (by linarith) (by linarith)

/-- The balanced-design score and its complement pass the very same filter. -/
theorem complement_filter {p : ℕ} (X : Fin n → Fin p → ℝ) (w : Fin n → ℝ) (t c : ℝ) :
    Jax.balance X (fun i => 1 - w i) t t ≤ c ↔ Jax.balance X w t t ≤ c := by
  rw [balance_flip]

/-- A zero rank means a vacuous constraint. Ranks beyond the pool size
have no witness. For a positive valid rank the witness is unique. -/
def passesRank (S : Finset (Fin b)) (v : Fin b → ℝ) (k : ℕ) (tau : ℝ) : Prop :=
  k = 0 ∨ ∃ x, Ranked S v k x ∧ x ≤ tau

theorem passesRank_iff (S : Finset (Fin b)) (v : Fin b → ℝ) (k : ℕ) (tau : ℝ) :
    passesRank S v k tau ↔ k ≤ (S.filter fun i => v i ≤ tau).card := by
  constructor
  · rintro (rfl | ⟨x, h, hx⟩)
    · exact Nat.zero_le _
    exact (rank_le h tau).mp hx
  · intro h
    rcases Nat.eq_zero_or_pos k with hz | hp
    · exact Or.inl hz
    obtain ⟨x, hx⟩ := rank_exists S v hp (h.trans (Finset.card_filter_le _ _))
    exact Or.inr ⟨x, hx, (rank_le hx tau).mpr h⟩

theorem strict_cutoff (M count : ℕ) (alpha : ℝ) (hm : 0 < M) (ha : 0 ≤ alpha) :
    alpha / 2 < (count : ℝ) / M ↔ ⌊alpha / 2 * M⌋₊ + 1 ≤ count := by
  have hm' : (0 : ℝ) < M := by exact_mod_cast hm
  rw [lt_div_iff₀ hm', ← Nat.floor_lt (by positivity), Nat.lt_iff_add_one_le]

variable (a s : Fin b → ℝ) (theta tau : ℝ)

def moving (s : Fin b → ℝ) := Finset.univ.filter fun i => 0 < s i

def crossings (i : Fin b) := Jax.crossing (a i) (s i) theta

def fixedGE := (Finset.univ.filter fun i => s i = 0 ∧ theta ≤ a i).card

def fixedLE := (Finset.univ.filter fun i => s i = 0 ∧ a i ≤ theta).card

theorem count_ge (hs : ∀ i, 0 ≤ s i) :
    (Finset.univ.filter fun i => theta ≤ affine (a i) (s i) tau).card =
    ((moving s).filter fun i => crossings a s theta i ≤ tau).card + fixedGE a s theta := by
  unfold moving fixedGE
  rw [Finset.filter_filter, ← Finset.card_union_of_disjoint, ← Finset.filter_or]
  · congr 1
    apply Finset.filter_congr
    intro i _
    rcases (hs i).eq_or_lt with hz | hp
    · simp [affine, ← hz]
    simp only [hp, true_and, hp.ne', false_and, or_false, crossings, Jax.crossing,
      div_le_iff₀ hp, affine]
    constructor <;> intro h <;> linarith
  · apply Finset.disjoint_left.mpr
    intro i h h'
    exact (Finset.mem_filter.mp h).2.1.ne' (Finset.mem_filter.mp h').2.1

theorem count_le (hs : ∀ i, 0 ≤ s i) :
    (Finset.univ.filter fun i => affine (a i) (s i) tau ≤ theta).card =
    ((moving s).filter fun i => -crossings a s theta i ≤ -tau).card + fixedLE a s theta := by
  unfold moving fixedLE
  rw [Finset.filter_filter, ← Finset.card_union_of_disjoint, ← Finset.filter_or]
  · congr 1
    apply Finset.filter_congr
    intro i _
    rcases (hs i).eq_or_lt with hz | hp
    · simp [affine, ← hz]
    simp only [hp, true_and, hp.ne', false_and, or_false, crossings, Jax.crossing,
      neg_le_neg_iff, le_div_iff₀ hp, affine]
    constructor <;> intro h <;> linarith
  · apply Finset.disjoint_left.mpr
    intro i h h'
    exact (Finset.mem_filter.mp h).2.1.ne' (Finset.mem_filter.mp h').2.1

/-- Inclusive tail membership is exactly the closed interval between the
adjusted crossing ranks. Negation implements the descending upper rank.
Constants may contribute to either or both tails. -/
theorem fiducial_inversion (hs : ∀ i, 0 ≤ s i) (alpha : ℝ)
    (hm : 0 < b) (ha : 0 ≤ alpha) :
    let K := ⌊alpha / 2 * b⌋₊ + 1
    (alpha / 2 < ((Finset.univ.filter fun i => theta ≤ affine (a i) (s i) tau).card : ℝ) / b ∧
     alpha / 2 < ((Finset.univ.filter fun i => affine (a i) (s i) tau ≤ theta).card : ℝ) / b) ↔
    (passesRank (moving s) (crossings a s theta) (K - fixedGE a s theta) tau ∧
     passesRank (moving s) (fun i => -crossings a s theta i) (K - fixedLE a s theta) (-tau)) := by
  dsimp only
  rw [strict_cutoff _ _ _ hm ha, strict_cutoff _ _ _ hm ha, count_ge a s theta tau hs,
    count_le a s theta tau hs, passesRank_iff, passesRank_iff, Nat.sub_le_iff_le_add,
    Nat.sub_le_iff_le_add]

end FastRR
