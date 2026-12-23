module

public import FastRR.Contrast

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {n t b : ℕ}

theorem invalid_iff (w : Fin n → ℝ) (n1 : ℝ) :
    ¬ Jax.invalid w n1 ↔ Binary w ∧ (∑ i, w i) = n1 := by
  simp only [Jax.invalid, Binary, not_or, ne_eq, not_not]

theorem isBinary_iff (W : Fin b → Fin n → ℝ) : Jax.isBinary W ↔ ∀ j, Binary (W j) :=
  Iff.rfl

theorem checked_design (w : Fin n → ℝ) (n1 : ℝ)
    (h : ¬ Jax.invalid w n1) (h₁ : 0 < n1) (h₀ : n1 < n) :
    Design w (n - n1) n1 := by
  obtain ⟨hb, ht⟩ := (invalid_iff _ _).mp h
  exact ⟨hb, ht, by simp [Finset.sum_sub_distrib, ht], sub_pos.mpr h₀, h₁⟩

/-- The same validity check works for every possible permutation, independently
of how its random sorting keys were obtained. -/
theorem permute_valid (w : Fin n → ℝ) (n1 : ℝ) (σ : Fin n ≃ Fin n)
    (h : ¬ Jax.invalid w n1) : ¬ Jax.invalid (fun i => w (σ i)) n1 := by
  obtain ⟨hb, ht⟩ := (invalid_iff _ _).mp h
  exact (invalid_iff _ _).mpr ⟨fun i => hb (σ i), (Equiv.sum_comp σ w).trans ht⟩

def indicator (s : Finset (Fin n)) (i : Fin n) : ℝ := if i ∈ s then 1 else 0

theorem insert_indicator (s : Finset (Fin n)) (h : s.card = t) :
    Jax.insert (s.orderEmbOfFin h) = indicator s := by
  funext i
  unfold Jax.insert indicator
  by_cases hi : i ∈ s
  · have hr : i ∈ Set.range (s.orderEmbOfFin h) := by
      rw [Finset.range_orderEmbOfFin]
      exact hi
    obtain ⟨k, hk⟩ := hr
    rw [ite_eq_left hi, Finset.sum_eq_single k, ite_eq_left hk]
    · intro j _ hj
      exact ite_eq_right fun he => hj ((s.orderEmbOfFin h).injective (he.trans hk.symm))
    · simp
  · rw [ite_eq_right hi]
    refine Finset.sum_eq_zero fun j _ => ite_eq_right ?_
    intro he
    exact hi (he ▸ s.orderEmbOfFin_mem h j)

theorem indicator_valid (s : Finset (Fin n)) : ¬ Jax.invalid (indicator s) s.card := by
  rw [invalid_iff]
  constructor
  · intro i
    by_cases hi : i ∈ s <;> simp [indicator, hi]
  · simp [indicator]

theorem indicator_injective : Function.Injective (@indicator n) := by
  intro s t h
  ext i
  have he := congrFun h i
  by_cases hs : i ∈ s <;> by_cases ht : i ∈ t <;> simp_all [indicator]

/-- Mathematical input to the exact filter when combn lists the t-subsets. -/
def exactRows (n t : ℕ) : Finset (Fin n → ℝ) :=
  (Finset.univ.powersetCard t).image indicator

theorem exact_count : (exactRows n t).card = n.choose t := by
  rw [exactRows, Finset.card_image_of_injective _ indicator_injective]
  simp

theorem exact_iff (w : Fin n → ℝ) : w ∈ exactRows n t ↔ ¬ Jax.invalid w t := by
  rw [exactRows, Finset.mem_image]
  constructor
  · rintro ⟨s, hs, rfl⟩
    rw [← (Finset.mem_powersetCard.mp hs).2]
    exact indicator_valid s
  · intro h
    obtain ⟨hb, ht⟩ := (invalid_iff _ _).mp h
    let s := Finset.univ.filter fun i => w i = 1
    have he : indicator s = w := by
      funext i
      rcases hb i with hi | hi <;> simp [indicator, s, hi]
    refine ⟨s, Finset.mem_powersetCard.mpr ⟨Finset.subset_univ _, ?_⟩, he⟩
    have heq := ((invalid_iff _ _).mp (indicator_valid s)).2
    rw [he, ht] at heq
    exact Nat.cast_injective (R := ℝ) heq.symm

theorem exact_filter (score : (Fin n → ℝ) → ℝ) (cut : ℝ) (w : Fin n → ℝ) :
    w ∈ (exactRows n t).filter (fun row => score row ≤ cut) ↔
      ¬ Jax.invalid w t ∧ score w ≤ cut := by
  simp only [Finset.mem_filter, exact_iff]

end FastRR
