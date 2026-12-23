module

public import FastRR.Inference

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {ι : Type} {S : Finset ι} {v lo hi : ι → ℝ} {k : ℕ} {x y L H : ℝ}

/-- One-based rank, counting indices rather than distinct values. -/
def Ranked (S : Finset ι) (v : ι → ℝ) (k : ℕ) (x : ℝ) : Prop :=
  (S.filter fun i => v i < x).card < k ∧ k ≤ (S.filter fun i => v i ≤ x).card

theorem rank_le (hx : Ranked S v k x) (z : ℝ) :
    x ≤ z ↔ k ≤ (S.filter fun i => v i ≤ z).card := by
  constructor
  · intro h
    exact hx.2.trans (Finset.card_le_card (fun i hi => by
      obtain ⟨hi, hv⟩ := Finset.mem_filter.mp hi
      exact Finset.mem_filter.mpr ⟨hi, hv.trans h⟩))
  · intro h
    by_contra! hlt
    apply hx.1.not_ge
    exact h.trans (Finset.card_le_card (fun i hi => by
      obtain ⟨hi, hv⟩ := Finset.mem_filter.mp hi
      exact Finset.mem_filter.mpr ⟨hi, hv.trans_lt hlt⟩))

theorem rank_exists (S : Finset ι) (v : ι → ℝ) (hk : 0 < k) (h : k ≤ S.card) :
    ∃ x, Ranked S v k x := by
  let upper := S.filter fun j => k ≤ (S.filter fun i => v i ≤ v j).card
  have hu : upper.Nonempty := by
    obtain ⟨m, hm, hmax⟩ := S.exists_max_image v (Finset.card_pos.mp (hk.trans_le h))
    refine ⟨m, Finset.mem_filter.mpr ⟨hm, h.trans (Finset.card_le_card ?_)⟩⟩
    exact fun i hi => Finset.mem_filter.mpr ⟨hi, hmax i hi⟩
  obtain ⟨j, hj, hmin⟩ := upper.exists_min_image v hu
  refine ⟨v j, ?_, (Finset.mem_filter.mp hj).2⟩
  by_contra! he
  obtain ⟨m, hm, hmax⟩ := Finset.exists_max_image _ v (Finset.card_pos.mp (hk.trans_le he))
  obtain ⟨hms, hlt⟩ := Finset.mem_filter.mp hm
  apply hlt.not_ge
  apply hmin m
  refine Finset.mem_filter.mpr ⟨hms, he.trans (Finset.card_le_card ?_)⟩
  exact fun i hi => Finset.mem_filter.mpr ⟨(Finset.mem_filter.mp hi).1, hmax i hi⟩

theorem rank_mono (hl : Ranked S lo k x) (hh : Ranked S hi k y)
    (bound : ∀ i ∈ S, lo i ≤ hi i) : x ≤ y := by
  apply (rank_le hl y).mpr
  refine hh.2.trans (Finset.card_le_card ?_)
  intro i h
  obtain ⟨hs, hv⟩ := Finset.mem_filter.mp h
  exact Finset.mem_filter.mpr ⟨hs, (bound i hs).trans hv⟩

theorem rank_unique (hx : Ranked S v k x) (hy : Ranked S v k y) : x = y :=
  le_antisymm ((rank_le hx y).mpr hy.2) ((rank_le hy x).mpr hx.2)

/-- The interval of potentially relevant scores used by .rank_window. -/
def window (S : Finset ι) (lo hi : ι → ℝ) (L H : ℝ) : Finset ι :=
  S.filter fun i => L ≤ hi i ∧ lo i ≤ H

def below (S : Finset ι) (hi : ι → ℝ) (L : ℝ) : Finset ι :=
  S.filter fun i => hi i < L

theorem window_count (P : ι → Prop) [DecidablePred P]
    (before : ∀ i ∈ S, hi i < L → P i) (after : ∀ i ∈ S, P i → lo i ≤ H) :
    (S.filter P).card = (below S hi L).card + ((window S lo hi L H).filter P).card := by
  have he : S.filter P = below S hi L ∪ (window S lo hi L H).filter P := by
    ext i
    simp only [Finset.mem_union, Finset.mem_filter, below, window]
    constructor
    · rintro ⟨hs, hp⟩
      rcases lt_or_ge (hi i) L with hl | hl
      · exact Or.inl ⟨hs, hl⟩
      · exact Or.inr ⟨⟨hs, hl, after i hs hp⟩, hp⟩
    · rintro (⟨hs, hl⟩ | ⟨⟨hs, _⟩, hp⟩)
      · exact ⟨hs, before i hs hl⟩
      · exact ⟨hs, hp⟩
  rw [he, Finset.card_union_of_disjoint]
  apply Finset.disjoint_left.mpr
  intro i hb hw
  exact (Finset.mem_filter.mp hb).2.not_ge
    (Finset.mem_filter.mp (Finset.mem_filter.mp hw).1).2.1

/-- Recomputing just the overlapping rows with the offset rank gives
the full-pool order statistic, assuming valid row enclosures. -/
theorem rank_refinement (hl : Ranked S lo k L) (hh : Ranked S hi k H)
    (lower : ∀ i ∈ S, lo i ≤ v i) (upper : ∀ i ∈ S, v i ≤ hi i)
    (hx : Ranked S v k x) :
    Ranked (window S lo hi L H) v (k - (below S hi L).card) x := by
  have h₁ := rank_mono hl hx lower
  have h₂ := rank_mono hx hh upper
  obtain ⟨strict, incl⟩ := hx
  rw [window_count (lo := lo) (hi := hi) (L := L) (H := H) _
    (fun i hs h => (upper i hs).trans_lt (h.trans_le h₁))
    (fun i hs h => (lower i hs).trans (h.le.trans h₂))] at strict
  rw [window_count (lo := lo) (hi := hi) (L := L) (H := H) _
    (fun i hs h => (upper i hs).trans (h.le.trans h₁))
    (fun i hs h => (lower i hs).trans (h.trans h₂))] at incl
  unfold Ranked
  omega

theorem refined_selection (hl : Ranked S lo k L) (hh : Ranked S hi k H)
    (lower : ∀ i ∈ S, lo i ≤ v i) (upper : ∀ i ∈ S, v i ≤ hi i)
    (hx : Ranked S v k x)
    (hy : Ranked (window S lo hi L H) v (k - (below S hi L).card) y) (i : ι) (hs : i ∈ S) :
    (i ∈ below S hi L ∨ (i ∈ window S lo hi L H ∧ v i ≤ y)) ↔ v i ≤ x := by
  rw [rank_unique hy (rank_refinement hl hh lower upper hx)]
  constructor
  · rintro (hb | hw)
    · exact (upper i hs).trans ((Finset.mem_filter.mp hb).2.le.trans (rank_mono hl hx lower))
    · exact hw.2
  · intro h
    rcases lt_or_ge (hi i) L with h' | h'
    · exact Or.inl (Finset.mem_filter.mpr ⟨hs, h'⟩)
    exact Or.inr ⟨Finset.mem_filter.mpr
      ⟨hs, h', (lower i hs).trans (h.trans (rank_mono hx hh upper))⟩, h⟩

/-- Type 7 interpolates adjacent ranks. Every score at the lower rank,
including all its ties, passes. No additional score can lie in the gap. -/
theorem type7_selection (hx : Ranked S v k x) (hy : Ranked S v (k + 1) y)
    (f : ℝ) (hf : 0 ≤ f) (hu : f < 1) (i : ι) (hs : i ∈ S) :
    v i ≤ x + f * (y - x) ↔ v i ≤ x := by
  have hxy := (rank_le hx y).mpr ((Nat.le_succ k).trans hy.2)
  refine ⟨fun h => ?_, fun h => h.trans (le_add_of_nonneg_right
    (mul_nonneg hf (sub_nonneg.mpr hxy)))⟩
  by_contra! hxi
  have hlt : x < y := by
    rcases hxy.eq_or_lt with he | hg
    · rw [← he, sub_self, mul_zero, add_zero] at h
      exact (hxi.not_ge h).elim
    exact hg
  have hiy : v i < y := by
    have := mul_lt_of_lt_one_left (sub_pos.mpr hlt) hu
    linarith
  have hsub : (S.filter fun j => v j ≤ x) ⊂ (S.filter fun j => v j < y) := by
    apply (Finset.ssubset_iff_of_subset ?_).mpr
    · exact ⟨i, Finset.mem_filter.mpr ⟨hs, hiy⟩,
        fun hm => hxi.not_ge (Finset.mem_filter.mp hm).2⟩
    intro j hj
    obtain ⟨hjs, hjx⟩ := Finset.mem_filter.mp hj
    exact Finset.mem_filter.mpr ⟨hjs, hjx.trans_lt hlt⟩
  exact (Nat.not_lt_of_ge (Nat.succ_le_of_lt (hx.2.trans_lt (Finset.card_lt_card hsub)))) hy.1

/-- Each score occurs twice in an equally allocated complementary pool.
Selecting ceil(k/2) on representatives selects rank k on the entire pool. -/
theorem paired_rank (h : Ranked S v ((k + 1) / 2) x) :
    Ranked (S ×ˢ (Finset.univ : Finset Bool)) (fun i => v i.1) k x := by
  have twice (P : ι → Prop) [DecidablePred P] :
      ((S ×ˢ (Finset.univ : Finset Bool)).filter fun i => P i.1).card =
        (S.filter P).card * 2 := by
    have he : ((S ×ˢ (Finset.univ : Finset Bool)).filter fun i => P i.1) =
        S.filter P ×ˢ (Finset.univ : Finset Bool) := by
      ext i
      simp
    rw [he, Finset.card_product]
    simp
  unfold Ranked at *
  rw [twice (fun i => v i < x), twice (fun i => v i ≤ x)]
  omega

/-- Convert the descending upper endpoint to its ascending index. -/
theorem reverse_rank (hk : k ≤ S.card)
    (h : Ranked S v (S.card - k + 1) x) :
    Ranked S (fun i => -v i) k (-x) := by
  have h₁ := Finset.card_filter_add_card_filter_not (s := S) (fun i => v i ≤ x)
  have h₂ := Finset.card_filter_add_card_filter_not (s := S) (fun i => v i < x)
  simp only [not_le, not_lt] at h₁ h₂
  simp only [Ranked, neg_lt_neg_iff, neg_le_neg_iff] at *
  omega

end FastRR
