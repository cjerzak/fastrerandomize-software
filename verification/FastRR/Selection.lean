module

public import FastRR.Generated

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {d : ℕ} (s : Fin d → WithTop ℝ)

theorem stable_sorted {i j : Fin d} (h : i < j) :
    (Jax.sortBalance s i).2 ≤ (Jax.sortBalance s j).2 ∧
    ((Jax.sortBalance s i).2 = (Jax.sortBalance s j).2 →
      (Jax.sortBalance s i).1 < (Jax.sortBalance s j).1) := by
  apply (Prod.Lex.toLex_lt_toLex' (x := (s (stableOrder s i), stableOrder s i))
    (y := (s (stableOrder s j), stableOrder s j))).mp
  exact @OrderIso.strictMono (Fin d) (Fin d) inferInstance
    (scoreOrder s).toPartialOrder.toPreorder
    (@monoEquivOfFin (Fin d) inferInstance (scoreOrder s) d (Fintype.card_fin d)) i j h

theorem sort_bijective : Function.Bijective (fun i => (Jax.sortBalance s i).1) :=
  (stableOrder s).bijective

/-- Every retained position precedes every rejected one, breaking score ties
by original draw index. -/
theorem top_sorted (keep : ℕ) (i j : Fin d) (hi : i.val < keep) (hj : keep ≤ j.val) :
    s (stableOrder s i) ≤ s (stableOrder s j) ∧
      (s (stableOrder s i) = s (stableOrder s j) → stableOrder s i < stableOrder s j) :=
  stable_sorted s (i := i) (j := j) (lt_of_lt_of_le hi hj : i.val < j.val)

def scores (limit : ℕ) (f : Fin d → ℝ) (i : Fin d) := Jax.padded i.val limit (f i)

/-- With finite real scores, padding cannot occupy a slot below the draw limit. -/
theorem no_padding (limit : ℕ) (f : Fin d → ℝ) (h : limit ≤ d)
    (i : Fin d) (hi : i.val < limit) :
    (stableOrder (scores limit f) i).val < limit := by
  let p := stableOrder (scores limit f)
  by_contra bad
  have htop : scores limit f (p i) = ⊤ := ite_eq_right bad
  have before (x : Fin limit) :
      (p.symm (x.castLE h)).val < i.val := by
    let y := x.castLE h
    have hy : scores limit f y < ⊤ := by
      rw [scores, Jax.padded, ite_eq_left (show y.val < limit from x.isLt)]
      exact WithTop.coe_lt_top _
    change p.symm y < i
    by_contra! hle
    have hsorted : scores limit f (p i) ≤ scores limit f (p (p.symm y)) := by
      rcases hle.eq_or_lt with he | hl
      · rw [he]
      · exact (stable_sorted (scores limit f) hl).1
    rw [htop, p.apply_symm_apply] at hsorted
    exact hy.not_ge hsorted
  let g : Fin limit → Fin i.val := fun x => ⟨_, before x⟩
  have inj : Function.Injective g := by
    intro a b he
    have hval : p.symm (a.castLE h) = p.symm (b.castLE h) := Fin.ext (congrArg (@Fin.val i.val) he)
    exact Fin.ext (congrArg (@Fin.val d) (p.symm.injective hval))
  have hcard := Fintype.card_le_of_injective g inj
  rw [Fintype.card_fin, Fintype.card_fin] at hcard
  exact hi.not_ge hcard

theorem selected_score (limit keep : ℕ) (f : Fin d → ℝ)
    (h : limit ≤ d) (hk : keep ≤ limit) (i : Fin d) (hi : i.val < keep) :
    let row := Jax.sortBalance (scores limit f) i
    row.1.val < limit ∧ row.2 = (f row.1 : WithTop ℝ) := by
  have hv := no_padding limit f h i (hi.trans_le hk)
  exact ⟨hv, ite_eq_left hv⟩

/-- Changing the batch width leaves the global index of each draw unchanged. -/
theorem draw_index (idx width : ℕ) :
    idx / width * width + idx % width = idx := by
  rw [Nat.mul_comm, Nat.div_add_mod]

end FastRR
