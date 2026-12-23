module

public import FastRR.Balance

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

variable {p k : ℕ} (a b : Fin p → ℝ)

theorem sq_nonnegative : 0 ≤ Jax.sqEuclidean a b :=
  Finset.sum_nonneg fun _ _ => sq_nonneg _

theorem polarization :
    (∑ i, a i ^ 2) + (∑ i, b i ^ 2) - 2 * (∑ i, a i * b i) = Jax.sqEuclidean a b := by
  rw [← Finset.sum_add_distrib, Finset.mul_sum, ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

/-- Row IDs are global, including for the last partial row batch. -/
theorem gemm_distance (row col : ℕ) (self : Prop) (aligned : self → row = col → a = b) :
    Jax.sqEuclidGemm a b row col self = Jax.sqEuclidean a b := by
  rw [Jax.sqEuclidGemm, polarization, max_eq_left (sq_nonnegative a b)]
  split
  · next h => simp [aligned h.1 h.2, Jax.sqEuclidean]
  · rfl

theorem gemm_euclidean (row col : ℕ) (self : Prop) (aligned : self → row = col → a = b) :
    Real.sqrt (Jax.sqEuclidGemm a b row col self) = Jax.euclidean a b := by
  rw [gemm_distance a b row col self aligned]
  rfl

theorem gemm_zero (i : ℕ) : Real.sqrt (Jax.sqEuclidGemm a a i i True) = 0 := by
  simp [Jax.sqEuclidGemm]

theorem distance_center (c : Fin p → ℝ) :
    Jax.sqEuclidean (fun i => a i - c i) (fun i => b i - c i) = Jax.sqEuclidean a b := by
  simp [Jax.sqEuclidean]

theorem mahalanobis_whiten (L : Fin p → Fin k → ℝ) :
    Jax.sqEuclidean (transform a L) (transform b L) = Jax.mahalanobisFull a b (gram L) := by
  change _ = quadratic (fun i => a i - b i) (gram L)
  rw [← transform_sq, Jax.sqEuclidean]
  simp only [transform, sub_mul, Finset.sum_sub_distrib]

theorem mahalanobis_diag (v : Fin p → ℝ) (hv : ∀ i, 0 ≤ v i) :
    Jax.sqEuclidean (fun i => a i * Real.sqrt (v i)) (fun i => b i * Real.sqrt (v i)) =
      Jax.mahalanobisDiag a b v := by
  refine Finset.sum_congr rfl ?_
  intro i _
  rw [← sub_mul, mul_pow, Real.sq_sqrt (hv i)]

theorem manhattan_triangle (c : Fin p → ℝ) :
    Jax.manhattan a c ≤ Jax.manhattan a b + Jax.manhattan b c := by
  unfold Jax.manhattan
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_le_sum fun i _ => abs_sub_le _ _ _

theorem chebyshev_iff [NeZero p] (r : ℝ) :
    Jax.chebyshev a b ≤ r ↔ ∀ i, |a i - b i| ≤ r := by
  simp [Jax.chebyshev, Finset.sup'_le_iff]

theorem cosine_range : 0 ≤ Jax.cosine a b ∧ Jax.cosine a b ≤ 2 := by
  unfold Jax.cosine
  constructor
  · exact sub_nonneg.mpr (min_le_left _ _)
  · rw [sub_le_comm]
    exact le_min (by norm_num) (le_trans (by norm_num : (1 : ℝ) - 2 ≤ -1) (le_max_left _ _))

theorem weighted_nonnegative (v : Fin p → ℝ) (hv : ∀ i, 0 ≤ v i) (q : ℝ) :
    0 ≤ Jax.weightedMinkowski a b v q := by
  exact Real.rpow_nonneg (Finset.sum_nonneg fun i _ =>
    mul_nonneg (Real.rpow_nonneg (abs_nonneg _) _) (hv i)) _

theorem minkowski_one : Jax.minkowski a b 1 = Jax.manhattan a b := by
  simp [Jax.minkowski, Jax.manhattan, Real.rpow_eq_pow]

theorem minkowski_two : Jax.minkowski a b 2 = Jax.euclidean a b := by
  simp [Jax.minkowski, Jax.euclidean, Real.rpow_eq_pow,
    Real.sqrt_eq_rpow, sq_abs]

theorem weighted_one (v : Fin p → ℝ) :
    Jax.weightedMinkowski a b v 1 = ∑ i, |a i - b i| * v i := by
  simp [Jax.weightedMinkowski, Real.rpow_eq_pow]

end FastRR
