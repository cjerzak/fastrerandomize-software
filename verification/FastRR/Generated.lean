-- Generated from R closures by jax_bridge/run.R and export.py.
-- Each definition projects a live output at arbitrary free indices.
module

public import FastRR.Core

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR.Jax

def insert {n t : ℕ} (idx : Fin t → Fin n) (i : Fin n) : ℝ :=
  (∑ j : Fin t, if idx j = i then (1 : ℝ) else 0)

def invalid {n : ℕ} (w : Fin n → ℝ) (n1 : ℝ) : Prop :=
  ((¬ (∀ i, ((w i = 0) ∨ (w i = 1)))) ∨ ((∑ i, w i) ≠ n1))

def balance {n p : ℕ} (X : Fin n → Fin p → ℝ) (w : Fin n → ℝ) (n0 n1 : ℝ) : ℝ :=
  (((n0 * n1) / (n0 + n1)) * (∑ i, ((((∑ j, (w j * X j i)) * ((1 / n1) + (1 / n0))) - ((∑ j, X j i) / n0)) ^ 2)))

def moments {n : ℕ} (w yc obs : Fin n → ℝ) : ℝ × ℝ × ℝ :=
  ((∑ i, (w i * yc i)),
   (∑ i, (w i * obs i)),
   (∑ i, w i))

def isBinary {b n : ℕ} (W : Fin b → Fin n → ℝ) : Prop :=
  (∀ i j, ((W i j = 0) ∨ (W i j = 1)))

def difference {n : ℕ} (y w : Fin n → ℝ) (n0 n1 : ℝ) : ℝ :=
  (((∑ i, (y i * w i)) / n1) - ((∑ i, (y i * (1 - w i))) / n0))

def sqEuclidGemm {p : ℕ} (a b : Fin p → ℝ) (rowId colId : ℕ) (zeroSelf : Prop) : ℝ :=
  (if (zeroSelf ∧ (rowId = colId)) then 0 else (max ((((∑ i, (a i ^ 2)) + (∑ i, (b i ^ 2))) - (2 * (∑ i, (a i * b i))))) (0)))

def sqEuclidean {p : ℕ} (a b : Fin p → ℝ) : ℝ :=
  (∑ i, ((a i - b i) ^ 2))

def euclidean {p : ℕ} (a b : Fin p → ℝ) : ℝ :=
  (Real.sqrt (∑ i, ((a i - b i) ^ 2)))

def manhattan {p : ℕ} (a b : Fin p → ℝ) : ℝ :=
  (∑ i, |(a i - b i)|)

def chebyshev {p : ℕ} [NeZero p] (a b : Fin p → ℝ) : ℝ :=
  (Finset.univ.sup' Finset.univ_nonempty (fun i => |(a i - b i)|))

def cosine {p : ℕ} (a b : Fin p → ℝ) : ℝ :=
  (1 - (min (1) ((max ((-1)) ((∑ i, ((a i / (min (1000000015047466219876688855040) ((max ((2305843 / 2305843009213693952)) ((Real.sqrt (∑ j, (a j * a j)))))))) * (b i / (min (1000000015047466219876688855040) ((max ((2305843 / 2305843009213693952)) ((Real.sqrt (∑ j, (b j * b j)))))))))))))))

def minkowski {p : ℕ} (a b : Fin p → ℝ) (q : ℝ) : ℝ :=
  (Real.rpow ((∑ i, (Real.rpow (|(a i - b i)|) (q)))) ((1 / q)))

def weightedMinkowski {p : ℕ} (a b : Fin p → ℝ) (v : Fin p → ℝ) (q : ℝ) : ℝ :=
  (Real.rpow ((∑ i, ((Real.rpow (|(a i - b i)|) (q)) * v i))) ((1 / q)))

def mahalanobisFull {p : ℕ} (a b : Fin p → ℝ) (C : Fin p → Fin p → ℝ) : ℝ :=
  (∑ i, ((∑ j, ((a j - b j) * C j i)) * (a i - b i)))

def mahalanobisDiag {p : ℕ} (a b : Fin p → ℝ) (v : Fin p → ℝ) : ℝ :=
  (∑ i, (((a i - b i) ^ 2) * v i))

def sortBalance {d : ℕ} (s : Fin d → WithTop ℝ) (i : Fin d) : Fin d × WithTop ℝ :=
  (stableOrder s i, s (stableOrder s i))

def padded (draw limit : ℕ) (s : ℝ) : WithTop ℝ :=
  (if (draw < limit) then (s : WithTop ℝ) else ⊤)

def components {n : ℕ} (G : ℝ × ℝ × ℝ) (y obs : Fin n → ℝ) (n0 n1 : ℝ) : ℝ × ℝ × ℝ :=
  let r := G.2.2
  let m := G.2.1
  let s := G.1
  let center := (average y)
  let offset := (center * ((r / n1) - (((n : ℝ) - r) / n0)))
  ((((s / n1) - (((∑ i, (y i - center)) - s) / n0)) + offset),
   (((r - m) / n1) + (((∑ i, obs i) - m) / n0)),
   r)

def crossing (a slope theta : ℝ) : ℝ :=
  ((theta - a) / slope)

def contrastQ (treated total n n1 : ℝ) : ℝ :=
  (((n * treated) - (n1 * total)) / (n1 * (n - n1)))

def pValue {b : ℕ} (a : Fin b → ℝ) (tauObs : ℝ) : ℝ :=
  (∑ i, if (|a i| ≥ |tauObs|) then (1 : ℝ) else 0) / (b : ℝ)

end FastRR.Jax
