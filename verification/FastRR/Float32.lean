module

public import FastRR.Generated

@[expose] public section
noncomputable section
open scoped Classical
namespace FastRR

namespace CPU

/-- Split a nonnegative 32-bit word into sign, biased exponent and fraction.
The sign of zero is immaterial for an absolute error statement. -/
def exponent (u : ℕ) := u / 8388608 % 256

def finite (u : ℕ) : Prop := u < 4294967296 ∧ exponent u < 255

/-- IEEE binary32. For normal values the significand has a hidden bit and
scale 2^(E - 150). Subnormals have scale 2^(-149) and no hidden bit. -/
def decode (u : ℕ) : ℝ :=
  let mant : ℝ := ↑(u % 8388608)
  (if u < 2147483648 then 1 else -1) *
    (if exponent u = 0 then mant / 2^149
     else (8388608 + mant) * 2^(exponent u) / 2^150)

def within (u : ℕ) (target : ℝ) : Prop :=
  finite u ∧ |decode u - target| ≤ 1 / 100000

theorem zero : decode 0 = 0 := by norm_num [decode, exponent]

theorem negOne : decode 3212836864 = -1 := by norm_num [decode, exponent]

theorem smallest : decode 1 = 1 / 2^149 := by norm_num [decode, exponent]

theorem infinity : ¬ finite 2139095040 := by norm_num [finite, exponent]

end CPU

end FastRR
