module

import Lean
import all FastRR
import all FastRR.Assignments
import all FastRR.Balance
import all FastRR.Bounds
import all FastRR.Contrast
import all FastRR.Core
import all FastRR.Distance
import all FastRR.Float32
import all FastRR.Generated
import all FastRR.Inference
import all FastRR.Inversion
import all FastRR.Observations
import all FastRR.Ranks
import all FastRR.Pipeline
import all FastRR.Selection

/- Inspect the whole project and require the main results and the individual
CPU certificates, so dropping a module cannot silently pass the audit. -/

open Lean

set_option maxHeartbeats 4000000 in
run_cmd do
  let env ← getEnv
  let allowed := [``propext, ``Classical.choice, ``Quot.sound]
  let mut seen : NameSet := {}
  let mut modules : Nat := 0
  let mut statements : Nat := 0
  let mut samples : Nat := 0
  for name in env.header.moduleNames, data in env.header.moduleData do
    unless (`FastRR).isPrefixOf name do continue
    modules := modules + 1
    for c in data.constants do
      if c.isUnsafe then throwError "Unsafe declaration {c.name}"
      for ax in ← collectAxioms c.name do
        unless allowed.contains ax do throwError "Disallowed axiom {ax} in {c.name}"
      if c.isTheorem && !c.name.isInternal then
        seen := seen.insert c.name
        statements := statements + 1
        if name == `FastRR.Observations && c.name.toString.startsWith "FastRR.CPU.Samples.observed_" then
          samples := samples + 1
  for t in [``FastRR.insert_indicator, ``FastRR.exact_count, ``FastRR.exact_iff,
      ``FastRR.exact_filter, ``FastRR.permute_valid, ``FastRR.checked_design,
      ``FastRR.group_means, ``FastRR.balance_diagonal, ``FastRR.balance_full,
      ``FastRR.balance_nonneg, ``FastRR.balance_flip, ``FastRR.stable_sorted,
      ``FastRR.no_padding, ``FastRR.selected_hotelling, ``FastRR.selected_diagonal,
      ``FastRR.contrast_rational, ``FastRR.numerator_tail, ``FastRR.complement_filter,
      ``FastRR.zero_slope_iff, ``FastRR.screened_tail, ``FastRR.paired_rank, ``FastRR.reverse_rank,
      ``FastRR.rank_exists, ``FastRR.rank_unique, ``FastRR.rank_refinement,
      ``FastRR.refined_selection, ``FastRR.type7_selection,
      ``FastRR.strict_cutoff, ``FastRR.fiducial_inversion,
      ``FastRR.calibrated_repair, ``FastRR.affine_statistic,
      ``FastRR.slope_nonneg, ``FastRR.unbounded, ``FastRR.pValue_recovered,
      ``FastRR.calibration, ``FastRR.repaired_pValue, ``FastRR.balance_error,
      ``FastRR.rank_preserved, ``FastRR.gemm_distance, ``FastRR.mahalanobis_whiten,
      ``FastRR.minkowski_two, ``FastRR.cosine_range, ``FastRR.chebyshev_iff,
      ``FastRR.CPU.infinity, ``FastRR.CPU.Samples.observed_53] do
    unless seen.contains t do throwError "Missing theorem {t}"
  unless samples == 54 do throwError "Expected 54 CPU certificates, found {samples}"
  logInfo m!"Axiom audit passed for {statements} theorems in {modules} modules including {samples} CPU certificates."
