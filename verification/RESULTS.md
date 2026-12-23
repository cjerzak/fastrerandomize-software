# Results and limits

The main conclusions concern the score of a selected draw and the randomization test on a fixed candidate pool. The proofs quantify over arbitrary finite dimensions subject to the stated conditions. Eight synthetic shapes exercise 22 kernels. Public R tests separately capture 33 signatures across 18 dispatch targets.

## Which assignments are scored

[Assignments.lean](FastRR/Assignments.lean) proves that the scatter on a sorted list of distinct treated indices produces the indicator of that set. The model of the full unfiltered design contains exactly `choose(n, t)` distinct rows and contains a row precisely when it is binary with sum `t`. This assumes the host supplies all the size-`t` subsets once. For a supplied exact cutoff, `exact_filter` retains all ties. [Ranks.lean](FastRR/Ranks.lean) extends this to the default type-7 selection rule. Between consecutive ranks, an interpolated cutoff selects exactly the rows at or below the lower score (`type7_selection`). At probability one the whole pool passes. `paired_rank` proves the adjustment to the rank when each score occurs twice. `complement_filter` in [Inversion.lean](FastRR/Inversion.lean) gives the equal-allocation membership equivalence. The R implementation relies on the lexicographic order of `combn`, in which the complement reverses the row order.

For enclosures containing every true score, `rank_refinement` proves the adjusted rank in the overlap window gives the original order statistic. `refined_selection` proves the resulting membership decision row by row. The implementation takes partial order statistics of the lower and upper bounds, retains rows strictly below the window, and refines overlapping rows by exact rational comparisons. The same window rule applies to fiducial crossings. Nonfinite estimates trigger refinement.

Permuting a valid base vector preserves its treatment count and binary entries. The exported row validator checks both conditions. This matters for a row such as `(2, 0, 0, 0)`, whose sum passes a count-only check for two treated units.

[Selection.lean](FastRR/Selection.lean) proves stable ordering of every finite list of scores. Ties favor earlier draws. If the requested count is at most the number of real draws, padding cannot be selected. The proof allows repeated treatment assignments at different indices. It requires finite scores and a padding suffix. It does not require independent random draws.

## What the balance score measures

For a checked row with positive treated and control counts, let $d_j$ be the treated mean minus the control mean of feature $j$. [Contrast.lean](FastRR/Contrast.lean) identifies this contrast with the weighted sums in the traced code. [Balance.lean](FastRR/Balance.lean) and [Pipeline.lean](FastRR/Pipeline.lean) give the following results.

| Theorem | Conclusion |
| --- | --- |
| `selected_diagonal` | The selected row is valid and its score is $n_0 n_1/(n_0+n_1)$ times $\sum_j d_j^2/v_j$ for nonnegative variances $v_j$. A zero variance contributes zero. The package prepares population variances for this path. |
| `selected_hotelling` | With any factor $L$ satisfying $LL^T=C$, the selected score is $n_0 n_1/(n_0+n_1)$ times $d^T C d$. A rectangular factor can represent a pseudoinverse. |
| `balance_flip` | Complementing the row and swapping the group sizes preserves the score. |
| `balance_nonneg` | The whitened score is nonnegative. |

These results include the centering step. They assume the supplied centers, variances and factor describe the data as intended. In particular, the proofs do not certify the numerical eigensolver or its eigenvalue tolerance.

## What the test guarantees

[Inference.lean](FastRR/Inference.lean) proves that the moments and the R reconstruction give the direct contrast of the imputed outcomes $Y-W_{obs}\tau+w\tau$ at every real effect $\tau$. It covers arbitrary nonzero input scaling, centering and binary candidates. On the warning path for unequal candidate counts, the formula uses the observed denominators. Its interpretation as ordinary group means requires matching counts.

* `slope_nonneg` proves monotonicity for binary candidate and observed assignments with positive denominators. `observed_fixed` proves the observed row ties for all effects. `unbounded` proves why fixed ties exceeding the tail threshold make every effect acceptable.
* `pValue_recovered` gives the fraction of candidate indices whose absolute contrast meets or exceeds the observed magnitude.
* `calibration` proves that the fraction of indices with a p-value at most $\alpha$ is at most $\alpha$. This gives finite-sample validity **when the observed index is uniform on that same fixed pool**. Multiplicities count. Independent Monte Carlo reference pools, unequal selection probabilities and uncertainty in a simulated reference distribution require separate analysis.
* `calibrated_repair` combines this result with the reconstructed statistic and the near-tie rule. It assumes every skipped row's absolute statistic error is bounded by the recheck tolerance. [Bounds.lean](FastRR/Bounds.lean) also gives the corresponding equality for any reference vector, including one computed by R.

[Inversion.lean](FastRR/Inversion.lean) connects the generated rational contrast to the group contrast (`contrast_rational`) and proves that comparing absolute numerators preserves tail membership (`numerator_tail`). `screened_tail` accounts for approximation in both the candidate and the reported observed contrast. It requires valid individual error budgets.

For a pool of size $M$, each tail needs $K=1+\lfloor M\alpha/2\rfloor$ hits. The two counts include ties. `zero_slope_iff` proves that only copies of the observed row have zero slope. Subtract their contribution to each tail, then use the adjusted ascending and descending crossing ranks. `fiducial_inversion` proves the equivalence for every real effect and `reverse_rank` justifies the ascending index used for the upper bound. A zero adjusted rank imposes no constraint. The host represents missing constraints by infinite endpoints. The proof establishes inversion of the stated acceptance rule. A statistical coverage guarantee for the interval would require separate sampling assumptions.

The R code evaluates probabilities as their supplied binary64 values. For example, the R value of `2/3` is just below the rational number $2/3$, so one fixed tie among three rows strictly exceeds that tail cutoff. Both rank calculations use integer division on GMP numerators and denominators. Output conversion to binary64 occurs after comparison. The public randomization tests retain their exact observed contrast internally. The standalone R interval helper requires a finite supplied reference.

## Distances and finite arithmetic

[Distance.lean](FastRR/Distance.lean) proves that the clamped matrix-product formula agrees with the sum of squared coordinate differences. When self-masking is enabled, equal global IDs must denote equal rows. The proofs also cover whitening for Mahalanobis distance, a triangle inequality for Manhattan distance, a coordinate characterization for Chebyshev, the clipped cosine range, nonnegativity for weighted Minkowski distances and the special orders one and two. General metric axioms for every choice of weights and order are outside the scope.

For each approximate whitened contrast with coordinate error at most $e_i$, `balance_error` bounds the score error by the residual of the final scaled reduction plus the scale times $\sum_i e_i(2|d_i|+e_i)$. Here $d_i$ denotes the exact whitened contrast. `rank_preserved` proves that a strict score gap larger than the sum of two error budgets protects their order. These are conditional error bounds.

[The CPU certificates](FastRR/Observations.lean) check 108 observed binary32 entries, covering balance, difference in means, moments, squared Euclidean, Manhattan and full quadratic distances with JIT enabled and disabled. The 54 distinct reference expressions share proofs across matching observations. Each checked word is finite and within $10^{-5}$ absolute error of its generated real expression. The additional 65-column zero-padding comparison is a runtime test.

The axiom audit counts 201 theorem declarations in 15 modules, including auxiliary declarations and 54 CPU certificates. The bridge exercises 17 graph mutations, three public signature changes and missing or duplicated CPU observations. See the [adversarial review](AUDIT.md) for the controls and regression results.

## Numerical assumptions

The implementation screens on floating-point values. The formal rank results assume valid enclosures. They do not establish the numerical budgets for every possible compiler or reduction order.

- Inference budgets allow for host centering and reconstruction, binary32 input rounding, any summation tree within the usual reduction error bound and flushing tiny values to zero. Counts use exact binary indicators through $2^{24}$ units and host recounting above that threshold. If a budget cannot be used, the affected rows are recomputed.
- Balance budgets propagate column errors through the whitened contrast and squared norm. Poor host centering can trigger refinement even at probability one. The reference uses the original covariates and exact population variances for diagonal scoring. Full covariance uses the computed whitening factor as a fixed input. Returned device scores are float32 approximations even where membership used exact arithmetic.
- Trusted components include source loading, reticulate, JAX tracing, shape generalization, the exporter, R control flow and indexing, GMP operations, and measurement capture. Sampled signatures and host fingerprints detect drift. The proofs exclude compiler correctness, PRNG distribution, GPU behavior, arbitrary custom thresholds, backend installation and the standalone base-R generator.

## CPU cost of refinement

The [benchmark](../benchmarks/refinement.R) compares the audited commit `2f9e1b1` with the repaired implementation at `7fccc78`. Times are milliseconds per call, shown as the median and range of seven warm calls after one warm-up. Each row and version ran in its own R process on macOS arm64 with CPU JAX. The memory columns are peak resident MiB for each process, including R, Python, compilation and the measurement call. These short runs describe the fixtures and do not establish a general speedup.

| Workload | Baseline ms | Repaired ms | Baseline MiB | Repaired MiB | Refined |
| --- | ---: | ---: | ---: | ---: | ---: |
| Test, continuous | 4 (4–7) | 5 (5–13) | 455.5 | 453.9 | 0.012% |
| Test, many ties | 14 (13–18) | 54 (52–58) | 453.5 | 486.3 | 27.03% |
| Test and interval, continuous | 10 (9–21) | 5 (5–10) | 494.0 | 468.8 | 0.037% |
| Test and interval, many ties | 19 (19–30) | 51 (50–56) | 486.1 | 471.8 | 28.66% |
| Exact enumeration, continuous | 10 (9–17) | 10 (9–21) | 441.7 | 464.4 | 0.078% |
| Exact enumeration, many ties | 10 (9–17) | 20 (19–30) | 457.5 | 462.8 | 8.07% |

The tests use 8,192 rows and 32 units with equal allocation. Enumeration uses 16 units, eight treated, one feature and a 5% nominal cutoff. The final column counts unique candidate indices or complementary pairs visited by GMP in an extra untimed invocation. Dense ties make the fallback more expensive. A fully ambiguous pool can require exact arithmetic for every candidate.

Run from the repository root after [setting up verification](README.md). The memory option below is for macOS.

```bash
base_dir="$(mktemp -d)"
git archive 2f9e1b1 fastrerandomize | tar -xf - -C "$base_dir"
export RETICULATE_PYTHON="$PWD/verification/.venv/bin/python"
export JAX_PLATFORMS=cpu JAX_ENABLE_COMPILATION_CACHE=false
for test in test test-ties fi fi-ties exact exact-ties
do
  for version in "$base_dir/fastrerandomize" fastrerandomize
  do
    /usr/bin/time -l Rscript --vanilla benchmarks/refinement.R "$version" "$test"
  done
done
```
