# Results and limits

The main conclusions concern the score of a selected draw and the randomization test on a fixed candidate pool. The proofs quantify over arbitrary finite dimensions subject to the stated conditions. Eight trace shapes test how the exporter generalizes the implementation to these dimensions.

## Which assignments are scored

[Assignments.lean](FastRR/Assignments.lean) proves that the scatter on a sorted list of distinct treated indices produces the indicator of that set. The model of the full unfiltered design contains exactly `choose(n, t)` distinct rows and contains a row precisely when it is binary with sum `t`. This assumes the host supplies all the size-`t` subsets once. For a supplied exact cutoff, `exact_filter` retains all ties. Computing the interpolated quantile and enumerating combinations in R are outside this theorem.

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

The proofs concern the affine evaluations and tail comparisons. The stochastic search and finite grid for a bounded fiducial interval have no convergence or coverage certificate here.

## Distances and finite arithmetic

[Distance.lean](FastRR/Distance.lean) proves that the clamped matrix-product formula agrees with the sum of squared coordinate differences. When self-masking is enabled, equal global IDs must denote equal rows. The proofs also cover whitening for Mahalanobis distance, a triangle inequality for Manhattan distance, a coordinate characterization for Chebyshev, the clipped cosine range, nonnegativity for weighted Minkowski distances and the special orders one and two. General metric axioms for every choice of weights and order are outside the scope.

For each approximate whitened contrast with coordinate error at most $e_i$, `balance_error` bounds the score error by the residual of the final scaled reduction plus the scale times $\sum_i e_i(2|d_i|+e_i)$. Here $d_i$ denotes the exact whitened contrast. `rank_preserved` proves that a strict score gap larger than the sum of two error budgets protects their order. These are conditional error bounds.

[The CPU certificates](FastRR/Observations.lean) check 108 observed binary32 entries, covering balance, difference in means, moments, squared Euclidean, Manhattan and full quadratic distances with JIT enabled and disabled. The 54 distinct reference expressions share proofs across matching observations. Each checked word is finite and within $10^{-5}$ absolute error of its generated real expression. The additional 65-column zero-padding comparison is a runtime test.

The audit counts 175 theorem declarations across 13 modules, including auxiliary declarations and 54 CPU certificates. The reference run also passed 16 graph mutation checks and 310 expectations across 78 R tests. JAX tracing, reticulate, the exporter, the interpretation of primitive operations and the recorded inputs and words remain trusted. There is no universal floating-point guarantee, proof of the PRNG distribution, compiler or hardware verification, or GPU execution certificate. User-defined thresholds, backend installation, diagnostics and the separate base-R algorithms are outside the generated Lean model.

## Implementation corrections found during review

| Reproduction | Correction |
| --- | --- |
| With $w=(1,1,0,0)$, $Y=10^{15}+w/8$ and candidates $w$, $1-w$ and $(1,0,1,0)$, the previous p-value was $1/3$. | Keep centered totals through the contrast and account for rounding near the cutoff. Both complementary assignments now count, giving $2/3$. The tests also exercise very small and very large outcomes. |
| A value such as `1 + 1e-10` could round to one before validation. A conflicting R matrix and JAX array could be used for different parts of the same test. | Check original R inputs and require matching copies and observed group sizes. Validate generated binary rows before narrowing their integer representation. |
| The fiducial gain divided by zero at $\alpha=0.5$ and changed sign above it. Pools with enough fixed ties could drive the numerical bracket to extreme values. | Use the minimum positive gain when the normal quantile drops below one. The default gain is preserved. Both searches return infinite bounds when fixed ties already satisfy both tails. |
| The square-root offset turned exact zero distances into $10^{-6}$. Negative feature weights were accepted. | Preserve zero through the square root and enforce finite, nonnegative weights. |

The [kernel regressions](../fastrerandomize/tests/testthat/test-kernels.R) and [distance regressions](../fastrerandomize/tests/testthat/test-distance.R) exercise these corrections. See [the verification guide](README.md) for reproduction commands.
