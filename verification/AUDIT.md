# Adversarial review of the 0.5.0 repairs

**All five original findings are resolved within the tested scope.** Three independent reviewers challenged the implementation, and a fourth reproduced the statistical answers without reading the package. They reviewed the code through `7fccc78` against baseline `2f9e1b1`. This was a standard internal review on CPU.

## Claim and controls

The public tests count true absolute ties and invert the two strict probability cuts, using a fixed pool of binary assignments and finite supplied data. The default exact-design filter preserves cutoff ties, including complements at equal allocation. The bridge checks the exercised public calls and both CPU execution modes. These claims rely on the [numerical assumptions](RESULTS.md#numerical-assumptions).

| Control | Required outcome | Evidence after repair |
| --- | --- | --- |
| Inversion for the three-unit example at 0.8 | Closed interval [−1, 1] | Both R paths agree, with unchanged RNG state |
| Four units at 0.5, 0.6 and 0.999 | Closed interval [−3, −2] | Both paths agree |
| 25 singleton assignments, two extreme outcomes | Both p-values equal 2/25 | The former 1/25 case now passes |
| Equal allocations on 10, 4 and 8 units | Retain 40, 2 and 8 rows respectively | Exact row sets agree, every marginal equals 0.5 |
| Weighted distance with one feature | Distances 4 and 6 | Scalar-weight regression fails signature validation |
| Exact and Monte Carlo validation | Strong count type and signed retained index | Weak count, unsigned index and monitor bypass are rejected |
| Missing, duplicated or truncated CPU evidence | Verification fails | Each control fails before certificate grouping |
| Infinite eager output paired with a valid JIT output | Lean rejects the bad word | The planted word survives grouping and fails the proof |

The [audit fixtures](../fastrerandomize/tests/testthat/test-audit.R) and [pure R tests](../fastrerandomize/tests/testthat/test-pure-r.R) include permanent numerical regressions. Graph and CPU controls are in [test_trace.py](jax_bridge/test_trace.py), [public_calls.py](jax_bridge/public_calls.py) and [test_observe.py](jax_bridge/test_observe.py).

## What the independent passes found

- **Inversion and reporting.** Comparing two rounded probabilities lost a fixed tie at the binary64 value of 2/3. GMP integer division now determines the rank. Exact residual comparisons also fixed rounding at subnormal values. The device fallback now converts validated binary rows to a portable integer type. A direct potential-outcome helper now combines treatment switches before applying the effect. The reviewer reported agreement with Python fractions on 4,600 inference cases, 3,119 rank boundaries, 25,170 rounding cases and 3,500 direct imputations. Eleven device dtypes passed the targeted checks.
- **Exact balance.** The predecessor of 0.4 rounded the type-7 index up to a different rank. The new integer calculation fixed it. A large-offset test at acceptance probability one also exposed an inaccurate returned score, now refined when centering loses precision. The reviewer reported 11,162 matching rational scores across 555 designs, 6,415 internal selections, 372 public calls and ten multi-batch tie cases. The largest sampled error used 1.68% of its finite screening radius.
- **Proof and trace coverage.** A separate monitor found three omitted signatures for regenerating keys at retained draw indices. The repaired monitor agrees on all 33 signatures. Independent proof mutations changed the strict cutoff, overlap window, reversed index and paired rank. All failed at the affected proof steps. Kernel replay passed for all 15 modules.
- **Clean-room reproduction.** Direct rational imputation at crossings and in the gaps agreed with the rank specification in 1,638,468 level-specific checks on 314,316 pools and outcome configurations for two through four units. Enumeration and independent subset-sum calculations agreed on the three balance examples. The reviewer reported agreement in 2,646 quantile checks.

The independent search counts above describe the reviewers' one-time experiments. The checked-in regression suite is the reproducible release check. The package driver passed 605 expectations across 89 tests without skips. The source archive also passed `R CMD check`, including the PDF manual and vignette rebuild. The standard check environment skipped ten JAX-dependent tests or files because the named Conda environment was absent. The verification driver supplied the pinned CPU interpreter and ran those paths.

## Remaining limits

The first unsupported extension is the assertion that floating-point error estimates enclose the real score on every backend. Lean establishes the implications of those bounds. CPU sampling gives additional evidence. GPU behavior, the numerical eigensolver, all possible host call signatures and pools beyond the binary32 count threshold were outside the independent runs. Statistical interval coverage requires separate sampling assumptions.
