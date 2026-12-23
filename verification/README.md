# Lean verification of fastrerandomize

This project traces the package's R-defined JAX kernels, translates their computations to real arithmetic and checks the resulting theorems in Lean 4. The R package uses `gmp` for rational comparisons. Lean checks the real-arithmetic model of those comparisons.

Start with [the results and assumptions](RESULTS.md), [the generated expressions](FastRR/Generated.lean) and [the combined theorems](FastRR/Pipeline.lean). In particular, `selected_diagonal` and `selected_hotelling` identify the score associated with a retained draw, and `calibrated_repair` gives a conditional finite-sample guarantee for the two-sided test.

## Reproduce the checks

Use Bash, Git, R with `reticulate`, `assertthat` and `gmp`, a Python 3.13 interpreter that R can embed, and Lean's `elan` toolchain manager with `lake` on the path. The optional package tests use `testthat` with `with_mocked_bindings` support and `pkgload`. Run from the repository root.

```bash
cd verification
python3.13 -m venv .venv
.venv/bin/python -m pip install -r jax_bridge/requirements.txt
lake exe cache get $(awk '/^public import Mathlib/ {print $3}' FastRR/Core.lean)
./verify.sh --package
```

If `gmp` is compiled from source, install the system GMP development libraries first. The cache command fetches the mathlib objects used by this development. The first build also downloads the [pinned Lean toolchain](lean-toolchain) and [Lake dependencies](lake-manifest.json). The reference environment used macOS arm64, Lean and mathlib 4.37.1, R 4.6.0, reticulate 1.46.0, gmp 0.7-5.1, JAX and jaxlib 0.11.2 and NumPy 2.5.3. We tested Python 3.13.7 in a fresh virtual environment and 3.13.12 in an existing CPU environment.

If you already have the [Python packages](jax_bridge/requirements.txt), set `PYTHON` to that interpreter's path. By default the script tries `.venv/bin/python` and then `python3`. It selects CPU JAX and disables the compilation cache for the run. The package initializes JAX with x64 disabled.

| Command from this directory | What runs |
| --- | --- |
| `lake build FastRR` | The real proofs and checked-in CPU certificates. Requires only the Lean environment after dependency setup. |
| `./verify.sh` | Live extraction, comparisons with checked-in artifacts, mutation tests, CPU measurements, R integration checks, Lean build, axiom audit and kernel replay |
| `./verify.sh --package` | All of the above and the full package test suite, failing on skipped tests |
| `./verify.sh --write` | Refresh the generated artifacts from the current sources, then check them. Use only after reviewing an intentional source or toolchain change. |

A successful verification ends with `Lean kernel replay and JAX checks passed.` The [package test driver](test-package.R) substitutes the selected Python interpreter for the tests' hard-coded Conda environment name. JAX runs on that interpreter. The [R integration checks](jax_bridge/test_host.R) run independently of testthat and exercise the checkout directly.

## How the source reaches Lean

1. [run.R](jax_bridge/run.R) loads [FRR_InitializeJAX.R](../fastrerandomize/R/FRR_InitializeJAX.R) and the host code from this checkout. It passes the actual JIT closures to Python through reticulate. It also extracts the R syntax of [the moment reconstruction](../fastrerandomize/R/FRR_HelperFxns.R) and the slope, crossing, rational contrast and absolute tail comparison in [FRR_Refinement.R](../fastrerandomize/R/FRR_Refinement.R). The exporter checks that the final operation aggregates the hits by their mean.
2. [trace_ir.py](jax_bridge/trace_ir.py) and [export.py](jax_bridge/export.py) call `jax.make_jaxpr`, follow nested JIT calls and record the typed graphs. [traces.json](jax_bridge/traces.json) includes versions, fingerprints of 34 host functions and 248 traces of 22 kernels on eight shapes. Shape keys give batch size, units, features and treated count. Balance, moments and binary validation use int8, uint16, float32 and int32 assignment inputs in that order.
   [capture.R](jax_bridge/capture.R) also runs public calls through a [monitor](jax_bridge/public_calls.py). It checks 33 distinct signatures across 18 entry points, including singleton weights, exact validation and regeneration from retained draw indices. Each observed input tree must match a specification by rank, shape, dtype and weak typing. The live graph is translated again and its output tree is checked against the actual result.
3. [translate.py](jax_bridge/translate.py) propagates output indices back through broadcasts, gathers, stacks, transposes, reductions and products. It checks each unrolled narrow column against its literal index. The narrow and wide paths must yield identical Lean expressions. Tests include 1, 64 and 65 features and repeated and singleton dimensions. The Monte Carlo checks follow the score, row check, mask, draw index, stable sort and gather through both batch scorers and the fused scan. They check the separate cast and counter inputs used to regenerate selected permutations. [test_trace.py](jax_bridge/test_trace.py) checks that changes to data dependencies, axes, precision, validation, masking and ordering get rejected or change the generated expression.
4. [Generated.lean](FastRR/Generated.lean) contains the extracted definitions. The real model uses finite sums, exact counts, and value-preserving casts. The input indices for the exact scatter are in range and its initial vector is zero. Random sorting is interpreted as a permutation. Padding is represented by the top element above every finite real score. The stable ordering in [Core.lean](FastRR/Core.lean) sorts score and original index lexicographically.
5. [observe.py](jax_bridge/observe.py) executes six kernels with and without JIT. It validates mode, fixture, shape, dtype and every coordinate before grouping equivalent expressions. It exports dyadic sample inputs and raw binary32 output words. [Float32.lean](FastRR/Float32.lean) defines the finite-word test and decoding formula. [Observations.lean](FastRR/Observations.lean) proves absolute error bounds against the generated expressions. If another CPU produces different words, the script checks those statements in `.lake/build/Live.lean` as well.
6. [Audit.lean](Audit.lean) imports the full proof data of every project module. It checks every declaration for unsafe code and axioms outside `propext`, `Classical.choice` and `Quot.sound`, requires the central theorems and counts the CPU certificates. [verify.sh](verify.sh) also invokes `leanchecker` to replay all project modules against their imports.

## Reviewing changes

A normal run leaves the tracked artifacts intact. If the graphs or R fingerprints differ, review the source, trace shapes and dependency versions. After an intentional change, run `./verify.sh --write --package` and inspect the diff.

```bash
git diff -- FastRR/Generated.lean FastRR/Observations.lean jax_bridge/traces.json
```

Graph fingerprints and sampled shapes provide regression evidence. The source loading, JAX tracing, axis generalization, translations and observation capture remain trusted. The [results](RESULTS.md) describe what Lean proves and which runtime behavior needs additional assumptions.
