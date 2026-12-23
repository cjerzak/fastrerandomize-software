# Exercise the complete package suite with the verification interpreter.
# Only environment selection is substituted. The JAX calls use the CPU backend.
python <- Sys.getenv("RETICULATE_PYTHON")
reticulate::use_python(python, required = TRUE)
stopifnot(reticulate::py_module_available("jax"))
suite <- testthat::with_mocked_bindings(
  testthat::test_local("../fastrerandomize", reporter = "summary", stop_on_failure = TRUE),
  use_condaenv = function(...) reticulate::use_python(python, required = TRUE),
  .package = "reticulate"
)
results <- as.data.frame(suite)
stopifnot(!any(results$skipped), !any(results$error), sum(results$failed) == 0)
cat(sprintf("Passed %d expectations across %d package tests.\n", sum(results$passed), nrow(results)))
