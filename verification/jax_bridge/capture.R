# Wrap the actual dispatch targets only for this suite. Restore them before
# synthetic tracing so the latter does not count as public call coverage.
capture_public <- function() {
  monitor <- import_from_path("public_calls", path = "jax_bridge")
  mc <- c(batch = "CounterScore", batch_from_keys = "BatchScore", all = "FusedScore")
  direct <- setdiff(names(kernels), mc)
  saved <- fastrr_env$MCScorers
  on.exit({
    for (key in direct) fastrr_env[[key]] <- kernels[[key]]
    fastrr_env$MCScorers <- saved
  })
  for (key in direct) fastrr_env[[key]] <- monitor$watch(key, kernels[[key]])
  for (key in names(mc)) {
    fastrr_env$MCScorers[[key]] <- monitor$watch(mc[[key]], saved[[key]])
  }
  source("jax_bridge/test_host.R", local = TRUE)

  singleton <- fast_distance(matrix(3), matrix(c(1, 0)), metric = "minkowski",
                             p = 1, weights = 2, conda_env = python)
  stopifnot(identical(as.numeric(singleton), c(4, 6)))
  for (metric in c("manhattan", "chebyshev", "cosine", "minkowski"))
    fast_distance(X, metric = metric, conda_env = python)
  fast_distance(X, metric = "mahalanobis", cov_inv = diag(c(1, -1)),
                approximate_inv = FALSE, squared = TRUE, conda_env = python)
  for (p in c(64, 65)) {
    wide <- matrix(rep(X[, 1], p), nrow(X))
    generate_randomizations_exact(6, 2, wide, 0.8, conda_env = python)
  }
  # Exercise the alternate split-key dispatch too.
  counter <- fastrr_env$counter_keys_ok
  on.exit({ fastrr_env$counter_keys_ok <- counter }, add = TRUE)
  fastrr_env$counter_keys_ok <- FALSE
  mc <- generate_randomizations_mc(6, 2, X, 0.5, max_draws = 31, batch_size = 8L,
                                   seed = 83, verbose = FALSE, conda_env = python)
  randomization_test(obs, y, candidate_randomizations_array = mc$candidate_randomizations,
                     findFI = TRUE, conda_env = python)
  invisible(NULL)
}
capture_public()
