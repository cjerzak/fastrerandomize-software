# Run one case per fresh R process. See verification/RESULTS.md.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) == 2L)
lib <- file.path(args[1], "R")
for (name in c("HelperFxns", "InitializeJAX", "Refinement", "ExactBalance",
               "RandomizationTest", "S3Constructors", "GenerateRandomizations_Exact")) {
  file <- file.path(lib, paste0("FRR_", name, ".R"))
  if (file.exists(file)) source(file)
}
python <- Sys.getenv("RETICULATE_PYTHON")
stopifnot(nzchar(python))
reticulate::use_python(python, required = TRUE)
suppressWarnings(initialize_jax(conda_env = python))
fastrr_env$jax_checked_env <- python
set.seed(20261223)
case <- match.arg(args[2], c("test", "test-ties", "fi", "fi-ties", "exact", "exact-ties"))
tied <- endsWith(case, "-ties")
if (startsWith(case, "exact")) {
  X <- if (tied) matrix(1:16) else matrix(rnorm(16), ncol = 1)
  rows <- choose(16, 8) / 2 # unique complementary pairs
  run <- function() {
    result <- generate_randomizations_exact(16, 8, X, .05, conda_env = python)
    result$candidate_randomizations$block_until_ready()
    result$M_candidate_randomizations$block_until_ready()
    length(.to_r(result$M_candidate_randomizations))
  }
} else {
  rows <- 8192L
  w <- rep(c(1, 0), 16)
  W <- t(replicate(rows, sample(w)))
  W[1, ] <- w
  y <- if (tied) rep(c(1, 1, 0, 0), 8) else rnorm(length(w))
  fi <- startsWith(case, "fi")
  run <- function() {
    result <- randomization_test(w, y, .05, W, findFI = fi, conda_env = python)
    result$p_value
  }
}
invisible(run())
times <- replicate(7, {
  invisible(gc())
  start <- proc.time()[["elapsed"]]
  invisible(run())
  1000 * (proc.time()[["elapsed"]] - start)
})
# Instrument only the extra untimed invocation, including repeated visits
# to a candidate at different endpoints just once in the fraction.
refined <- NA_real_
if (exists(".refine_rows")) {
  seen <- logical(rows)
  original <- .refine_rows
  .refine_rows <- function(pool, index, n, evaluate) {
    seen[index] <<- TRUE
    original(pool, index, n, evaluate)
  }
  invisible(run())
  refined <- mean(seen)
}
cat(sprintf("%s %s median_ms=%.1f range_ms=[%.1f,%.1f] refined=%.6f\n",
            args[1], case, median(times), min(times), max(times), refined))
