# Exercise the host paths that feed the traced kernels without installing the
# package or creating a Conda environment. run.R initialized this interpreter.
fastrr_env$jax_checked_env <- python
stopifnot(fastrr_env$counter_keys_ok)
X <- cbind(c(-2, 3, 1, 4, -1, 7), c(1, 4, 2, 3, 5, 0))
obs <- c(1, 0, 1, 0, 0, 0)
y <- c(-1, 3, 5, 8, 0, -5)
check_design <- function(diagonal) {
  exact <- generate_randomizations_exact(6, 2, X, approximate_inv = diagonal,
                                         conda_env = python)
  W <- .to_r(exact$candidate_randomizations)
  stopifnot(nrow(W) == choose(6, 2), !anyDuplicated(W), all(rowSums(W) == 2))
  d <- W %*% X / 2 - (1 - W) %*% X / 4
  C <- if (diagonal) diag(1 / colMeans(sweep(X, 2, colMeans(X))^2)) else solve(cov(X))
  scores <- 8 / 6 * rowSums((d %*% C) * d)
  stopifnot(max(abs(scores - .to_r(exact$M_candidate_randomizations))) < 1e-5)

  # The actual R moments and affine expression versus direct imputation.
  G <- .to_r(fastrr_env$CandidateMoments(exact$candidate_randomizations,
    fastrr_env$jnp$array(y - mean(y)), fastrr_env$jnp$array(obs)))
  fi <- .fi_components(G, y, obs, 4, 2)
  stat <- function(w, tau) {
    z <- y - obs * tau + w * tau
    mean(z[w == 1]) - mean(z[w == 0])
  }
  for (tau in c(-1.5, 0, 2)) {
    ref <- apply(W, 1L, stat, tau = tau)
    stopifnot(max(abs(ref - (fi$a + tau * fi$slope))) < 1e-5)
  }
  result <- randomization_test(obs, y, candidate_randomizations_array = exact$candidate_randomizations,
                               conda_env = python)
  stopifnot(result$p_value == mean(abs(apply(W, 1L, stat, tau = 0)) >= abs(stat(obs, 0))))

  # Include a partially filled last batch in each dispatch mode.
  mc <- function(fused, width) {
    old <- options(fastrerandomize.mc_fused = fused)
    on.exit(options(old))
    generate_randomizations_mc(6, 2, X, 0.5, max_draws = 31, batch_size = width,
                               approximate_inv = diagonal, seed = 83, verbose = FALSE,
                               conda_env = python)
  }
  a <- mc(TRUE, 8)
  b <- mc(FALSE, 5)
  stopifnot(identical(.to_r(a$keys_candidate_randomizations), .to_r(b$keys_candidate_randomizations)),
            identical(.to_r(a$candidate_randomizations), .to_r(b$candidate_randomizations)),
            nrow(.to_r(a$candidate_randomizations)) == 16L)
}
check_design(TRUE)
check_design(FALSE)

# Data that lost the complement tie when the kernel reconstructed raw sums.
w <- c(1, 1, 0, 0)
pool <- rbind(w, 1 - w, c(1, 0, 1, 0))
for (outcome in list(1e15 + w / 8, w * 1e-48, w * 1e42)) {
  test <- randomization_test(w, outcome, candidate_randomizations = pool, conda_env = python)
  stopifnot(test$p_value == 2 / 3)
}
interval <- randomization_test(w, 1:4, 0.5, pool, findFI = TRUE, conda_env = python)
stopifnot(identical(interval$FI, c(-Inf, Inf)))
D <- fast_distance(X, row_batch_size = 4, conda_env = python)
stopifnot(all(diag(D) == 0), max(abs(D - as.matrix(stats::dist(X)))) < 1e-5)
cat("R integration checks passed.\n")
