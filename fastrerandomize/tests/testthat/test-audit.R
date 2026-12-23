# Known answers derived from integer contrasts, independent of either backend.
test_that("both extreme observations include the opposite tie", {
  W <- diag(25)
  y <- c(0, 2, rep(1, 23))
  for (i in 1:2) {
    expect_identical(randomization_test_R(W[i, ], y, W)$p_value, 2 / 25)
    if (jax_is_available()) {
      expect_identical(randomization_test(W[i, ], y, candidate_randomizations = W)$p_value, 2 / 25)
    }
  }
})

test_that("finite fiducial endpoints are exact and independent of RNG", {
  check <- function(w, y, W, alpha, expected) {
    set.seed(1)
    before <- .Random.seed
    expect_equal(randomization_test_R(w, y, W, TRUE, alpha)$FI, expected)
    expect_identical(.Random.seed, before)
    if (jax_is_available()) {
      set.seed(1)
      expect_equal(randomization_test(w, y, alpha, W, findFI = TRUE)$FI, expected)
      expect_identical(.Random.seed, before)
    }
  }
  check(c(0, 1, 0), 1:3, diag(3), 0.8, c(-1, 1))
  w <- c(1, 1, 0, 0)
  for (a in c(0.5, 0.6, 0.999))
    check(w, 1:4, rbind(1 - w, c(0, 1, 0, 1)), a, c(-3, -2))
})

test_that("type-7 filtering preserves the entire cutoff tie and complements", {
  skip_if_no_jax()
  for (case in list(list(1:10, .05, 40), list(c(70, 93, 13, 42), 1/6, 2),
                    list(1:8, 1/70, 8))) {
    x <- case[[1]]
    n <- length(x)
    all <- t(utils::combn(n, n/2, function(i) as.numeric(seq_len(n) %in% i)))
    score <- as.vector((2 * all - 1) %*% x)^2
    expected <- all[score <= stats::quantile(score, case[[2]], type = 7), , drop = FALSE]
    expect_equal(nrow(expected), case[[3]])
    out <- suppressWarnings(generate_randomizations_exact(n, n/2, matrix(x), case[[2]]))
    W <- fastrerandomize:::.to_r(out$candidate_randomizations)
    expect_equal(W, expected)
    expect_equal(colMeans(W), rep(0.5, n))
    scores <- as.numeric(fastrerandomize:::.to_r(out$M_candidate_randomizations))
    expect_identical(scores, rev(scores))
  }
})

test_that("public singleton weights and exact validation match traced ranks and types", {
  skip_if_no_jax()
  invisible(fastrerandomize:::.ensure_backend("fastrerandomize_env", TRUE))
  e <- fastrerandomize:::fastrr_env
  distance <- e$PairwiseWeightedMinkowski
  invalid <- e$InvalidRows
  on.exit({
    e$PairwiseWeightedMinkowski <- distance
    e$InvalidRows <- invalid
  })
  e$PairwiseWeightedMinkowski <- function(A, B, w, p) {
    expect_equal(w$ndim, 1L)
    distance(A, B, w, p)
  }
  e$InvalidRows <- function(W, n1) {
    expect_true(inherits(n1, "python.builtin.object") && !n1$weak_type)
    invalid(W, n1)
  }
  d <- fast_distance(matrix(3), matrix(c(1, 0)), metric = "minkowski", p = 1, weights = 2)
  expect_equal(as.numeric(d), c(4, 6))
  invisible(generate_randomizations_exact(4, 2))
})

test_that("the default filter includes all cutoff ties at either endpoint", {
  skip_if_no_jax()
  for (t in 2:3) for (diag in c(TRUE, FALSE)) for (p in c(0, .3, 1)) {
    x <- c(1:5, 9)
    X <- cbind(x, 2*x) # rank deficient, both scores proportional to D^2
    W <- t(utils::combn(6, t, function(i) as.numeric(seq_len(6) %in% i)))
    scores <- as.numeric((6*W - t) %*% x)^2
    expected <- W[scores <= stats::quantile(scores, p), , drop = FALSE]
    out <- suppressWarnings(generate_randomizations_exact(6, t, X, p, diag))
    expect_equal(fastrerandomize:::.to_r(out$candidate_randomizations), expected)
    expect_length(as.numeric(fastrerandomize:::.to_r(out$M_candidate_randomizations)),
                  nrow(expected))
  }
})

test_that("nearby scores are ordered using the original covariates", {
  skip_if_no_jax()
  # With two treated units there are three different complementary pairs.
  # Only one pair attains the minimum despite float32 rounding all x to 1.
  x <- 1 + 2^-50 * c(0, 1, 3, 5)
  out <- suppressWarnings(generate_randomizations_exact(4, 2, matrix(x), 0))
  expect_equal(fastrerandomize:::.to_r(out$candidate_randomizations),
               rbind(c(1, 0, 0, 1), c(0, 1, 1, 0)))
})

test_that("rank arithmetic preserves the supplied binary64 probability", {
  w <- c(1, 0)
  A <- rbind(w, 1 - w, 1 - w)
  # The binary64 value of 2/3 lies strictly below the rational 2/3.
  expect_equal(randomization_test_R(w, 1:2, A, TRUE, 2/3)$FI, c(-Inf, Inf))
  expect_equal(randomization_test_R(w, 1:2, A, TRUE, 2/3 + 2^-53)$FI, c(-1, -1))
  if (jax_is_available()) {
    expect_equal(randomization_test(w, 1:2, 2/3, A, findFI = TRUE)$FI, c(-Inf, Inf))
    # For the predecessor of 0.4, 1 + 5p is strictly below 3.
    size <- function(p) {
      out <- suppressWarnings(generate_randomizations_exact(4, 2, matrix(0:3), p))
      nrow(fastrerandomize:::.to_r(out$candidate_randomizations))
    }
    expect_equal(size(.4 - 2^-54), 2)
    expect_equal(size(.4), 4)
  }
})

test_that("severe cancellation in centering also refines unfiltered scores", {
  skip_if_no_jax()
  res <- generate_randomizations_exact(4, 2, matrix(2^52 + 0:3), 1)
  scores <- as.numeric(fastrerandomize:::.to_r(res$M_candidate_randomizations))
  expect_equal(scores, c(3.2, .8, 0, 0, .8, 3.2), tolerance = 1e-6)
})

test_that("device-only binary candidates with nonstandard storage refine exactly", {
  skip_if_no_jax()
  invisible(fastrerandomize:::.ensure_backend("fastrerandomize_env", TRUE))
  jnp <- fastrerandomize:::fastrr_env$jnp
  for (dtype in list(jnp$bfloat16, jnp$bool_, jnp$uint8)) {
    A <- jnp$array(diag(2), dtype = dtype)
    out <- randomization_test(c(1, 0), 1:2, candidate_randomizations_array = A, findFI = TRUE)
    expect_identical(out$p_value, 1)
    expect_equal(out$FI, c(-Inf, Inf))
  }
})
