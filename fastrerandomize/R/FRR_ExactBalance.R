# Bound the change in the whitened contrast, then in its squared norm.
# The full-covariance reference fixes the numerical factor L. Diagonal
# normalization uses the population variance of the original binary64 X.
.balance_radius <- function(scores, X, design, t) {
  n <- nrow(X)
  c0 <- n - t
  Z <- design$Xw
  p <- ncol(Z)
  u <- 2^-24
  if ((n + p + 12) * u >= 0.5 || any(!is.finite(Z))) return(Inf)

  # Host centering and multiplication. For the diagonal path use
  # ||x/||x|| - y/||y|||| <= 2 ||x-y||/||y|| for nonzero vectors.
  magnitude <- apply(abs(X), 2L, max)
  host <- 16 * (n + ncol(X) + 4) * .Machine$double.eps *
    (magnitude + .Machine$double.xmin)
  if (is.null(design$L)) {
    inv <- design$S_inv_approx
    if (any(!is.finite(inv) | inv <= 0)) return(Inf)
    host <- 2 * sqrt(n) * host * sqrt(inv)
  } else {
    host <- as.vector(host %*% abs(design$L))
  }
  # Refine even at probability one if centering itself can lose
  # more than a binary32 unit at the standardized scale.
  if (any(!is.finite(host) | host > u)) return(Inf)
  # Any order of summation, with HIGHEST precision for matrix products.
  # Include casts, division and possible flushing of tiny binary32 inputs.
  sums <- colSums(abs(Z))
  reduction <- 4 * (n + 8) * u * sums + 8 * n * 2^-126
  e <- 2 * host + (1 / t + 2 / c0) * reduction + 8 * 2^-126
  scale <- t * as.numeric(c0) / n
  delta <- sqrt(scale * sum(e^2))
  # The norm is Lipschitz. Use an upper bound on its computed magnitude,
  # allowing for the final square, addition and scaling roundoff.
  residual <- 4 * (p + 6) * u * abs(scores) + 8 * (p + 1) * scale * 2^-126
  residual + delta * (2 * sqrt(abs(scores) + residual) + delta)
}

# Evaluate only ambiguous rows. For a column x put D = n sum_t x - t sum x.
# Its contrast is D/(t*(n-t)). On the diagonal path the factor n^2 in
# the inverse population variance cancels, so no square root is required.
.balance_q <- function(pool, index, X, design, t) {
  n <- nrow(X)
  Z <- gmp::as.bigq(X)
  diagonal <- is.null(design$L)
  if (!diagonal) Z <- gmp::`%*%`(Z, gmp::as.bigq(design$L))
  columns <- seq_len(ncol(design$Xw))
  total <- lapply(columns, function(j) sum(Z[, j]))
  if (diagonal) {
    denom <- lapply(columns, function(j) n * sum(Z[, j]^2) - total[[j]]^2)
  }
  factor <- gmp::as.bigq(1) / t / (n - t)
  factor <- if (diagonal) factor * n else factor / n
  .refine_rows(pool, index, max(n, length(columns)), function(W, ids) {
    selected <- gmp::`%*%`(gmp::as.bigq(W), Z)
    score <- gmp::as.bigq(numeric(nrow(W)))
    for (j in columns) {
      if (diagonal && denom[[j]] == 0) next
      square <- (n * selected[, j][] - t * total[[j]])^2
      score <- score + if (diagonal) square / denom[[j]] else square
    }
    score * factor
  })
}

.exact_selection <- function(pool, scores, X, design, t, prob) {
  M <- length(scores)
  # In combn's lexicographic order the complement reverses the order.
  # Each canonical score then occurs twice, including at the cutoff.
  paired <- t == nrow(X) - t
  if (all(X == 0)) return(list(index = seq_len(M), scores = numeric(M)))
  if (paired) scores <- scores[seq_len(M / 2)]
  # With inclusive acceptance, a type-7 interpolation between two
  # successive distinct scores retains exactly those <= the lower one.
  rank <- .probability_rank(M - 1, prob)
  if (paired) rank <- ceiling(rank / 2)
  radius <- .balance_radius(scores, X, design, t)
  keep <- rep(TRUE, length(scores))
  if (rank < length(scores)) {
    window <- .rank_window(scores, radius, rank)
    index <- window$index
    exact <- .balance_q(pool, index, X, design, t)
    cutoff <- .rational_kth(exact, window$k)
    keep <- window$below
    keep[index] <- exact <= cutoff
    scores[index] <- .as_double(exact)
  } else {
    index <- which(!is.finite(scores) | !is.finite(radius))
    if (length(index)) scores[index] <- .as_double(.balance_q(pool, index, X, design, t))
  }
  if (paired) {
    scores <- c(scores, rev(scores))
    keep <- c(keep, rev(keep))
  }
  list(index = which(keep), scores = scores[keep])
}
