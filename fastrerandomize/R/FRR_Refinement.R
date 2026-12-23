# Keep the screened values as doubles, and only fetch the selected rows from
# a device-resident pool. A length-one index must still be a vector in JAX.
.candidate_rows <- function(pool, index) {
  if (is.matrix(pool)) return(pool[index, , drop = FALSE])
  jnp <- fastrr_env$jnp
  ids <- jnp$array(array(as.integer(index - 1), length(index)), dtype = jnp$int32)
  # Some device dtypes (notably bfloat16) have no R matrix conversion.
  # Validation has already established binary entries.
  rows <- jnp$take(pool, ids, axis = 0L)
  as.matrix(.to_r(jnp$equal(rows, 1L)$astype(jnp$int32)))
}

# Bound temporary expansion into GMP numbers, including in an all-tie pool.
.refine_rows <- function(pool, index, n, evaluate) {
  stopifnot(length(index) > 0L)
  width <- max(1, floor(2^17 / n))
  chunks <- lapply(seq.int(1, length(index), by = width), function(start) {
    ids <- index[start:min(length(index), start + width - 1)]
    evaluate(.candidate_rows(pool, ids), ids)
  })
  do.call(c, chunks)
}

# GMP exports a rational toward zero. Compare the exact residual with
# half the spacing to the next binary64 number, including at subnormals.
.as_double <- function(x) {
  out <- as.numeric(x)
  ok <- is.finite(out)
  if (any(ok)) {
    z <- abs(out[ok])
    exponent <- pmin(1023, pmax(-1022, floor(log2(z))))
    # log2 can round a predecessor up to the next exponent.
    exponent <- exponent - (exponent > -1022 & z < 2^exponent)
    spacing <- 2^(exponent - 52)
    residual <- 2 * (abs(x[ok]) - gmp::as.bigq(z))
    unit <- gmp::as.bigq(spacing)
    up <- residual > unit | (residual == unit & (z / spacing) %% 2 == 1)
    z[up] <- z[up] + spacing[up]
    out[ok] <- ifelse(x[ok] < 0, -z, z)
  }
  out
}

# Evaluate 1 + floor(length * probability / divisor) on the exact
# binary64 input. Multiplying in double can round up to the next rank.
.probability_rank <- function(size, probability, divisor = 1) {
  q <- gmp::as.bigq(probability) * size / divisor
  1 + as.numeric(gmp::numerator(q) %/% gmp::denominator(q))
}

# If every true value lies in [lo, hi], its kth order statistic is between
# the kth order statistics of those two vectors. Only overlapping rows
# can affect the answer. Nonfinite estimates never certify a comparison.
.rank_window <- function(x, error, k) {
  stopifnot(k >= 1, k <= length(x))
  lo <- x - error
  hi <- x + error
  bad <- !is.finite(x) | !is.finite(error)
  lo[bad] <- -Inf
  hi[bad] <- Inf
  left <- sort.int(lo, partial = k)[k]
  right <- sort.int(hi, partial = k)[k]
  below <- hi < left
  list(below = below, index = which(!below & lo <= right), k = k - sum(below))
}

# Three-way selection uses exact bigq comparisons, even when distinct
# fractions have the same double representation. Keep repeated rows.
.rational_kth <- function(x, k) {
  stopifnot(k >= 1, k <= length(x))
  repeat {
    pivot <- x[ceiling(length(x) / 2)]
    smaller <- x < pivot
    count <- sum(smaller)
    if (count >= k) {
      x <- x[smaller]
    } else {
      through <- count + sum(x == pivot)
      if (k <= through) return(pivot)
      x <- x[x > pivot]
      k <- k - through
    }
  }
}

# Recover the integer counts on the host only beyond the range in which
# every partial sum of nonnegative binary32 indicators is exact.
.exact_counts <- function(G, pool, obsW) {
  if (length(obsW) > 2^24) {
    for (i in seq_len(nrow(G))) {
      w <- .candidate_rows(pool, i)
      G[i, 2:3] <- c(sum(w[1L, obsW == 1]), sum(w))
    }
  }
  G
}

# The denominator is supplied explicitly. The accelerated warning path
# keeps observed group sizes, while base R uses each candidate's counts.
.contrast_q <- function(treated, total, n, n1) {
  (n * treated - n1 * total) / (gmp::as.bigq(n1) * (n - n1))
}

.inference_data <- function(G, pool, obsW, obsY, n1, scale = 1, device = FALSE) {
  n <- length(obsY)
  t <- sum(obsW)
  y <- gmp::as.bigq(as.numeric(obsY))
  total <- sum(y)
  theta <- .contrast_q(sum(y[obsW == 1]), total, n, t)
  fi <- .fi_components(G, obsY, obsW, n - n1, n1)
  # For n*u < 1/2, gamma_n <= 2*n*u for any reduction tree. Allow
  # input rounding, flushed subnormals and host centering/reconstruction.
  # Otherwise the screen cannot rule out any row.
  u <- if (device) 2^-24 else 2^-53
  tiny <- if (device) 2^-126 else 2^-1022
  budget <- 8 * n * (u * sum(abs(obsY - mean(obsY))) + scale * tiny +
                      .Machine$double.eps * max(abs(obsY)))
  if (!is.finite(budget) || n * u >= 0.5) budget <- Inf
  error <- budget * (1 / n1 + 1 / (n - n1))
  list(pool = pool, n = n, t = t, n1 = n1, y = y, total = total,
       theta = theta, fi = fi, overlap = G[, 2L], error = error)
}

.exact_rows <- function(data, index, crossings = FALSE) {
  .refine_rows(data$pool, index, data$n, function(W, ids) {
    n1 <- if (length(data$n1) == 1L) data$n1 else data$n1[ids]
    treated <- gmp::`%*%`(gmp::as.bigq(W), data$y)[]
    a <- .contrast_q(treated, data$total, data$n, n1)
    if (!crossings) return(a)
    m <- data$overlap[ids]
    slope <- .fi_slope(data$fi$r[ids], m, data$t, gmp::as.bigq(data$n - n1), gmp::as.bigq(n1))
    .crossing(a, slope, data$theta)
  })
}

.tail_hits <- function(a, tau_obs) abs(a) >= abs(tau_obs)

.inference_p <- function(data) {
  a <- data$fi$a
  theta <- .as_double(data$theta)
  hits <- .tail_hits(a, theta)
  gap <- abs(abs(a) - abs(theta))
  bound <- data$error + 8 * .Machine$double.eps * abs(theta)
  near <- which(!is.finite(gap) | !is.finite(bound) | gap <= bound)
  if (length(near)) hits[near] <- .tail_hits(.exact_rows(data, near), data$theta)
  mean(hits)
}

.base_inference <- function(obsW, obsY, allW) {
  allW <- as.matrix(allW)
  n <- length(obsW)
  if (n != length(obsY) || ncol(allW) != n || nrow(allW) == 0 ||
      !all(obsW %in% 0:1) || !all(0:1 %in% obsW) || !all(allW %in% 0:1) ||
      !is.numeric(obsY) || any(!is.finite(obsY))) {
    stop("Expected finite outcomes and compatible binary assignments with both groups.",
         call. = FALSE)
  }
  counts <- rowSums(allW)
  if (any(counts == 0 | counts == n)) {
    stop("Each base-R candidate must have treated and control units.", call. = FALSE)
  }
  G <- cbind(allW %*% (obsY - mean(obsY)), allW %*% obsW, counts)
  .inference_data(G, allW, obsW, obsY, counts)
}

# Both terms count switches and are nonnegative. No cancellation near zero.
.fi_slope <- function(r, m, treated, n0, n1) (r - m) / n1 + (treated - m) / n0

.crossing <- function(a, slope, tau_obs) (tau_obs - a) / slope

.fiducial <- function(data, alpha, tau_obs = NULL) {
  if (!is.numeric(alpha) || length(alpha) != 1L || !is.finite(alpha) ||
      alpha <= 0 || alpha >= 1) {
    stop("'alpha' must be a finite number strictly between 0 and 1.", call. = FALSE)
  }
  observed <- data$theta
  if (!is.null(tau_obs)) {
    if (length(tau_obs) != 1L || !is.numeric(tau_obs) || !is.finite(tau_obs))
      stop("'tau_obs' must be a finite number.", call. = FALSE)
    if (tau_obs != .as_double(observed)) data$theta <- gmp::as.bigq(tau_obs)
  }

  # Require both inclusive counts to be strictly greater than M*alpha/2.
  slope <- data$fi$slope
  M <- length(slope)
  k <- .probability_rank(M, alpha, 2)
  moving <- which(slope > 0)
  fixed <- M - length(moving)
  # For binary rows slope = 0 iff w equals obsW. A caller-supplied
  # reference can make these constant rows count in only one tail.
  low <- k - fixed * (observed >= data$theta)
  high <- k - fixed * (observed <= data$theta)
  if (max(low, high) > length(moving)) return(c(NA_real_, NA_real_))
  if (max(low, high) <= 0) return(c(-Inf, Inf))

  theta <- .as_double(data$theta)
  a <- data$fi$a[moving]
  s <- slope[moving]
  x <- .crossing(a, s, theta)
  err <- if (length(data$error) == 1L) data$error else data$error[moving]
  radius <- (err + 16 * .Machine$double.eps * (abs(theta) + abs(a)) +
             4 * .Machine$double.xmin) / s
  endpoint <- function(rank) {
    window <- .rank_window(x, radius, rank)
    fractions <- .exact_rows(data, moving[window$index], crossings = TRUE)
    .rational_kth(fractions, window$k)
  }
  lower <- if (low > 0) endpoint(low)
  upper <- if (high > 0) endpoint(length(moving) - high + 1)
  if (low > 0 && high > 0 && lower > upper) return(c(NA_real_, NA_real_))
  c(if (low > 0) .as_double(lower) else -Inf,
    if (high > 0) .as_double(upper) else Inf)
}
