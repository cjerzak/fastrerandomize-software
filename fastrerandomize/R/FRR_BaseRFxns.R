#' Compute Hotelling's T-squared statistic in base R
#'
#' This function provides a base R implementation of Hotelling's T-squared
#' balance measure, renamed with `_R` for clarity that it is the R-based
#' analog to the JAX version in fastrerandomize.
#'
#' @param X A numeric matrix of covariates (observations in rows).
#' @param W A 0/1 treatment assignment vector of the same length as nrow(X).
#'
#' @return A numeric scalar: Hotelling's T-squared statistic for that assignment.
#'
#' @importFrom stats cov qnorm quantile uniroot
#' @export
hotellingT2_R <- function(X, W) {
  # T^2 = (n0 * n1 / (n0 + n1)) * (xbar1 - xbar0)^T * S_inv * (xbar1 - xbar0)
  n <- length(W)
  n1 <- sum(W)
  n0 <- n - n1
  if (n1 == 0 || n0 == 0) return(NA_real_)  # invalid scenario
  
  xbar_treat <- colMeans(X[W == 1, , drop = FALSE])
  xbar_control <- colMeans(X[W == 0, , drop = FALSE])
  diff_vec <- (xbar_treat - xbar_control)
  
  # covariance (pooled) – we just use cov(X)
  S <- cov(X)
  Sinv <- tryCatch(solve(S), error = function(e) NULL)
  if (is.null(Sinv)) {
    # fallback: diagonal approximation if solve fails
    Sinv <- diag(1 / diag(S), ncol(S))
  }
  
  out <- (n0 * n1 / (n0 + n1)) * c(t(diff_vec) %*% Sinv %*% diff_vec)
  out
}


#' Generate randomizations in base R, filtering by Hotelling's T^2 acceptance
#'
#' Base R function to either do exact enumeration or Monte Carlo random permutations,
#' then keep the fraction whose T^2 is below the acceptance cutoff.
#'
#' @param n_units Integer, total number of units.
#' @param n_treated Integer, number of units to be assigned to treatment.
#' @param X Covariate matrix (n_units x p).
#' @param accept_prob Numeric in [0, 1]: keep the fraction of randomizations 
#'   that have the lowest T^2 up to this quantile.
#' @param random_type Either "exact" or "monte_carlo".
#' @param max_draws If `random_type="monte_carlo"`, how many permutations to sample.
#' @param batch_size If `random_type="monte_carlo"`, how many permutations to handle per chunk.
#'
#' @return A list with:
#'   \itemize{
#'     \item \code{randomizations}: a matrix (rows = accepted assignments).
#'     \item \code{balance}: numeric vector of T^2 values for each accepted assignment.
#'   }
#'
#' @export
generate_randomizations_R <- function(n_units, n_treated, X, accept_prob, random_type,
                                            max_draws, batch_size) {
  
  # Safety checks for exact enumeration size
  if (random_type == "exact") {
    n_comb_total <- choose(n_units, n_treated)
    .warn_if_large_exact(n_comb_total)
  }
  
  if (random_type == "exact") {
    # ---------- EXACT RANDOMIZATIONS ----------
    cidx <- combn(n_units, n_treated)
    n_comb <- ncol(cidx)
    
    assignment_mat <- matrix(0, nrow = n_comb, ncol = n_units)
    for (i in seq_len(n_comb)) {
      assignment_mat[i, cidx[, i]] <- 1
    }
    # Compute T^2 for each row
    T2vals <- apply(assignment_mat, 1, function(w) hotellingT2_R(X, w))
    # Drop NA
    keep_idx <- which(!is.na(T2vals))
    assignment_mat <- assignment_mat[keep_idx, , drop = FALSE]
    T2vals <- T2vals[keep_idx]
    
    # acceptance threshold (use <= to include values exactly at the quantile)
    cutoff <- quantile(T2vals, probs = accept_prob)
    keep_final <- (T2vals <= cutoff)
    assignment_mat_accepted <- assignment_mat[keep_final, , drop = FALSE]
    T2vals_accepted <- T2vals[keep_final]
    
  } else {
    # ---------- MONTE CARLO RANDOMIZATIONS ----------
    base_assign <- c(rep(1, n_treated), rep(0, n_units - n_treated))
    
    batch_count <- ceiling(max_draws / batch_size)
    all_assign <- list()
    all_T2 <- numeric(0)
    
    cur_draw <- 0
    for (b in seq_len(batch_count)) {
      ndraws_here <- min(batch_size, max_draws - cur_draw)
      cur_draw <- cur_draw + ndraws_here
      
      perms <- matrix(nrow = ndraws_here, ncol = n_units)
      for (j in seq_len(ndraws_here)) {
        perms[j, ] <- sample(base_assign)
      }
      T2vals_batch <- apply(perms, 1, function(w) hotellingT2_R(X, w))
      
      all_assign[[b]] <- perms
      all_T2 <- c(all_T2, T2vals_batch)
    }
    assignment_mat <- do.call(rbind, all_assign)
    
    keep_idx <- which(!is.na(all_T2))
    assignment_mat <- assignment_mat[keep_idx, , drop = FALSE]
    all_T2 <- all_T2[keep_idx]
    
    # acceptance threshold (use <= to include values exactly at the quantile)
    cutoff <- quantile(all_T2, probs = accept_prob)
    keep_final <- (all_T2 <= cutoff)
    assignment_mat_accepted <- assignment_mat[keep_final, , drop = FALSE]
    T2vals_accepted <- all_T2[keep_final]
  }
  
  list(randomizations = assignment_mat_accepted, balance = T2vals_accepted)
}


#' Simple difference in means in base R
#'
#' @param Y Numeric outcome vector.
#' @param W 0/1 treatment assignment vector.
#'
#' @return Scalar difference in means: mean(Y|W=1) - mean(Y|W=0).
#'
#' @export
diff_in_means_R <- function(Y, W) {
  n1 <- sum(W == 1)
  if (!n1 || n1 == length(W)) return(NaN)
  y <- gmp::as.bigq(as.numeric(Y))
  .as_double(.contrast_q(sum(y[W == 1]), sum(y), length(y), n1))
}


#' Compute potential outcome difference in means for a single assignment
#'   under a hypothesized tau in base R
#'
#' @param Wprime A 0/1 assignment vector for which to compute the diff in means.
#' @param obsY Observed outcome vector.
#' @param obsW Observed assignment vector.
#' @param tau The hypothesized true effect for the shift in outcomes under treatment.
#'
#' @return Scalar difference in means for the assignment Wprime.
#'
#' @export
compute_diff_at_tau_for_oneW_R <- function(Wprime, obsY, obsW, tau) {
  # Combine the two switches before multiplying, so the observed
  # assignment stays fixed even when the effect dwarfs the outcomes.
  n1 <- sum(Wprime == 1)
  if (!n1 || n1 == length(Wprime)) return(NaN)
  y <- gmp::as.bigq(as.numeric(obsY)) + gmp::as.bigq(tau) * (Wprime - obsW)
  .as_double(.contrast_q(sum(y[Wprime == 1]), sum(y), length(y), n1))
}


#' Deterministic fiducial interval in R
#'
#' @param obsW Observed assignment (0/1).
#' @param obsY Observed outcome.
#' @param allW Matrix of candidate random assignments (rows = assignments).
#' @param tau_obs Observed difference in means with obsW, obsY.
#' @param alpha Significance level (default 0.05).
#'
#' @return A numeric pair of inclusive endpoints, possibly infinite.
#'   Returns two missing values for an empty acceptance set.
#' @details Inverts the two inclusive tails by exact crossing ranks. Supply
#'   the value from \code{diff_in_means_R} to use the exact observed contrast.
#'   A different reference value is used as supplied.
#' @export
find_fiducial_interval_R <- function(obsW, obsY, allW, tau_obs, alpha = 0.05) {
  .fiducial(.base_inference(obsW, obsY, allW), alpha, tau_obs)
}

#' Base R randomization test: difference in means + optional fiducial interval
#'
#' @param obsW Observed assignment (0/1).
#' @param obsY Observed outcome vector.
#' @param allW Matrix of candidate random assignments (rows = assignments).
#' @param findFI Logical, whether to compute fiducial interval as well.
#' @param alpha Significance level (default 0.05).
#'
#' @details Each candidate must contain treatment and control units.
#'   Contrasts use each row's group sizes. Ambiguous comparisons use
#'   rational arithmetic. The interval is deterministic for a fixed pool.
#' @return A list with p_value, tau_obs, and FI, which is \code{NULL} unless
#'   \code{findFI=TRUE}.
#'
#' @export
randomization_test_R <- function(obsW, obsY, allW, findFI = FALSE, alpha = 0.05) {
  data <- .base_inference(obsW, obsY, allW)
  tau_obs <- .as_double(data$theta)
  pval <- .inference_p(data)
  FI <- NULL
  if (findFI) {
    FI <- .fiducial(data, alpha)
  }
  
  list(p_value = pval, tau_obs = tau_obs, FI = FI)
}
