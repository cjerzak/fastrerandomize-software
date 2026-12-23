#' Print timestamped messages with optional quieting
#'
#' This function prints messages prefixed with the current timestamp in a standardized format.
#' Messages can be suppressed using the quiet parameter.
#'
#' @param text A character string containing the message to be printed.
#' @param quiet A logical value indicating whether to suppress output. Default is \code{FALSE}. 
#'
#' @return No return value, called for side effect of printing with timestamp. 
#'
#' @examples
#' # Print a basic message with timestamp
#' print2("Processing started")
#'
#' # Suppress output
#' print2("This won't show", quiet = TRUE)
#'
#' # Use in a loop
#' for(i in 1:3) {
#'   print2(sprintf("Processing item %d", i))
#' }
#'
#' @details
#' The function prepends the current timestamp in "YYYY-MM-DD HH:MM:SS" format
#' to the provided message. 
#'
#' @seealso
#' \code{Sys.time} for the underlying timestamp functionality. 
#'
#' @export
#' @md
print2 <- function(text, 
                   quiet = FALSE){
  if(!quiet){
    print( sprintf("[%s] %s" ,format(Sys.time(), "%Y-%m-%d %H:%M:%S"),text) )
  }
}

#' Check if 'Python' and 'JAX' are available
#'
#' This function checks if 'Python' and 'JAX' can be accessed via `reticulate`. If not,
#' it returns `NULL` and prints a message suggesting to run `build_backend()`.
#'
#' @param conda_env A character string specifying the name of the conda environment. 
#'   Default is `"fastrerandomize_env"`.
#' @param conda The path to a conda executable, or `"auto"`. Default is `"auto"`.
#'
#' @return Returns `TRUE` (invisibly) if both 'Python' and 'JAX' are available; otherwise returns `NULL`.
#'
#' @examples
#' \dontrun{
#'   check_jax_availability()
#' }
#'
#' @export
check_jax_availability <- function(conda_env = "fastrerandomize_env",
                                   conda = "auto"){

  # Reuse a successful check: Python cannot switch environments once bound in
  # this session, and use_condaenv() shells out to conda (~1 s per call)
  if (identical(fastrr_env$jax_checked_env, conda_env) &&
      reticulate::py_available(initialize = FALSE)) {
    return(invisible(TRUE))
  }

  # Try to use the specified conda environment
  try_condaenv <- try(reticulate::use_condaenv(conda_env, 
                                               required = TRUE, 
                                               conda = conda), T)
  if("try-error" %in% class(try_condaenv)){
    message("conda environment is not available. Please install Python/conda and build the backend using ",
            "fastrerandomize::build_backend(conda_env = '", conda_env, "', conda = '", conda, "').")
    return(NULL)
  }
  
  # Check if Python is available
  if(!reticulate::py_available(initialize = TRUE)){
    message("Python is not available. Please install Python/conda and build the backend using ",
            "fastrerandomize::build_backend(conda_env = '", conda_env, "', conda = '", conda, "').")
    return(NULL)
  }
  .apply_conda_env_vars()

  # Check if 'JAX' is installed
  if(!reticulate::py_module_available("jax")){
    message("JAX is not installed. Please build the backend using ",
            "fastrerandomize::build_backend(conda_env = '", conda_env, "', conda = '", conda, "').")
    return(NULL)
  }
  
  # If we reach this point, both Python and JAX are accessible
  fastrr_env$jax_checked_env <- conda_env
  invisible(TRUE)
}

# reticulate does not apply variables set with `conda env config vars set` (as
# `conda activate` does), such as the ROCm settings from build_backend(). Set
# those not already in the environment; they must be in place before JAX
# initializes a backend.
.apply_conda_env_vars <- function() {
  tryCatch({
    state <- file.path(reticulate::import("sys")$prefix, "conda-meta", "state")
    if (file.exists(state)) {
      env_vars <- reticulate::import("json")$loads(
        paste(readLines(state, warn = FALSE), collapse = "\n"))$env_vars
      environ <- reticulate::import("os")$environ
      for (name in names(env_vars)) {
        environ$setdefault(name, as.character(env_vars[[name]]))
      }
    }
  }, error = function(e) NULL)
  invisible(NULL)
}

.ensure_backend <- function(conda_env, conda_env_required) {
  if (is.null(check_jax_availability(conda_env = conda_env))) { return(NULL) }
  if (!"WhitenedT2" %in% ls(envir = fastrr_env)) {
    initialize_jax(conda_env = conda_env, conda_env_required = conda_env_required)
  }
  invisible(TRUE)
}

.to_r <- function(x) {
  reticulate::py_to_r(fastrr_env$np$asarray(x))
}

# Validate covariates and drop exactly-constant columns, which carry no balance
# information (their Hotelling contribution is 0/0).
.prepare_X <- function(X, n_units) {
  X <- as.matrix(X)
  if (!is.numeric(X) || nrow(X) != n_units) {
    stop("'X' must be a numeric matrix with one row per unit.", call. = FALSE)
  }
  if (any(!is.finite(X))) {
    stop("'X' must contain only finite values.", call. = FALSE)
  }
  storage.mode(X) <- "double"
  constant <- apply(X, 2L, function(x) all(x == x[1L]))
  if (all(constant)) {
    warning("All covariates in 'X' are constant; every randomization has balance 0.",
            call. = FALSE)
    return(matrix(0, nrow(X), 1L))
  }
  if (any(constant)) {
    warning(sprintf("Dropping %d constant covariate column(s) from 'X'.", sum(constant)),
            call. = FALSE)
    X <- X[, !constant, drop = FALSE]
  }
  X
}

# L with L %*% t(L) equal to the (pseudo-)inverse of symmetric PSD S.
.psd_inv_sqrt <- function(S) {
  S <- (S + t(S)) / 2
  eig <- eigen(S, symmetric = TRUE)
  tol <- max(abs(eig$values)) * max(dim(S)) * .Machine$double.eps
  keep <- eig$values > tol
  if (!any(keep)) { return(matrix(0, nrow(S), 1L)) }
  eig$vectors[, keep, drop = FALSE] %*%
    diag(1 / sqrt(eig$values[keep]), nrow = sum(keep))
}

# Float64 host-side design for Hotelling's T^2: center X, then scale (diagonal
# approximation, population variance as jnp.var) or whiten (sample covariance as
# jnp.cov) so that T^2 is a plain squared norm of whitened mean differences.
# Centering removes the float32 cancellation between treated and control means.
.balance_design <- function(X, approximate_inv, need_full_inverse = TRUE) {
  Xc <- sweep(X, 2L, colMeans(X))
  var_pop <- colMeans(Xc^2)
  S_inv_approx <- ifelse(var_pop > 0, 1 / var_pop, 0)
  # Default diagonal scoring consumes only Xw. Custom thresholds still receive
  # both inverse forms, even when approximate_inv is TRUE.
  if (approximate_inv && !need_full_inverse) {
    return(list(Xw = sweep(Xc, 2L, sqrt(S_inv_approx), "*"),
                S_inv = NULL, S_inv_approx = S_inv_approx))
  }
  S <- stats::cov(X)
  L <- .psd_inv_sqrt(S)
  Xw <- if (approximate_inv) sweep(Xc, 2L, sqrt(S_inv_approx), "*") else Xc %*% L
  list(Xw = Xw, S_inv = L %*% t(L), S_inv_approx = S_inv_approx)
}

.is_default_threshold <- function(threshold_func) {
  if (is.null(threshold_func)) { return(TRUE) }
  default <- fastrr_env$VectorizedFastHotel2T2
  inherits(threshold_func, "python.builtin.object") && !is.null(default) &&
    identical(reticulate::py_id(threshold_func), reticulate::py_id(default))
}

# Draws per batch. Results do not depend on it (keys are derived per draw
# index), so NULL picks a power of two filling roughly 2^22 assignment entries.
.resolve_batch_size <- function(batch_size, n_units, max_draws) {
  if (is.null(batch_size)) {
    batch_size <- 2^floor(log2(max(1, 2^22 / n_units)))
    batch_size <- min(max(batch_size, 1024), 65536)
  }
  as.integer(min(batch_size, max_draws))
}

.backend_device <- function() {
  tryCatch(reticulate::py_str(fastrr_env$jax$devices()[[1]]),
           error = function(e) "unknown device")
}

.assert_valid_rows <- function(n_bad, n_treated) {
  n_bad <- as.numeric(n_bad)
  if (n_bad > 0) {
    stop(sprintf(paste0(
      "The JAX backend (%s) produced %s assignment(s) without exactly %d treated units. ",
      "This is a backend bug; please report it and use JAX_PLATFORMS=cpu meanwhile."),
      .backend_device(), format(n_bad), n_treated),
      call. = FALSE)
  }
  invisible(TRUE)
}

# Accepted draws are regenerated from their keys; a different balance score
# means the backend returned a different permutation for the same key.
.assert_reproducible <- function(n_mismatch, n_total) {
  if (n_mismatch > 0) {
    stop(sprintf(paste0(
      "The JAX backend (%s) returned different assignments for the same random key ",
      "in %s of %d accepted draws (nondeterministic sort). Results on this device are ",
      "unreliable; please report it and use JAX_PLATFORMS=cpu meanwhile."),
      .backend_device(), format(n_mismatch), n_total),
      call. = FALSE)
  }
  invisible(TRUE)
}

# Float64 difference in means, using means when the counts match so that an
# assignment and its complement give exactly negated values.
.dim64 <- function(Y, w, n0, n1) {
  if (sum(w == 1) == n1 && sum(w == 0) == n0) {
    return(mean(Y[w == 1]) - mean(Y[w == 0]))
  }
  sum(Y[w == 1]) / n1 - sum(Y[w == 0]) / n0
}

# Closed form of the fiducial-search statistic. For binary w, the difference in
# means of Y0 + w * tau (Y0 = Y - obsW * tau) is a_w + tau * (c_w - b_w) with
# a_w = D(Y, w), b_w = D(obsW, w), c_w = sum(w) / n1. G holds the per-row sums
# w . (Y - mean(Y)), w . obsW, and sum(w).
.fi_components <- function(G, Y, obsW, n0, n1) {
  r <- round(G[, 3L])
  m <- round(G[, 2L])
  s <- G[, 1L]
  center <- mean(Y)
  # Work with centered totals throughout. The offset cancels for fixed-size
  # assignments. Reconstructing the raw totals first loses small contrasts.
  offset <- center * (r / n1 - (length(Y) - r) / n0)
  list(
    a = s / n1 - (sum(Y - center) - s) / n0 + offset,
    slope = r / n1 - (m / n1 - (sum(obsW) - m) / n0),
    r = r
  )
}

.is_metal_backend <- function(device_string = NULL) {
  if (is.null(device_string)) {
    device_string <- reticulate::py_str(fastrr_env$jax$devices()[[1]])
  }

  isTRUE(grepl("METAL", toupper(as.character(device_string)), fixed = TRUE))
}

.warn_if_large_exact <- function(n_combinations, threshold = 1e6) {
  if (is.finite(n_combinations) && n_combinations <= threshold) {
    return(invisible(FALSE))
  }

  warning(
    sprintf(
      paste0(
        "Exact randomization is requested, but that is %s combinations. ",
        "This may be infeasible in terms of memory/time. Consider Monte Carlo instead."
      ),
      format(n_combinations, big.mark = ",", scientific = FALSE)
    ),
    immediate. = TRUE
  )
  invisible(TRUE)
}

.fi_initial_bounds <- function(tau_obs) {
  tau_obs <- as.numeric(tau_obs)[1]
  bound_range <- max(3 * abs(tau_obs), 1)
  c(tau_obs - bound_range, tau_obs + bound_range)
}

.fi_step_multiplier <- function(c_initial) {
  if (length(c_initial) != 1L || !is.numeric(c_initial) ||
      !is.finite(c_initial) || c_initial <= 0) {
    stop("'c_initial' must be a finite positive number.", call. = FALSE)
  }
  as.numeric(c_initial) / 2
}

.fi_search_gain <- function(alpha) {
  # z * dnorm(z) is maximized at z = 1 on the positive half-line.
  # Use that minimum gain once the quantile falls below 1 to avoid a
  # singularity at alpha = 0.5 and a reversed search above it.
  z <- max(1, stats::qnorm(alpha, lower.tail = FALSE))
  2 / (z * stats::dnorm(z))
}

.fi_search_grid <- function(bounds, tau_obs, length.out = 100L) {
  bounds <- sort(as.numeric(bounds))
  fi_range <- abs(diff(bounds))
  expansion <- max(fi_range * 0.5, abs(as.numeric(tau_obs)[1]) * 0.5, 1)
  seq(bounds[1] - expansion, bounds[2] + expansion, length.out = length.out)
}

.fi_accepted_range <- function(tau_seq, tail_probabilities, alpha) {
  accepted <- is.finite(tail_probabilities) & tail_probabilities > alpha / 2
  if (!any(accepted)) {
    return(c(NA_real_, NA_real_))
  }
  range(tau_seq[accepted])
}

.resolve_jax_seed <- function(seed = NULL) {
  if (is.null(seed)) {
    return(sample.int(.Machine$integer.max, size = 1L))
  }

  if (length(seed) != 1L || !is.numeric(seed) || !is.finite(seed) ||
      seed < 0 || seed > .Machine$integer.max || seed != floor(seed)) {
    stop(
      sprintf("'seed' must be a whole number between 0 and %s.", .Machine$integer.max),
      call. = FALSE
    )
  }
  as.integer(seed)
}

output2output <- function(x, return_type = "R"){
  if (is.null(x)) { return(NULL) }
  if(return_type == "R"){ return( fastrr_env$np$array(x) )  }
  if(return_type == "jax"){ return( x ) }
}

.onUnload <- function(libpath) {
  # Clean up temp files
  temp_files <- list.files(tempdir(), pattern = "^fastrerandomize_tmp", full.names = TRUE)
  unlink(temp_files, recursive = TRUE)
}

fastrr_env <- new.env( parent = emptyenv() )
