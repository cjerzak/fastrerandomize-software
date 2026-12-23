#' Generate randomizations for a rerandomization-based experimental design
#'
#' This function generates randomizations for experimental design using either exact enumeration
#' or Monte Carlo sampling methods. It provides a unified interface to both approaches while
#' handling memory and computational constraints appropriately.
#'
#' @param n_units An integer specifying the total number of experimental units.
#' @param n_treated An integer specifying the number of units to be assigned to treatment.
#' @param X A numeric matrix of covariates used for balance checking. For exact
#'   enumeration, \code{NULL} returns every assignment without balance filtering;
#'   Monte Carlo sampling requires a matrix.
#' @param randomization_accept_prob A numeric value between 0 and 1 specifying the probability threshold for accepting randomizations based on balance.
#' @param threshold_func A 'JAX' function that computes a balance measure for each randomization (see \code{\link{generate_randomizations_mc}} for its signature). Default (\code{NULL}) uses Hotelling's T-squared statistic.
#' @param max_draws An integer specifying the maximum number of randomizations to draw in Monte Carlo sampling.
#' @param batch_size An integer specifying batch size for Monte Carlo processing, or \code{NULL} (default) to size batches automatically. Results do not depend on the batch size.
#' @param randomization_type A string specifying the type of randomization: either \code{"exact"} or \code{"monte_carlo"}.
#' @param approximate_inv A logical value indicating whether to use an approximate inverse 
#'   (diagonal of the covariance matrix) instead of the full matrix inverse when computing 
#'   balance metrics. This can speed up computations for high-dimensional covariates.
#'   Default is `TRUE`.
#' @param file Optional path for a CSV containing assignment columns \code{W1},
#'   \code{W2}, ..., and an optional final \code{balance} column. When supplied,
#'   the CSV is written instead of returning the in-memory S3 object.
#' @param return_type A string specifying the format of the returned randomizations and balance 
#'   measures. Allowed values are \code{"R"} for base R objects (e.g., \code{matrix}, \code{numeric}) 
#'   or \code{"jax"} for 'JAX' arrays. Default is \code{"R"}.
#' @param verbose A logical value indicating whether to print progress information. Default is \code{TRUE}. 
#' @param conda_env A character string specifying the name of the conda environment to use 
#'   via \code{reticulate}. Default is \code{"fastrerandomize_env"}.
#' @param conda_env_required A logical indicating whether the specified conda environment 
#'   must be strictly used. If \code{TRUE}, an error is thrown if the environment is not found. 
#'   Default is \code{TRUE}.
#' @param seed Optional whole-number seed for Monte Carlo sampling. If \code{NULL},
#'   a seed is drawn from R's full positive integer range. Ignored for exact
#'   enumeration. Default is \code{NULL}.
#'
#' @details
#' The function supports two methods of generating randomizations:
#' 1. Exact enumeration generates the entire pool. The default score filter
#'    includes all ties at the type-7 quantile, so its size can exceed the
#'    nominal acceptance fraction.
#' 2. Monte Carlo sampling retains a fixed number of draws in stable score order.
#'
#' For large problems (e.g., X with >20 rows), Monte Carlo sampling is recommended.
#'
#' @return When \code{file = NULL}, returns an S3 object with slots: \itemize{
#'   \item `randomizations` An array where each row represents one accepted treatment assignment.
#'   \item `balance` A numeric vector containing the corresponding balance measures, or \code{NULL} when balance filtering is not performed.
#'   \item `fastrr_env` The fastrerandomize environment. 
#'   \item `call` The matched function call.
#' } When \code{file} is supplied, invisibly returns the normalized CSV path.
#'
#' @examples
#' 
#' \dontrun{
#' # Generate synthetic data 
#' X <- matrix(rnorm(20*5), 20, 5)
#' 
#' # Generate randomizations using exact enumeration
#' RandomizationSet_Exact <- generate_randomizations(
#'                n_units = nrow(X), 
#'                n_treated = round(nrow(X)/2), 
#'                X = X, 
#'                randomization_accept_prob=0.1,
#'                randomization_type="exact")
#'
#' # Generate randomizations using Monte Carlo sampling
#' RandomizationSet_MC <- generate_randomizations(
#'                n_units = nrow(X), 
#'                n_treated = round(nrow(X)/2), 
#'                X = X,
#'                randomization_accept_prob = 0.1,
#'                randomization_type = "monte_carlo",
#'                max_draws = 100000,
#'                batch_size = 1000)
#'  }
#'
#' @seealso
#' \code{\link{generate_randomizations_exact}} for the exact enumeration method.
#' \code{\link{generate_randomizations_mc}} for the Monte Carlo sampling method.
#'
#' @export
#' @md
generate_randomizations <- function(n_units, 
                                   n_treated, 
                                   X = NULL, 
                                   randomization_accept_prob, 
                                   threshold_func = NULL, 
                                   max_draws = 10^6, 
                                   batch_size = NULL, 
                                   randomization_type = "monte_carlo", 
                                   approximate_inv = TRUE, 
                                   file = NULL, 
                                   return_type = "R", 
                                   verbose = TRUE,
                                   conda_env = "fastrerandomize_env", 
                                   conda_env_required = TRUE,
                                   seed = NULL
                                   ){
  if (is.null(.ensure_backend(conda_env, conda_env_required))) { return() }
  
  if (randomization_type == "exact"){
        if (verbose){ message("Using exact randomization") }
        candidate_randomizations <- fastrerandomize::generate_randomizations_exact(
                                                n_units = n_units,
                                                n_treated = n_treated,
                                                X = X,
                                                randomization_accept_prob = randomization_accept_prob,
                                                approximate_inv = approximate_inv,
                                                threshold_func = threshold_func,
                                                verbose = verbose,
                                                conda_env = conda_env,
                                                conda_env_required = conda_env_required)
    } else if (randomization_type == "monte_carlo"){
        if (verbose){
            message("Using monte carlo randomization")
        }
        candidate_randomizations <- fastrerandomize::generate_randomizations_mc(
                                                                    n_units = n_units,
                                                                    n_treated = n_treated,
                                                                    X = X,
                                                                    randomization_accept_prob = randomization_accept_prob,
                                                                    threshold_func = threshold_func,
                                                                    max_draws = max_draws,
                                                                    batch_size = batch_size,
                                                                    approximate_inv = approximate_inv,
                                                                    conda_env = conda_env,
                                                                    conda_env_required = conda_env_required,
                                                                    seed = seed,
                                                                    verbose = verbose)
    } else {
        stop("Invalid randomization type")
    }
    
    if (is.null(file)) {
      # Wrap in S3 constructor
      return(
        fastrerandomize_class(
          randomizations = output2output(candidate_randomizations$candidate_randomizations, return_type),
          balance = output2output(candidate_randomizations$M_candidate_randomizations, return_type),
          fastrr_env = fastrr_env, 
          call = match.call()
        )
      )
    } else {
      assignments <- as.matrix(
        output2output(candidate_randomizations$candidate_randomizations, "R")
      )
      colnames(assignments) <- paste0("W", seq_len(ncol(assignments)))
      file_data <- as.data.frame(assignments, check.names = FALSE)

      balance <- output2output(candidate_randomizations$M_candidate_randomizations, "R")
      if (!is.null(balance)) {
        balance <- as.numeric(balance)
        if (length(balance) != nrow(file_data)) {
          stop("Balance measures do not align with the generated randomizations.",
               call. = FALSE)
        }
        file_data$balance <- balance
      }

      utils::write.csv(file_data, file = file, row.names = FALSE)
      return(invisible(normalizePath(file, mustWork = TRUE)))
    }
      
}
