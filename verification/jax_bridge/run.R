# Run from verification/. All closures come from this checkout, including
# functions created dynamically by initialize_jax and .mc_scorers.
library(reticulate)
options(error = function() {print(py_last_error()); quit(status = 1)})
python <- Sys.getenv("RETICULATE_PYTHON")
stopifnot(nzchar(python))
use_python(python, required = TRUE)
for (file in c("HelperFxns", "Refinement", "ExactBalance", "BaseRFxns", "InitializeJAX", "RandomizationTest", "S3Constructors",
               "GenerateRandomizations_Exact", "GenerateRandomizations_MonteCarlo", "Dist")) {
  source(file.path("../fastrerandomize/R", paste0("FRR_", file, ".R")))
}
# use_condaenv accepts an absolute interpreter path. It warns for virtualenvs.
withCallingHandlers(initialize_jax(conda_env = python), warning = function(w) {
  if (startsWith(conditionMessage(w), "path supplied to use_condaenv() is not a conda python"))
    invokeRestart("muffleWarning")
})
stopifnot(identical(normalizePath(py_config()$python), normalizePath(python)))
kernels <- mget(c(
  "WhitenedT2Jit", "CandidateMoments", "W_VectorizedFastDiffInMeans", "IsBinary",
  "InvalidRows", "InsertOnesVectorized", "MCRegenerate", "SortBalance", "CounterKeysJit",
  "PairwiseSqEuclidGemm", "PairwiseSqEuclidean", "PairwiseEuclidean",
  "PairwiseManhattan", "PairwiseChebyshev", "PairwiseCosine",
  "PairwiseMinkowski", "PairwiseWeightedMinkowski",
  "PairwiseMahalanobisFull", "PairwiseMahalanobisDiag"
), envir = fastrr_env)
kernels$CounterScore <- fastrr_env$MCScorers$batch
kernels$BatchScore <- fastrr_env$MCScorers$batch_from_keys
kernels$FusedScore <- fastrr_env$MCScorers$all
py$kernels <- kernels
source("jax_bridge/capture.R")

# Detect changes around the extracted subexpressions, including preprocessing,
# the branches that select a kernel, and the exact rational fallback.
host <- mget(c(".prepare_X", ".balance_design", ".psd_inv_sqrt", ".psd_factor",
               "initialize_jax", ".mc_scorers", ".fi_components", ".fi_slope",
               ".inference_data", ".inference_p", ".exact_rows", ".exact_counts",
               ".candidate_rows", ".refine_rows", ".rank_window", ".rational_kth",
               ".probability_rank",
               ".contrast_q", ".tail_hits", ".as_double", ".crossing", ".fiducial",
               ".exact_selection", ".balance_radius", ".balance_q",
               "diff_in_means_R", "compute_diff_at_tau_for_oneW_R",
               ".base_inference", "randomization_test_R", "find_fiducial_interval_R",
               "generate_randomizations_exact", "generate_randomizations_mc",
               "randomization_test", "fast_distance"))
py$host_code <- lapply(host, function(f) {
  paste(deparse(f, width.cutoff = 500L, control = "keepInteger"), collapse = "\n")
})

# Transport the R syntax of the host-side reconstruction. Fail on unknown
# indexing or assignments rather than evaluating a second implementation.
syntax_tree <- function(x) {
  if (is.name(x)) return(as.character(x))
  if (is.numeric(x) && length(x) == 1L) return(as.character(x))
  stopifnot(is.call(x))
  if (identical(x, quote(gmp::as.bigq(n1)))) return("n1")
  op <- as.character(x[[1]])
  if (op == "[") {
    stopifnot(length(x) == 4L, identical(x[[2]], quote(G)),
              identical(x[[3]], quote(expr = )), x[[4]] %in% 1:3)
    return(paste0("G", x[[4]]))
  }
  list(op = op, args = lapply(as.list(x)[-1L], syntax_tree))
}

steps <- as.list(body(.fi_components))[-1L]
answer <- steps[[length(steps)]]
stopifnot(identical(answer[[1]], quote(list)), identical(names(answer)[-1L], c("a", "slope", "r")))
bindings <- lapply(steps[-length(steps)], function(expr) {
  stopifnot(identical(expr[[1]], quote(`<-`)), is.name(expr[[2]]))
  list(as.character(expr[[2]]), syntax_tree(expr[[3]]))
})
py$bindings <- bindings
py$components <- lapply(unname(as.list(answer)[-1L]), syntax_tree)

# Lift the comparison used by both the screened and the rational rows.
# Its aggregation is the final expression of the production p-value helper.
stopifnot(identical(tail(as.list(body(.inference_p)), 1)[[1]], quote(mean(hits))))
py$slope <- syntax_tree(body(.fi_slope))
py$crossing <- syntax_tree(body(.crossing))
py$contrast <- syntax_tree(body(.contrast_q)[[2L]])
py$pvalue <- syntax_tree(substitute(mean(expr), list(expr = body(.tail_hits))))
py$write_files <- "--write" %in% commandArgs(trailingOnly = TRUE)
py_run_file("jax_bridge/export.py", prepend_path = TRUE)
