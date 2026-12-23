# Run from verification/. All closures come from this checkout, including
# functions created dynamically by initialize_jax and .mc_scorers.
library(reticulate)
options(error = function() {print(py_last_error()); quit(status = 1)})
python <- Sys.getenv("RETICULATE_PYTHON")
stopifnot(nzchar(python))
use_python(python, required = TRUE)
for (file in c("HelperFxns", "InitializeJAX", "RandomizationTest", "S3Constructors",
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
  "InvalidRows", "InsertOnesVectorized", "MCRegenerate", "SortBalance",
  "PairwiseSqEuclidGemm", "PairwiseSqEuclidean", "PairwiseEuclidean",
  "PairwiseManhattan", "PairwiseChebyshev", "PairwiseCosine",
  "PairwiseMinkowski", "PairwiseWeightedMinkowski",
  "PairwiseMahalanobisFull", "PairwiseMahalanobisDiag"
), envir = fastrr_env)
kernels$CounterScore <- fastrr_env$MCScorers$batch
kernels$BatchScore <- fastrr_env$MCScorers$batch_from_keys
kernels$FusedScore <- fastrr_env$MCScorers$all
py$kernels <- kernels

# Detect changes around the extracted subexpressions, including preprocessing,
# the branches that select a kernel, and the double-precision tie recheck.
host <- mget(c(".prepare_X", ".balance_design", ".psd_inv_sqrt", ".psd_factor",
               ".fi_components", ".dim64", ".fi_search_gain", ".fi_accepted_range",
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

# Extract the actual affine evaluation and the two-sided tail comparison.
assigned <- function(expr, target) {
  if (!is.call(expr)) return(list())
  if (identical(expr[[1]], quote(`<-`)) && identical(expr[[2]], as.name(target)))
    return(list(expr[[3]]))
  unlist(lapply(as.list(expr)[-1L], function(arg) {
    if (!missing(arg)) assigned(arg, target)
  }), recursive = FALSE)
}
one_assignment <- function(target) {
  values <- assigned(body(randomization_test), target)
  stopifnot(length(values) == 1L)
  syntax_tree(values[[1]])
}
py$evaluate <- one_assignment("stat_vec_at_tau_pseudo")
py$pvalue <- one_assignment("p_value")
py$write_files <- "--write" %in% commandArgs(trailingOnly = TRUE)
py_run_file("jax_bridge/export.py", prepend_path = TRUE)
source("jax_bridge/test_host.R")
