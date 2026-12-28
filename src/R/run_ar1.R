#!/usr/bin/env Rscript
# Fixed-budget, resumable global Poisson/AR(1) inference. Run at repository root.
args <- commandArgs(TRUE)
if (!length(args) || length(args) %% 2) stop("supply --manifest PATH --output-dir PATH [--option VALUE ...]")
a <- setNames(as.list(args[seq(2, length(args), 2)]), args[seq(1, length(args), 2)])
allowed <- c("--manifest", "--output-dir", "--seed", "--boost-i", "--chains", "--cores", "--warmup", "--fixed-total", "--pooled-draws")
stopifnot(all(names(a) %in% allowed), !anyDuplicated(names(a)))
int_arg <- function(key, default) if (is.null(a[[key]])) default else as.integer(a[[key]])
manifest_path <- a[["--manifest"]]
out <- a[["--output-dir"]]
if (is.null(manifest_path) || is.null(out)) stop("--manifest and --output-dir required")

scripts <- c(
  "src/R/kunsch_sigrist/common.R",
  "src/R/kunsch_sigrist/ar1.R",
  "src/R/chains.R"
)
for (path in scripts) source(path)
if (!requireNamespace("posterior", quietly = TRUE)) stop("install the R packages in renv.lock")
manifest <- jsonlite::read_json(manifest_path, simplifyVector = TRUE)
stopifnot(manifest$schema_version == 1, manifest$target == "poisson_ar1_capped_v1")
read_input <- function(key) {
  file <- manifest$files[[key]]
  path <- file.path(dirname(manifest_path), file$path)
  if (!identical(unname(tools::md5sum(path)), file$md5)) stop("hash mismatch for ", key)
  as.numeric(read.csv(path)[[1]])
}
D <- read_input("detections")
w <- read_input("infectivity")
m <- read_input("delay")
mu <- read_input("mean")
stopifnot(
  all(is.finite(D)), all(D >= 0), all(D == floor(D)), length(D) == manifest$T,
  length(w) == manifest$k_w, length(m) == manifest$k_m, length(mu) == manifest$n_latent,
  length(mu) == length(D) + length(m) - 1, all(is.finite(mu)), all(w >= 0), all(m >= 0),
  abs(sum(w) - 1) < 1e-6, abs(sum(m) - 1) < 1e-6
)
config <- list(
  seed = int_arg("--seed", 20261129L), boost_I = int_arg("--boost-i", 1L),
  chains = int_arg("--chains", 4L), cores = int_arg("--cores", 4L),
  warmup = int_arg("--warmup", 2000L), fixed_total = int_arg("--fixed-total", 20000L),
  pooled_draws = int_arg("--pooled-draws", 2000L),
  rhat_threshold = 1.01, ess_threshold = 400,
  manifest_md5 = unname(tools::md5sum(manifest_path)), scripts_md5 = tools::md5sum(scripts)
)
config$max_retained <- config$fixed_total - config$warmup
stopifnot(
  config$chains >= 2, config$cores >= 1, config$cores <= 4, config$boost_I >= 1,
  config$pooled_draws > 0, config$warmup >= 0, config$max_retained >= 4
)
dir.create(out, recursive = TRUE, showWarnings = FALSE)
config_path <- file.path(out, "config.rds")
if (file.exists(config_path)) {
  previous <- readRDS(config_path)
  if (!identical(config, previous)) stop("refusing to reuse a fit with different inputs, code, or settings")
  exports <- c(
    "completed.flag", "metadata.json", "quantiles_all_retained.csv", "quantiles_pooled.csv",
    "posterior_L.csv.gz", "posterior_I.csv.gz", "chain_summary.csv", "chain_diagnostics.csv"
  )
  if (all(file.exists(file.path(out, exports)))) quit(status = 0)
} else {
  if (file.exists(file.path(out, "completed.flag"))) stop("unrecognized previous fit, choose an empty output directory")
  if (length(Sys.glob(file.path(out, "chain_*.rds")))) stop("chain files exist without config.rds")
  atomic_rds(config, config_path)
}
context <- list(
  D = D, w = w, M = f.detect.const(m, length(D), length(w)), mu0 = rep(manifest$lam0, length(w)),
  mu = mu, manifest = manifest, config = config, out = out
)
run_fixed_reference(context)
