#!/usr/bin/env Rscript
# At repository root: export R_LIBS_USER="$PWD/.cache/R-library"
# Then run Rscript --vanilla src/R/install_packages.R once per environment.
args <- commandArgs(TRUE)
stopifnot(all(args == "--check"))
if (!("--check" %in% args)) {
  lib <- file.path(getwd(), ".cache", "R-library")
  dir.create(lib, recursive = TRUE, showWarnings = FALSE)
  .libPaths(c(lib, .libPaths()))
  options(repos = c(CRAN = "https://cloud.r-project.org"))
  if (!requireNamespace("renv", quietly = TRUE)) install.packages("renv", lib = lib)
  renv::restore(lockfile = "renv.lock", library = lib, prompt = FALSE)
}
lock <- jsonlite::read_json("renv.lock")
for (pkg in names(lock$Packages)) {
  expected <- lock$Packages[[pkg]]$Version
  if (packageVersion(pkg) != package_version(expected)) stop(pkg, " differs from renv.lock")
}
if (as.character(getRversion()) != lock$R$Version) warning("Validated with R ", lock$R$Version)
cat("R dependency versions verified against renv.lock\n")
