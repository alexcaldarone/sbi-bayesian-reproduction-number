#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 2) {
  stop("Usage: run_epidemic_reference_mcmc.R <input_csv> <output_csv> [n_samples] [burn_in] [seed]")
}

input_csv <- args[[1]]
output_csv <- args[[2]]
n_samples <- ifelse(length(args) >= 3, as.integer(args[[3]]), 1000L)
burn_in <- ifelse(length(args) >= 4, as.integer(args[[4]]), 100L)
seed <- ifelse(length(args) >= 5, as.integer(args[[5]]), 17L)

cmd <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", cmd, value = TRUE)
script_path <- if (length(file_arg) > 0) sub("^--file=", "", file_arg[[1]]) else "scripts/run_epidemic_reference_mcmc.R"
root <- normalizePath(file.path(dirname(script_path), ".."), mustWork = FALSE)
third_party <- file.path(root, "third_party", "BayesianReproductionNumber-negativebinomial")
source(file.path(third_party, "functions_MCMC_R.R"))
source(file.path(third_party, "code_Huisman_et_al.R"))

dat <- read.csv(input_csv)
if (!("D" %in% names(dat))) stop("input_csv must contain column D")
D <- as.integer(round(dat$D))
T <- length(D)
K.w <- ifelse("K.w" %in% names(dat), dat$K.w[1], 12L)
K.m <- ifelse("K.m" %in% names(dat), dat$K.m[1], 28L)
tau <- ifelse("tau" %in% names(dat), dat$tau[1], 0.025)
p.nd <- ifelse("p_nd" %in% names(dat), dat$p_nd[1], 0.0)

w <- f.infect(mu = 4.8, sd = 2.3, K.w = K.w)$w
m.0 <- f.delay.const(mu.1 = 5.3, sd.1 = 3.2, mu.2 = 5.5, sd.2 = 3.8, K.m = K.m)$m.0
M <- f.detect.const(m.0, T, K.w)
mu.0 <- rep(max(1, mean(D[seq_len(min(7, T))])), K.w)
m.plus <- rep(p.nd, K.w + K.m + T - 1)
init_val <- get_initial_values(D = D, T = T, K.w = K.w, K.m = K.m, w = w, M = M, m.plus = m.plus, mu.0 = mu.0)

started <- proc.time()[["elapsed"]]
result <- f.MCMC(
  save.every = 1,
  burn.in = burn_in,
  n.s = n_samples,
  boost.I = 5,
  seed = seed,
  D = D,
  I = init_val$I,
  B = init_val$B,
  A.1 = init_val$A.1,
  L = init_val$L,
  w = w,
  M = M,
  m.plus = m.plus,
  mu.0 = mu.0,
  tau = tau,
  em.iter = 5,
  trace = FALSE,
  obs_model = "poisson"
)
runtime <- proc.time()[["elapsed"]] - started

ind_I <- (-K.m + 1):(T - 1)
qI <- apply(result$I.sim, 1, quantile, probs = c(0.05, 0.5, 0.95), na.rm = TRUE)
qR <- exp(apply(result$L.sim, 1, quantile, probs = c(0.05, 0.5, 0.95), na.rm = TRUE))

out <- data.frame(
  time = ind_I,
  I_q05 = qI[1, ind_I + K.m + K.w],
  I_q50 = qI[2, ind_I + K.m + K.w],
  I_q95 = qI[3, ind_I + K.m + K.w],
  R_q05 = qR[1, ],
  R_q50 = qR[2, ],
  R_q95 = qR[3, ],
  runtime_sec = runtime,
  acc_I = result$n.acc.I / max(1, n_samples + burn_in),
  acc_L = result$n.acc.L / max(1, n_samples + burn_in)
)
write.csv(out, output_csv, row.names = FALSE)
