#!/usr/bin/env Rscript
# Sequential random walk for Table 7 and Figure 9, adapted from long_period_analysis.R.
args <- commandArgs(TRUE)
stopifnot(all(args == "--smoke"))
smoke <- "--smoke" %in% args
out <- file.path("experiments/05_long_period_rolling", if (smoke) ".smoke" else "outputs")
source("src/R/kunsch_sigrist/common.R")
source("src/R/kunsch_sigrist/swiss_windows.R")
cases <- read.csv("data/raw/COVID19Cases_geoRegion_July14.csv")
ch <- subset(cases, geoRegion == "CH")
start <- as.Date("2020-08-31")
stopifnot(all(as.Date(ch$datum[190:497]) == start + 0:307))
K.w <- 12L
K.m <- 28L
t.0 <- 42L
tau <- 0.025
w <- f.infect()$w
m.0 <- f.delay.const()$m.0
M_seq <- f.detect.const(m.0, t.0, K.w)
data <- get_D_mu.0(ch$entries, 190, 497, K.w, K.m)
D <- if (smoke) data$D[1:44] else data$D
burn.in <- if (smoke) 2L else 1000L
n.s <- if (smoke) 4L else 20000L
set.seed(12)
init <- initial_trajectory(D[1:t.0], w, M_seq, data$mu.0)
fit <- fit_window(
  save.every = 1, burn.in = burn.in, n.s = n.s, boost.I = 10, seed = 12,
  D = D[1:t.0], I = init$I, B = init$B, A.1 = init$A.1, L = init$L, w = w, M = M_seq,
  m.plus = rep(0, K.w + K.m + length(D) - 1), mu.0 = data$mu.0, tau = tau, em.iter = 1, trace = FALSE
)
seqfit <- f.MCMC.seq(
  D = D, I = fit$I, B = fit$B, A.1 = fit$A.1, L = fit$L, M = M_seq,
  r.1 = drop(f.detect.cond(m.0, 1)), w = w, tau = tau, em.iter = 1,
  trace = FALSE, trace_outer = TRUE, q_low = .025, q_up = .975,
  burn.in = burn.in, boost.I = 10
)
# Select the 21-day lag for interior times and the nearest window at each end.
trajectory <- function(target) {
  pre <- if (target == "I") K.m else 0L
  pos <- seq_len(length(D) - 1 + pre)
  window <- pmin(length(D) - t.0 + 1L, pmax(1L, pos - (t.0 - 21L + pre) + 1L))
  q <- do.call(cbind, lapply(paste0("q", 1:3, ".", target), function(k) seqfit[[k]][cbind(pos, window)]))
  stopifnot(all(is.finite(q)))
  data.frame(ql = q[, 1], median = q[, 2], qu = q[, 3], Date = start - pre + pos - 1, tau = "tau=0.025", quantity = target)
}
dir.create(out, recursive = TRUE, showWarnings = FALSE)
write.csv(rbind(trajectory("R"), trajectory("I")), file.path(out, "mcmc_tau_quantiles.csv"), row.names = FALSE)
