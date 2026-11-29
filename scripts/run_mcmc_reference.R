#!/usr/bin/env Rscript

## Dataset-specific MCMC reference runner. One invocation fits one dataset with
## multiple chains, extends chains that miss convergence gates, and writes a
## compact, language-neutral posterior bundle.

parse_cli <- function(args) {
  out <- list()
  i <- 1
  while (i <= length(args)) {
    key <- args[[i]]
    if (!startsWith(key, "--")) stop(paste("unexpected argument", key))
    key <- gsub("-", "_", substring(key, 3), fixed=TRUE)
    if (i == length(args) || startsWith(args[[i + 1]], "--")) {
      out[[key]] <- "true"
      i <- i + 1
    } else {
      out[[key]] <- args[[i + 1]]
      i <- i + 2
    }
  }
  out
}

as_bool <- function(x, default=FALSE) {
  if (is.null(x) || is.na(x) || x == "") return(default)
  tolower(as.character(x)) %in% c("1", "true", "yes", "y")
}

value_or <- function(values, key, default=NULL) {
  value <- values[[key]]
  if (is.null(value) || length(value) == 0 || is.na(value) || value == "") default else value
}

args <- parse_cli(commandArgs(trailingOnly=TRUE))

script_arg <- grep("^--file=", commandArgs(trailingOnly=FALSE), value=TRUE)
script_path <- if (length(script_arg)) sub("^--file=", "", script_arg[[1]]) else "scripts/run_mcmc_reference.R"
repo_root <- normalizePath(value_or(args, "repo_root", file.path(dirname(script_path), "..")), mustWork=TRUE)
source(file.path(repo_root, "third_party", "BayesianReproductionNumber-negativebinomial", "functions_MCMC_R.R"))

manifest <- NULL
manifest_path <- value_or(args, "manifest")
if (!is.null(manifest_path)) {
  manifest <- jsonlite::read_json(manifest_path, simplifyVector=TRUE)
  if (manifest$schema_version != 1 || manifest$target != "poisson_ar1_capped_v1") stop("unsupported manifest")
  for (entry in manifest$files) {
    f <- file.path(dirname(manifest_path), entry$path)
    if (!file.exists(f) || unname(tools::md5sum(f)) != entry$md5) stop("input contract hash mismatch")
  }
  settings <- list(dataset_id=manifest$dataset_id, latent_prior="ar1",obs_model="poisson",
    phi=manifest$phi,innovation_sigma=manifest$innovation_sigma,lam0=manifest$lam0,
    lambda_cap=manifest$lambda_cap,k_w=manifest$k_w,k_m=manifest$k_m)
  for (key in names(settings)) {
    if (!is.null(args[[key]]) && as.character(args[[key]]) != as.character(settings[[key]])) {
      stop(paste("argument conflicts with frozen manifest:",key))
    }
    args[[key]] <- settings[[key]]
  }
  args$detections_path <- file.path(dirname(manifest_path),manifest$files$detections$path)
  args$mean_path <- file.path(dirname(manifest_path),manifest$files$mean$path)
}

detections_path <- value_or(args, "detections_path")
output_dir <- value_or(args, "output_dir")
if (is.null(detections_path) || is.null(output_dir)) {
  stop("--detections-path and --output-dir are required")
}
dir.create(output_dir, recursive=TRUE, showWarnings=FALSE)
complete_path <- file.path(output_dir, "completed.flag")
if (as_bool(value_or(args, "resume", "true"), TRUE) && file.exists(complete_path)) {
  cat("already complete:", output_dir, "\n")
  quit(status=0)
}

D <- as.numeric(read.csv(detections_path, check.names=FALSE)[[1]])
if (any(!is.finite(D)) || any(D < 0) || any(D != floor(D))) {
  stop("detections must already be finite nonnegative integers; preprocessing belongs in the input contract")
}
T <- length(D)
K.w <- as.integer(value_or(args, "k_w", 12))
K.m <- as.integer(value_or(args, "k_m", 28))
if (T <= K.m) stop("the detection series must be longer than K_m")

latent_prior <- value_or(args, "latent_prior", "ar1")
obs_model <- value_or(args, "obs_model", "poisson")
gamma <- as.numeric(value_or(args, "gamma", Inf))
phi <- as.numeric(value_or(args, "phi", 0.95))
innovation_sigma <- as.numeric(value_or(args, "innovation_sigma", 0.08))
sigma_rw <- as.numeric(value_or(args, "sigma_rw", 0.2562050461))
tau_rw <- as.numeric(value_or(args, "tau_rw", 0.0810191494))
lam0 <- as.numeric(value_or(args, "lam0", max(mean(head(D, min(7, T))), 1)))
lambda_cap <- as.numeric(value_or(args,"lambda_cap",if (obs_model == "poisson") 1e7 else Inf))
if (obs_model != "poisson" && is.finite(lambda_cap)) {
  stop("the capped reference target is implemented only for Poisson counts")
}
boost_I <- as.integer(value_or(args, "boost_i", 1))
em_iter <- as.integer(value_or(args, "em_iter", 1))
burn_in <- as.integer(value_or(args, "burn_in", 2000))
n_samples <- as.integer(value_or(args, "n_samples", 2000))
extension <- as.integer(value_or(args, "extension", 2000))
max_retained <- as.integer(value_or(args, "max_retained", 10000))
n_chains <- as.integer(value_or(args, "n_chains", 4))
n_pooled <- as.integer(value_or(args, "n_pooled", 1000))
cores <- as.integer(value_or(args, "cores", n_chains))
seed <- as.integer(value_or(args, "seed", 0))
rhat_threshold <- as.numeric(value_or(args, "rhat_threshold", 1.05))
ess_threshold <- as.numeric(value_or(args, "ess_threshold", 400))
update_I_method <- value_or(args, "update_i_method", "global")
block_size <- as.integer(value_or(args, "block_size", 10))
rw_sd_logI <- as.numeric(value_or(args, "rw_sd_logi", 0.15))

nL <- T + K.m - 1
if (latent_prior == "ar1") {
  mean_path <- value_or(args, "mean_path")
  if (is.null(mean_path)) {
    mu <- rep(0, nL)
  } else {
    mu <- as.numeric(read.csv(mean_path, check.names=FALSE)[[1]])
    if (length(mu) != nL) stop("mean path must have T + K_m - 1 entries")
  }
} else {
  mu <- rep(0, nL)
}

if (is.null(manifest)) {
  w <- f.infect(K.w=K.w)$w
  m <- f.delay.const(K.m=K.m)$m.0
} else {
  w <- as.numeric(read.csv(file.path(dirname(manifest_path),manifest$files$infectivity$path))[[1]])
  m <- as.numeric(read.csv(file.path(dirname(manifest_path),manifest$files$delay$path))[[1]])
  if (length(w) != K.w || length(m) != K.m || any(w < 0) || any(m < 0) ||
      any(!is.finite(c(w,m))) || abs(sum(m)-1) > 1e-12) stop("invalid exported kernels")
}
## For a fixed full observation window M contains unconditional detection
## probabilities.  f.detect.cond is reserved for the sequential MCMC routine,
## where the state is conditioned on not having been detected previously.
M <- f.detect.const(m, T, K.w)
m.plus <- rep(0, K.w + K.m + T - 1)
mu.0 <- rep(lam0, K.w)

initial_values <- function(chain_id) {
  set.seed(seed + 1009L * chain_id)
  init <- get_initial_values(D=D, T=T, K.w=K.w, K.m=K.m, w=w, M=M,
                             m.plus=m.plus, mu.0=mu.0, lambda_cap=lambda_cap)
  init$L <- init$L + rnorm(length(init$L), sd=0.02)
  init
}

run_segment <- function(state, chain_id, draws, warmup) {
  timing <- system.time({
    fit <- f.MCMC(
      save.every=1, burn.in=warmup, n.s=draws, boost.I=boost_I,
      seed=seed + 1009L * chain_id + state$segments * 104729L,
      D=D, I=state$I, B=state$B, A.1=state$A.1, L=state$L,
      w=w, M=M, m.plus=m.plus, mu.0=mu.0,
      sigma=sigma_rw, tau=tau_rw, em.iter=em_iter, trace=FALSE,
      obs_model=obs_model, gamma=gamma,
      latent_prior=latent_prior, phi=phi,
      innovation_sigma=innovation_sigma, mu=mu,
      update_I_method=update_I_method, block_size=block_size,
      rw_sd_logI=rw_sd_logI, lambda_cap=lambda_cap
    )
  })
  keep <- tail(seq_len(ncol(fit$L.sim)), draws)
  L_new <- fit$L.sim[, keep, drop=FALSE]
  I_new <- fit$I.sim[-seq_len(K.w), keep, drop=FALSE]
  iterations <- warmup + draws
  list(
    L=fit$L.sim[, ncol(fit$L.sim)], I=fit$I.sim[, ncol(fit$I.sim)],
    B=fit$B.sim[, ncol(fit$B.sim)],
    # f.MCMC returns the saved A.1 draws under the key ``A.1`` (not
    # ``A.1.sim`` as for L/I/B).  Keeping the final vector here is essential
    # when a chain is extended in a later segment.
    A.1=fit$A.1[, ncol(fit$A.1)],
    draws_L=cbind(state$draws_L, L_new), draws_I=cbind(state$draws_I, I_new),
    acc_L=state$acc_L + fit$n.acc.L,
    acc_I=state$acc_I + fit$n.acc.I,
    iter_L=state$iter_L + iterations,
    iter_I=state$iter_I + iterations * boost_I,
    elapsed=state$elapsed + unname(timing[["elapsed"]]),
    cpu=state$cpu + unname(timing[["user.self"]] + timing[["sys.self"]]),
    segments=state$segments + 1L
  )
}

new_state <- function(chain_id) {
  init <- initial_values(chain_id)
  list(L=init$L, I=init$I, B=init$B, A.1=init$A.1,
       draws_L=matrix(numeric(0), nrow=nL, ncol=0),
       draws_I=matrix(numeric(0), nrow=nL, ncol=0),
       acc_L=0, acc_I=0, iter_L=0, iter_I=0,
       elapsed=0, cpu=0, segments=0L)
}

advance_chains <- function(states, draws, warmup) {
  ids <- seq_len(n_chains)
  worker <- function(i) run_segment(states[[i]], i, draws, warmup)
  if (.Platform$OS.type != "windows" && cores > 1) {
    parallel::mclapply(ids, worker, mc.cores=min(cores, n_chains), mc.preschedule=FALSE)
  } else {
    lapply(ids, worker)
  }
}

diagnose <- function(states) {
  selected_I <- unique(round(seq(1, nL, length.out=min(20, nL))))
  matrices <- lapply(states, function(state) {
    L_draw <- t(state$draws_L)
    I_draw <- t(log1p(state$draws_I[selected_I, , drop=FALSE]))
    colnames(L_draw) <- sprintf("L_%03d", seq_len(nL) - 1L)
    colnames(I_draw) <- sprintf("logI_%03d", selected_I - 1L)
    cbind(L_draw, I_draw, logI_total=rowSums(I_draw))
  })
  chains <- coda::mcmc.list(lapply(matrices, coda::mcmc))
  rhat <- tryCatch(
    coda::gelman.diag(chains, autoburnin=FALSE, multivariate=FALSE)$psrf[, 1],
    error=function(e) setNames(rep(Inf, ncol(matrices[[1]])), colnames(matrices[[1]]))
  )
  ess <- tryCatch(
    coda::effectiveSize(chains),
    error=function(e) setNames(rep(0, ncol(matrices[[1]])), colnames(matrices[[1]]))
  )
  pooled <- do.call(rbind, matrices)
  pooled_sd <- apply(pooled, 2, sd)
  names(pooled_sd) <- colnames(pooled)
  frame <- data.frame(
    variable=names(rhat), rhat=as.numeric(rhat),
    ess=as.numeric(ess[names(rhat)]),
    mcse=as.numeric(pooled_sd[names(rhat)] / sqrt(pmax(ess[names(rhat)], 1)))
  )
  finite_rhat <- all(is.finite(frame$rhat))
  finite_ess <- all(is.finite(frame$ess))
  max_rhat <- if (finite_rhat) max(frame$rhat) else Inf
  min_ess <- if (finite_ess) min(frame$ess) else 0
  list(
    frame=frame,
    converged=finite_rhat && finite_ess && max_rhat <= rhat_threshold &&
      min_ess >= ess_threshold,
    max_rhat=max_rhat, min_ess=min_ess
  )
}

## Keep one-off initialization separate from sampling.  The vendored sampler
## performs warm-up and retained draws in one segment; we therefore split that
## segment in proportion to its iteration counts and record the method in the
## metadata rather than presenting the split as an exact profiler measurement.
initialization_timing <- system.time({
  states <- lapply(seq_len(n_chains), new_state)
})
initial_sampling_timing <- system.time({
  states <- advance_chains(states, n_samples, burn_in)
})
extension_seconds <- 0
extension_cpu_seconds <- 0
diag <- diagnose(states)
while (!diag$converged && ncol(states[[1]]$draws_L) < max_retained) {
  add <- min(extension, max_retained - ncol(states[[1]]$draws_L))
  extension_timing <- system.time({
    states <- advance_chains(states, add, 0)
  })
  extension_seconds <- extension_seconds + unname(extension_timing[["elapsed"]])
  extension_cpu_seconds <- extension_cpu_seconds +
    unname(extension_timing[["user.self"]] + extension_timing[["sys.self"]])
  diag <- diagnose(states)
}
wall_seconds <- unname(initialization_timing[["elapsed"]]) +
  unname(initial_sampling_timing[["elapsed"]]) + extension_seconds
initial_iterations <- burn_in + n_samples
warmup_seconds <- if (initial_iterations > 0) {
  unname(initial_sampling_timing[["elapsed"]]) * burn_in / initial_iterations
} else 0
retained_sampling_seconds <- if (initial_iterations > 0) {
  unname(initial_sampling_timing[["elapsed"]]) * n_samples / initial_iterations
} else 0
retained_sampling_seconds <- retained_sampling_seconds + extension_seconds

all_L <- do.call(rbind, lapply(states, function(state) t(state$draws_L)))
all_I <- do.call(rbind, lapply(states, function(state) t(state$draws_I)))
set.seed(seed + 999983L)
pool_n <- min(n_pooled, nrow(all_L))
pool_index <- sample.int(nrow(all_L), pool_n, replace=FALSE)
pooled_L <- all_L[pool_index, , drop=FALSE]
pooled_I <- all_I[pool_index, , drop=FALSE]
colnames(pooled_L) <- sprintf("L_%03d", seq_len(nL) - 1L)
colnames(pooled_I) <- sprintf("I_%03d", seq_len(nL) - 1L)

write.csv(pooled_L, gzfile(file.path(output_dir, "posterior_L.csv.gz")), row.names=FALSE)
write.csv(pooled_I, gzfile(file.path(output_dir, "posterior_I.csv.gz")), row.names=FALSE)
write.csv(diag$frame, file.path(output_dir, "chain_diagnostics.csv"), row.names=FALSE)

quantile_frame <- rbind(
  data.frame(target="L", index=seq_len(nL)-1L, t(apply(pooled_L, 2, quantile, c(0.05, 0.5, 0.95)))),
  data.frame(target="R", index=seq_len(nL)-1L, t(apply(exp(pooled_L), 2, quantile, c(0.05, 0.5, 0.95)))),
  data.frame(target="I", index=seq_len(nL)-1L, t(apply(pooled_I, 2, quantile, c(0.05, 0.5, 0.95))))
)
names(quantile_frame)[3:5] <- c("q05", "q50", "q95")
write.csv(quantile_frame, file.path(output_dir, "quantiles.csv"), row.names=FALSE)

chain_frame <- data.frame(
  chain=seq_len(n_chains),
  acceptance_L=sapply(states, function(x) x$acc_L / max(x$iter_L, 1)),
  acceptance_I=sapply(states, function(x) x$acc_I / max(x$iter_I, 1)),
  elapsed_seconds=sapply(states, function(x) x$elapsed),
  cpu_seconds=sapply(states, function(x) x$cpu)
)
write.csv(chain_frame, file.path(output_dir, "chain_summary.csv"), row.names=FALSE)

metadata <- list(
  dataset_id=value_or(args, "dataset_id", basename(output_dir)),
  converged=diag$converged, max_rhat=diag$max_rhat, min_ess=diag$min_ess,
  retained_per_chain=ncol(states[[1]]$draws_L), pooled_draws=pool_n,
  n_chains=n_chains, cores=cores, burn_in=burn_in, n_samples=n_samples,
  save_every=1, boost_I=boost_I, em_iter=em_iter,
  update_I_method=update_I_method, extension=extension,
  max_retained=max_retained, n_pooled=n_pooled,
  rhat_threshold=rhat_threshold, ess_threshold=ess_threshold,
  n_observations=T, n_latent=nL, k_w=K.w, k_m=K.m,
  latent_prior=latent_prior, obs_model=obs_model,
  gamma=if (is.finite(gamma)) gamma else "Inf", phi=phi,
  innovation_sigma=innovation_sigma, sigma_rw=sigma_rw, tau_rw=tau_rw,
  lam0=lam0, seed=seed,
  wall_seconds=wall_seconds,
  total_seconds=wall_seconds,
  initialization_seconds=unname(initialization_timing[["elapsed"]]),
  warmup_seconds=warmup_seconds,
  retained_sampling_seconds=retained_sampling_seconds,
  extension_seconds=extension_seconds,
  extension_cpu_seconds=extension_cpu_seconds,
  phase_timing_method="iteration-proportional for combined warmup/retained segment",
  cpu_seconds=sum(chain_frame$cpu_seconds),
  r_version=R.version.string,
  timestamp=format(Sys.time(), tz="UTC", usetz=TRUE)
)
jsonlite::write_json(metadata, file.path(output_dir, "metadata.json"),
                     auto_unbox=TRUE, pretty=TRUE, null="null")
writeLines("complete", complete_path)
cat("completed", output_dir, "converged=", diag$converged,
    "retained/chain=", ncol(states[[1]]$draws_L), "\n")
