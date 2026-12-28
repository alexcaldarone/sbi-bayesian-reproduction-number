# Fixed-budget AR(1) chains, checkpoints, diagnostics and posterior summaries.
# The renewal model and proposals are in kunsch_sigrist/ar1.R.
atomic_rds <- function(x, path) {
  temporary <- paste0(path, ".tmp")
  saveRDS(x, temporary, compress = FALSE)
  if (!file.rename(temporary, path)) stop("checkpoint rename failed")
}

new_reference_state <- function(id, c) {
  set.seed(c$config$seed + 1009L * id)
  initial <- initial_ar1(c$D, c$w, c$M, c$mu0, c$manifest$lambda_cap)
  list(
    I = initial$I, B = initial$B, L = initial$L, rng = .Random.seed, warmup_done = 0L,
    draws_L = matrix(numeric(), length(c$mu), 0), draws_I = matrix(numeric(), length(c$mu), 0),
    acc_L = 0, acc_I = 0, iterations = 0L, elapsed = 0, cpu = 0
  )
}

advance_reference_chain <- function(id, c, target) {
  path <- file.path(c$out, sprintf("chain_%d.rds", id))
  state <- readRDS(path)
  assign(".Random.seed", state$rng, envir = .GlobalEnv)
  prior <- build.L.prior(length(c$mu), "ar1",
    phi = c$manifest$phi,
    innovation_sigma = c$manifest$innovation_sigma, mu = c$mu
  )
  old <- ncol(state$draws_L)
  capacity <- max(0L, target - old)
  used <- 0L
  Lbuf <- Ibuf <- matrix(NA_real_, length(c$mu), capacity)
  start <- proc.time()
  last_save <- 0L
  save_state <- function() {
    current <- state
    if (used > 0) {
      current$draws_L <- cbind(state$draws_L, Lbuf[, seq_len(used), drop = FALSE])
      current$draws_I <- cbind(state$draws_I, Ibuf[, seq_len(used), drop = FALSE])
    }
    current$rng <- .Random.seed
    timing <- proc.time() - start
    current$elapsed <- state$elapsed + unname(timing["elapsed"])
    current$cpu <- state$cpu + unname(sum(timing[c("user.self", "sys.self")]))
    atomic_rds(current, path)
  }
  while (state$warmup_done < c$config$warmup || used < capacity) {
    p <- update_ar1_L(state$L, state$I, c$w, prior, c$manifest$lambda_cap)
    if (is.na(p$acc[5])) stop("undefined L acceptance ratio")
    if (log(runif(1)) < p$acc[5]) {
      state$L <- p$M
      state$acc_L <- state$acc_L + 1L
    }
    for (j in seq_len(c$config$boost_I)) {
      p <- update_I_global_poisson(state$I, state$B, c$D, state$L, c$w, c$M, c$mu0,
        lambda_cap = c$manifest$lambda_cap
      )
      if (is.na(p$acc)) stop("undefined infection acceptance ratio")
      if (log(runif(1)) < p$acc) {
        state$I <- p$I.star
        state$B <- p$B.star
        state$acc_I <- state$acc_I + 1L
      }
    }
    state$iterations <- state$iterations + 1L
    if (state$warmup_done < c$config$warmup) state$warmup_done <- state$warmup_done + 1L else {
      used <- used + 1L
      Lbuf[, used] <- state$L
      Ibuf[, used] <- state$I[-seq_along(c$w)]
    }
    if (state$iterations - last_save >= 250L) {
      save_state()
      last_save <- state$iterations
    }
  }
  save_state()
  TRUE
}

reference_diagnostics <- function(states, c) {
  n <- min(vapply(states, function(x) ncol(x$draws_L), 0L))
  nL <- length(c$mu)
  names <- c(sprintf("L_%03d", seq_len(nL) - 1L), sprintf("log1p_I_%03d", seq_len(nL) - 1L))
  # Exemption is a model implication: all detection mass is observed and every
  # observation reachable from this latent day is zero. A constant trace alone
  # never establishes determinism.
  forced_zero <- vapply(seq_len(nL), function(s)
    sum(c$M[s, ]) == 1 && all(c$D[c$M[s, ] > 0] == 0), FALSE)
  exempt <- c(rep(FALSE, nL), forced_zero)
  frame <- data.frame(variable = names, deterministic = exempt, rhat = NA_real_, ess_bulk = NA_real_, ess_tail = NA_real_)
  if (n >= 4) for (k in seq_along(names)) {
    if (exempt[k]) next
    draws <- vapply(states, function(s) if (k <= nL) s$draws_L[k, seq_len(n)] else
      log1p(s$draws_I[k - nL, seq_len(n)]), numeric(n))
    frame$rhat[k] <- posterior::rhat(draws)
    frame$ess_bulk[k] <- posterior::ess_bulk(draws)
    frame$ess_tail[k] <- posterior::ess_tail(draws)
  }
  active <- frame[!exempt, ]
  finite <- all(is.finite(as.matrix(active[, 3:5])))
  passed <- finite && all(active$rhat < c$config$rhat_threshold) &&
    all(active$ess_bulk >= c$config$ess_threshold) && all(active$ess_tail >= c$config$ess_threshold)
  list(
    frame = frame, passed = passed, common_retained = n,
    max_rhat = if (finite) max(active$rhat) else Inf,
    min_ess = if (finite) min(active$ess_bulk, active$ess_tail) else 0
  )
}
# Tables use all draws. Figures 3 and 10–12 use a reproducible pooled subset.
trajectory_quantiles <- function(L, I) {
  quantiles <- do.call(rbind, lapply(list(L = L, R = exp(L), I = I, log1p_I = log1p(I)), function(x)
    t(apply(x, 1, quantile, c(.025, .05, .5, .95, .975)))))
  table <- data.frame(
    target = rep(c("L", "R", "I", "log1p_I"), each = nrow(L)),
    index = rep(seq_len(nrow(L)) - 1L, 4), quantiles
  )
  names(table)[3:7] <- c("q025", "q05", "q50", "q95", "q975")
  table
}

export_reference_draws <- function(states, c) {
  L <- do.call(cbind, lapply(states, function(s) s$draws_L))
  I <- do.call(cbind, lapply(states, function(s) s$draws_I))
  write.csv(trajectory_quantiles(L, I), file.path(c$out, "quantiles_all_retained.csv"), row.names = FALSE)
  set.seed(c$config$seed + 999983L)
  selected <- sample.int(ncol(L), min(c$config$pooled_draws, ncol(L)))
  L <- L[, selected, drop = FALSE]
  I <- I[, selected, drop = FALSE]
  write.csv(trajectory_quantiles(L, I), file.path(c$out, "quantiles_pooled.csv"), row.names = FALSE)
  for (target in c("L", "I")) {
    values <- if (target == "L") L else I
    con <- gzfile(file.path(c$out, paste0("posterior_", target, ".csv.gz")), "w")
    write.csv(t(values), con, row.names = FALSE)
    close(con)
  }
}

# Fixed iteration budget. Diagnostics are reported and never used to filter draws.
trajectory_changes <- function(x) {
  sum(colSums(x[, -1, drop = FALSE] != x[, -ncol(x), drop = FALSE]) > 0)
}

run_fixed_reference <- function(context) {
  cfg <- context$config
  out <- context$out
  ids <- seq_len(cfg$chains)
  files <- file.path(out, sprintf("chain_%d.rds", ids))
  start <- proc.time()[["elapsed"]]
  for (i in ids) if (!file.exists(files[i])) {
    atomic_rds(new_reference_state(i, context), files[i])
  }
  # One target, independent of interim diagnostics. Interrupted fits resume
  # from their own per-chain checkpoints, never from a longer pilot state.
  workers <- parallel::mclapply(ids, advance_reference_chain,
    c = context,
    target = cfg$max_retained, mc.cores = min(cfg$cores, cfg$chains), mc.set.seed = FALSE
  )
  if (!all(vapply(workers, isTRUE, logical(1)))) stop("incomplete chain")
  states <- lapply(files, readRDS)
  stopifnot(all(vapply(states, function(s)
    s$warmup_done == cfg$warmup && s$iterations == cfg$fixed_total, logical(1))))
  stopifnot(all(vapply(states, function(s)
    nrow(s$draws_L) == length(context$mu) && ncol(s$draws_L) == cfg$max_retained &&
      identical(dim(s$draws_L), dim(s$draws_I)) && all(is.finite(s$draws_L)) &&
      all(is.finite(s$draws_I)) && all(s$draws_I >= 0), logical(1))))
  moves <- data.frame(
    chain = ids, warmup = cfg$warmup, retained = cfg$max_retained,
    changes_L = vapply(states, function(s) trajectory_changes(s$draws_L), integer(1)),
    changes_I = vapply(states, function(s) trajectory_changes(s$draws_I), integer(1))
  )
  moves$acceptance_L <- vapply(states, function(s) s$acc_L / s$iterations, numeric(1))
  moves$acceptance_I <- vapply(states, function(s) s$acc_I / (s$iterations * cfg$boost_I), numeric(1))
  diagnostics <- reference_diagnostics(states, context)
  diag <- diagnostics$frame
  active <- diag[!diag$deterministic, ]
  finite <- function(x) x[is.finite(x)]
  rh <- finite(active$rhat)
  ess <- finite(c(active$ess_bulk, active$ess_tail))
  write.csv(moves, file.path(out, "chain_summary.csv"), row.names = FALSE)
  write.csv(diag, file.path(out, "chain_diagnostics.csv"), row.names = FALSE)
  export_reference_draws(states, context)
  metadata <- list(
    dataset = context$manifest$dataset_id, config = cfg, completed = TRUE,
    stop_reason = "fixed_iterations", diagnostic_policy = "report_only",
    diagnostics_passed = diagnostics$passed,
    run_seconds = proc.time()[["elapsed"]] - start,
    chains_no_L_change = sum(moves$changes_L == 0), chains_no_I_change = sum(moves$changes_I == 0),
    max_finite_rhat = if (length(rh)) max(rh) else NA_real_,
    min_finite_ess = if (length(ess)) min(ess) else NA_real_,
    undefined_diagnostics = sum(!is.finite(active$rhat) | !is.finite(active$ess_bulk) | !is.finite(active$ess_tail)),
    posterior_version = as.character(utils::packageVersion("posterior")), R = R.version.string,
    chain_md5 = unname(tools::md5sum(files))
  )
  jsonlite::write_json(metadata, file.path(out, "metadata.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA, na = "null")
  writeLines(metadata$stop_reason, file.path(out, "completed.flag"))
  invisible(metadata)
}
