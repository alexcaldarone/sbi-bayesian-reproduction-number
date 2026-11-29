# The target and updates live in the validated sampler. This file only controls
# persistence, timings and diagnostic qualification; it never changes the target.
atomic_rds <- function(x,path) {
  temporary<-paste0(path,".tmp");saveRDS(x,temporary,compress=FALSE)
  if(!file.rename(temporary,path)) stop("checkpoint rename failed")
}
new_reference_state <- function(id,c) {
  set.seed(c$config$seed+1009L*id)
  initial<-get_initial_values(c$D,length(c$D),length(c$w),c$manifest$k_m,
      c$w,c$M,rep(0,length(c$w)+length(c$mu)),c$mu0,lambda_cap=c$manifest$lambda_cap)
  # Use actual delay length (n_latent - n_observations + 1).
  list(I=initial$I,B=initial$B,L=initial$L,rng=.Random.seed,warmup_done=0L,
       draws_L=matrix(numeric(),length(c$mu),0),draws_I=matrix(numeric(),length(c$mu),0),
       acc_L=0,acc_I=0,iterations=0L,elapsed=0,cpu=0)
}
advance_reference_chain <- function(id,c,deadline,target) {
  path<-file.path(c$out,sprintf("chain_%d.rds",id))
  state<-readRDS(path);assign(".Random.seed",state$rng,envir=.GlobalEnv)
  prior<-build.L.prior(length(c$mu),"ar1",phi=c$manifest$phi,
          innovation_sigma=c$manifest$innovation_sigma,mu=c$mu)
  old<-ncol(state$draws_L);capacity<-max(0L,target-old);used<-0L
  Lbuf<-Ibuf<-matrix(NA_real_,length(c$mu),capacity)
  start<-proc.time();last_save<-0L
  save_state<-function() {
    current<-state
    if(used>0) {
      current$draws_L<-cbind(state$draws_L,Lbuf[,seq_len(used),drop=FALSE])
      current$draws_I<-cbind(state$draws_I,Ibuf[,seq_len(used),drop=FALSE])
    }
    current$rng<-.Random.seed
    timing<-proc.time()-start
    current$elapsed<-state$elapsed+unname(timing["elapsed"])
    current$cpu<-state$cpu+unname(sum(timing[c("user.self","sys.self")]))
    atomic_rds(current,path)
  }
  while(state$warmup_done<c$config$warmup || used<capacity) {
    if(as.numeric(Sys.time())>=deadline) break
    p<-update.L(state$L,state$I,c$w,1.5,.025,latent_prior="ar1",
       phi=c$manifest$phi,innovation_sigma=c$manifest$innovation_sigma,
       mu=c$mu,lambda_cap=c$manifest$lambda_cap,prior=prior)
    if(is.na(p$acc[5])) stop("undefined L acceptance ratio")
    if(log(runif(1))<p$acc[5]) {state$L<-p$M;state$acc_L<-state$acc_L+1L}
    for(j in seq_len(c$config$boost_I)) {
      p<-update_I_global_poisson(state$I,state$B,c$D,state$L,c$w,c$M,c$mu0,
                                lambda_cap=c$manifest$lambda_cap)
      if(is.na(p$acc)) stop("undefined infection acceptance ratio")
      if(log(runif(1))<p$acc) {state$I<-p$I.star;state$B<-p$B.star;state$acc_I<-state$acc_I+1L}
    }
    state$iterations<-state$iterations+1L
    if(state$warmup_done<c$config$warmup) state$warmup_done<-state$warmup_done+1L else {
      used<-used+1L;Lbuf[,used]<-state$L;Ibuf[,used]<-state$I[-seq_along(c$w)]
    }
    if(state$iterations-last_save>=250L) {save_state();last_save<-state$iterations}
  }
  save_state();TRUE
}
reference_diagnostics <- function(states,c) {
  n<-min(vapply(states,function(x)ncol(x$draws_L),0L));nL<-length(c$mu)
  names<-c(sprintf("L_%03d",seq_len(nL)-1L),sprintf("log1p_I_%03d",seq_len(nL)-1L))
  # Exemption is a model implication: all detection mass is observed and every
  # observation reachable from this latent day is zero. A constant trace alone
  # never establishes determinism.
  forced_zero<-vapply(seq_len(nL),function(s)
      sum(c$M[s,])==1 && all(c$D[c$M[s,]>0]==0),FALSE)
  exempt<-c(rep(FALSE,nL),forced_zero)
  frame<-data.frame(variable=names,deterministic=exempt,rhat=NA_real_,ess_bulk=NA_real_,ess_tail=NA_real_)
  if(n>=4) for(k in seq_along(names)) {
    if(exempt[k]) next
    draws<-vapply(states,function(s) if(k<=nL)s$draws_L[k,seq_len(n)] else
        log1p(s$draws_I[k-nL,seq_len(n)]),numeric(n))
    frame$rhat[k]<-posterior::rhat(draws)
    frame$ess_bulk[k]<-posterior::ess_bulk(draws)
    frame$ess_tail[k]<-posterior::ess_tail(draws)
  }
  active<-frame[!exempt,];finite<-all(is.finite(as.matrix(active[,3:5])))
  passed<-finite && all(active$rhat<c$config$rhat_threshold) &&
    all(active$ess_bulk>=c$config$ess_threshold) && all(active$ess_tail>=c$config$ess_threshold)
  list(frame=frame,passed=passed,common_retained=n,
       max_rhat=if(finite)max(active$rhat) else Inf,
       min_ess=if(finite)min(active$ess_bulk,active$ess_tail) else 0)
}
run_protocol <- function(c) {
  start<-proc.time()["elapsed"];clock_path<-file.path(c$out,"elapsed.rds")
  previous<-if(file.exists(clock_path))readRDS(clock_path) else 0
  deadline<-as.numeric(Sys.time())+max(0,c$config$max_seconds-previous)
  for(id in seq_len(c$config$chains)) {
    path<-file.path(c$out,sprintf("chain_%d.rds",id))
    if(!file.exists(path)) atomic_rds(new_reference_state(id,c),path)
  }
  read_states<-function()lapply(seq_len(c$config$chains),function(id)readRDS(file.path(c$out,sprintf("chain_%d.rds",id))))
  states<-read_states();diag<-reference_diagnostics(states,c)
  while(!diag$passed && diag$common_retained<c$config$max_retained && as.numeric(Sys.time())<deadline) {
    target<-min(c$config$max_retained,(floor(diag$common_retained/c$config$block)+1L)*c$config$block)
    workers<-parallel::mclapply(seq_len(c$config$chains),advance_reference_chain,c=c,
                    deadline=deadline,target=target,mc.cores=min(c$config$cores,c$config$chains),mc.set.seed=FALSE)
    if(any(vapply(workers,inherits,FALSE,"try-error"))) stop("chain failed; inspect checkpoints")
    states<-read_states();diag<-reference_diagnostics(states,c)
    write.csv(diag$frame,file.path(c$out,"chain_diagnostics.csv"),row.names=FALSE)
    elapsed<-previous+unname(proc.time()["elapsed"]-start);atomic_rds(elapsed,clock_path)
    cat(c$manifest$dataset_id,"boost",c$config$boost_I,"retained",diag$common_retained,
        "Rhat",diag$max_rhat,"min ESS",diag$min_ess,"elapsed",elapsed,"\n");flush.console()
  }
  elapsed<-previous+unname(proc.time()["elapsed"]-start);atomic_rds(elapsed,clock_path)
  write.csv(diag$frame,file.path(c$out,"chain_diagnostics.csv"),row.names=FALSE)
  summary<-data.frame(chain=seq_along(states),warmup=vapply(states,function(s)s$warmup_done,0L),
    retained=vapply(states,function(s)ncol(s$draws_L),0L),
    acceptance_L=vapply(states,function(s)s$acc_L/max(s$iterations,1),0.0),
    acceptance_I=vapply(states,function(s)s$acc_I/max(s$iterations*c$config$boost_I,1),0.0),
    elapsed=vapply(states,function(s)s$elapsed,0.0),cpu=vapply(states,function(s)s$cpu,0.0))
  write.csv(summary,file.path(c$out,"chain_summary.csv"),row.names=FALSE)
  metadata<-list(dataset=c$manifest$dataset_id,passed=diag$passed,completed=TRUE,
    stop_reason=if(diag$passed)"diagnostics_passed" else if(diag$common_retained>=c$config$max_retained)"iteration_limit" else "time_limit",
    max_rhat=diag$max_rhat,min_bulk_tail_ess=diag$min_ess,min_ess_per_second=diag$min_ess/max(elapsed,1),
    elapsed_seconds=elapsed,retained_per_chain=summary$retained,common_retained=diag$common_retained,
    config=c$config,hardware=as.list(Sys.info()),R=R.version.string,
    posterior_version=as.character(utils::packageVersion("posterior")),
    archives=lapply(seq_along(states),function(i)list(path=file.path(c$out,sprintf("chain_%d.rds",i)),
      md5=unname(tools::md5sum(file.path(c$out,sprintf("chain_%d.rds",i)))))))
  jsonlite::write_json(metadata,file.path(c$out,"metadata.json"),auto_unbox=TRUE,pretty=TRUE,digits=NA)
  writeLines(metadata$stop_reason,file.path(c$out,"completed.flag"))
  if(diag$passed) {
    writeLines("qualified",file.path(c$out,"diagnostics_passed.flag"))
    export_reference_draws(states,c)
  }
  invisible(metadata)
}

export_reference_draws <- function(states,c) {
  L<-do.call(cbind,lapply(states,function(s)s$draws_L))
  I<-do.call(cbind,lapply(states,function(s)s$draws_I))
  quantiles<-do.call(rbind,lapply(list(L=L,R=exp(L),I=I,log1p_I=log1p(I)),function(x)
    t(apply(x,1,quantile,c(.025,.05,.5,.95,.975)))))
  table<-data.frame(target=rep(c("L","R","I","log1p_I"),each=nrow(L)),
    index=rep(seq_len(nrow(L))-1L,4),quantiles)
  names(table)[3:7]<-c("q025","q05","q50","q95","q975")
  write.csv(table,file.path(c$out,"quantiles_all_retained.csv"),row.names=FALSE)
  set.seed(c$config$seed+999983L)
  selected<-sample.int(ncol(L),min(2000,ncol(L)))
  for(target in c("L","I")) {
    values<-if(target=="L")L else I
    con<-gzfile(file.path(c$out,paste0("posterior_",target,".csv.gz")),"w")
    write.csv(t(values[,selected,drop=FALSE]),con,row.names=FALSE);close(con)
  }
}
