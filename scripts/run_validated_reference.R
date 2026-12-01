#!/usr/bin/env Rscript
# Campaign runner: global Poisson updates only, resumable individual chains.
parse <- function(x) {
  if(length(x)%%2) stop("options require values")
  setNames(as.list(x[seq(2,length(x),2)]),gsub("-","_",sub("^--","",x[seq(1,length(x),2)])))
}
a <- parse(commandArgs(TRUE))
get <- function(k,d=NULL) if(is.null(a[[k]])) d else a[[k]]
manifest_path <- get("manifest"); out <- get("output_dir")
if(is.null(manifest_path)||is.null(out)) stop("--manifest and --output-dir required")
repo <- normalizePath(get("repo_root","."))
source(file.path(repo,"third_party/BayesianReproductionNumber-negativebinomial/functions_MCMC_R.R"))
source(file.path(repo,"scripts/reference_protocol.R"))
if(!requireNamespace("posterior",quietly=TRUE)) stop("install posterior >= 1.8.1")
manifest <- jsonlite::read_json(manifest_path,simplifyVector=TRUE)
stopifnot(manifest$schema_version==1,manifest$target=="poisson_ar1_capped_v1")
read_input <- function(key) {
  f <- file.path(dirname(manifest_path),manifest$files[[key]]$path)
  stopifnot(unname(tools::md5sum(f))==manifest$files[[key]]$md5)
  as.numeric(read.csv(f)[[1]])
}
D<-read_input("detections");w<-read_input("infectivity");m<-read_input("delay");mu<-read_input("mean")
stopifnot(all(is.finite(D)),all(D>=0),all(D==floor(D)),length(D)==manifest$T,
          length(w)==manifest$k_w,length(m)==manifest$k_m,length(mu)==manifest$n_latent)
M<-f.detect.const(m,length(D),length(w));mu0<-rep(manifest$lam0,length(w))
config<-list(seed=as.integer(get("seed",20261129)),boost_I=as.integer(get("boost_i",1)),
  chains=as.integer(get("chains",4)),cores=as.integer(get("cores",4)),
  warmup=as.integer(get("warmup",2000)),block=as.integer(get("block",5000)),
  max_retained=as.integer(get("max_retained",100000)),max_seconds=as.numeric(get("max_seconds",7200)),
  rhat_threshold=.01+1,ess_threshold=400,
  manifest_md5=unname(tools::md5sum(manifest_path)),
  sampler_md5=unname(tools::md5sum(file.path(repo,"third_party/BayesianReproductionNumber-negativebinomial/functions_MCMC_R.R"))),
  helper_md5=unname(tools::md5sum(file.path(repo,"third_party/BayesianReproductionNumber-negativebinomial/global_reference.R"))),
  protocol_md5=unname(tools::md5sum(file.path(repo,"scripts/reference_protocol.R"))))
stopifnot(config$chains>=2,config$cores>=1,config$cores<=4,config$boost_I>=1,
          config$warmup>=0,config$block>0,config$max_retained>0,config$max_seconds>0)
dir.create(out,recursive=TRUE,showWarnings=FALSE)
config_path<-file.path(out,"config.rds")
if(file.exists(config_path)) {
  previous<-readRDS(config_path)
  # Stopping limits may be extended explicitly; the statistical experiment is frozen.
  compare<-setdiff(names(config),c("max_seconds","max_retained"))
  stopifnot(identical(config[compare],previous[compare]))
}
saveRDS(config,config_path)
context<-list(D=D,w=w,M=M,mu0=mu0,mu=mu,manifest=manifest,config=config,out=out)
run_protocol(context)
