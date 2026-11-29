# Resolve alongside the sampler, never through a sibling repository checkout.
.local_sampler_file <- tryCatch(sys.frame(1)$ofile, error=function(e) NULL)
if (is.null(.local_sampler_file)) stop("source functions_MCMC_R.R from a file")
source(file.path(dirname(normalizePath(.local_sampler_file)), "global_reference.R"))
rm(.local_sampler_file)

############################################################################
##### R-functions used for Bayesian estimation of reproduction numbers #####
############################################################################

### Authors: HK (Hans Kunsch) and FS (Fabio Sigrist) ###


f.infect <- function(mu=4.8,sd=2.3,K.w=12) {
  ## Purpose: Computing the infectivity profile by
  ##          discretizing a Gamma distribution
  ## Arguments: mu, sd = mean and standard deviation of the Gamma distr.
  ##            K.w = cut-off for the discrete approximation
  ## Value: List of w = infectivity distribution (vector of length K.w)
  ##            and tail = truncated part of Gamma distribution
  rate <- mu/(sd)^2
  shape <- mu*rate
  w <- c(0,pgamma((2:(K.w+1))-0.5,shape,rate))
  w <- (w[-1]-w[-(K.w+1)])/w[K.w+1]
  tail <- 1-w[K.w+1]
  list(w=w,tail=tail)
}

f.delay.const <- function(mu.1=5.3,sd.1=3.2,mu.2=5.5,sd.2=3.8,K.m=28) {
  ## Purpose: Computing the time-invariant delay distribution by
  ##          discretizing the convolution F of two Gamma distributions
  ## Arguments: mu.1, sd.1, mu.2, sd.2 = mean and standard deviation
  ##                  of the two Gamma distributions
  ##            K.m = cut-off for the discrete approximation
  ## Value: List of m.0 = delay distribution (vector of length K.m)
  ##             and tail = 1 - F(K.m+0.5)
  ## Details: m.0[1]=F(1.5)/F(K.m+0.5),
  ##          m.0[k]=(F(k+0.5)-F(k-0.5))/F(K.m+0.5) for k in 2:K.m
  rate.1 <- mu.1/(sd.1)^2
  shape.1 <- mu.1*rate.1
  rate.2 <- mu.2/(sd.2)^2
  shape.2 <- mu.2*rate.2
  F <- rep(0,K.m+1)
  for (k in (2:(K.m+1))) {
    F[k] <- integrate(f=function(x) {
      pgamma(k-0.5-x,shape=shape.1,rate=rate.1)*
        dgamma(x,shape=shape.2,rate=rate.2)
    },
    lower=0,upper=k-0.5)$value
  }
  m.0 <- (F[-1]-F[-(K.m+1)])/F[K.m+1]
  tail <- 1 - F[K.m+1]
  list(m.0=m.0,tail=tail)
}

preproc.data.add <- function(cases,t.1,t.2,smooth=TRUE,start=9,
                             s.window="periodic",t.window=15) {
  ## preprocessing data: Removing weekday effect
  ##    and irregular component if smooth=TRUE.
  ## Arguments: cases = daily detections
  ##            t.1, t.2 = first and last day of detection window
  ##            start = date corresponding to cases[1], in the form
  ##                    week + weekday/7 (in our case February 24, 2020)
  ## Value: D = preprocessed daily detections, using multiplicative
  ##            decomposition from the R function stl
  ## Author: Hansruedi Künsch, 12. 7. 2021
  temp <- ts(cases[t.1:t.2],start=start+(t.1-1)/7,freq=7) 
  temp.stl <- stl(log(temp+1),s.window=s.window,t.window=t.window,robust=TRUE)
  if (smooth) {
    D <- as.vector(exp(temp.stl$time.series[,2])-1)
  } else D <- as.vector(exp(temp.stl$time.series[,2]+
                              temp.stl$time.series[,3])-1)
  D <- round(D*sum(cases[t.1:t.2])/sum(D)) # adjusting total
  D
}

preproc.data.mult <- function(cases, t.1, t.2, smooth=TRUE, start=9,
                              s.window="periodic", t.window=15) {
  ## preprocessing data: Removing weekday effect
  ##    and irregular component if smooth=TRUE, then adjusting the total
  ## Arguments: cases = daily detections
  ##            t.1, t.2 = first and last day of detection window
  ##            start = date corresponding to cases[1], in the form
  ##                    week + weekday/7 (in our case February 24, 2020)
  ## Value: D = preprocessed daily detections, using multiplicative
  ##            decomposition from the R function stl
  ##        weekday = multiplicative weekday effect
  ## Author: Hansruedi Künsch, 12. 7. 2021
  temp <- ts(cases[t.1:t.2],start=start+(t.1 - 1)/7,freq=7)
  temp.stl <- stl(log(temp + 1), s.window=s.window, t.window=t.window,
                  robust=TRUE)
  if (smooth) {
    D <- as.vector(exp(temp.stl$time.series[, 2]) - 1)
  } else D <- as.vector(exp(temp.stl$time.series[, 2] +
                              temp.stl$time.series[, 3]) - 1)
  s.cases <- sum(cases[t.1:t.2]) # multiplicative adjustment of total
  u <- s.cases/sum(D)
  D.1 <- round(u*D)
  s.D <- sum(D.1)
  if (s.cases > s.D) {
    u <- (D.1 + 0.5)/D
    u <- u[sort.list(u)[s.cases - s.D]]
  } else if (s.cases < s.D) {
    u <- (D.1 - 0.5)/D
    u <- u[sort.list(u)[length(D) + 1 + s.cases - s.D]]
  }
  D <- round(u*D)
  D
}

preproc.data.loess <- function(cases,t.1,t.2) {
  ## preprocessing data according to Huisman et al. 
  ## Author: Fabio Sigrist, 14.04.2022
  data_obs <- data.frame(date=t.1:t.2, value=cases[t.1:t.2])
  data_obs$date <- as.Date("0000-01-01") + data_obs$date
  smoothed_incidence_data <- data_obs
  smoothed_incidence_data$value <- getLOESSCases(dates=data_obs$date, 
                                                 count_data=data_obs$value, days_incl=21)
  raw_total_incidence <- sum(data_obs$value, na.rm = TRUE)
  smoothed_total_incidence <- sum(smoothed_incidence_data$value, na.rm = T)
  
  if (smoothed_total_incidence > 0) {
    smoothed_incidence_data$value <- smoothed_incidence_data$value * raw_total_incidence / smoothed_total_incidence
  }
  D <- smoothed_incidence_data$value
  
  return(D)
}

get_D_mu.0 <- function(cases, t.1, t.2, K.w, K.m, preproc_method="stl_mult",
                       s.window="periodic",t.window=15){
  ## Purpose: get preprocessed data and prior means of independent part at beginning
  ## -----------------------------------------------------------
  ## Arguments: 
  ## --------------------------------------------------------------
  ## Value: a list with the following entries
  ##  - D: preprocessed incidences
  ##  - mu.0: Prior means of I for the first K.w days before the start of the observation window
  ## Author: Fabio Sigrist and HRK, Date: 30.03.2022
  ## Preprocess data
  if (!(preproc_method %in% c("stl_add", "stl_mult", "loess"))) stop("preproc_method not supported")
  if (preproc_method=="stl_add") {
    D <- preproc.data.add(cases=cases, t.1=t.1, t.2=t.2, s.window=s.window, t.window=t.window) 
  } else if (preproc_method=="stl_mult") {
    D <- preproc.data.mult(cases=cases, t.1=t.1, t.2=t.2, s.window=s.window, t.window=t.window)
  } else if (preproc_method=="loess") {
    D <- preproc.data.loess(cases=cases, t.1=t.1, t.2=t.2)
  }
  ## Prior means of I for K days before the start of the observation window
  weekday <- apply(matrix(cases[t.1-(K.m:1)],nrow=7,ncol=4),1,mean) # weekday means
  weekday <- weekday - mean(weekday) # weekday effects
  mu <- cases[t.1-(K.m:1)] - rep(weekday,4) # weekday effects removed
  mu.0 <- rep(mean(tail(mu,n=7)),K.w)
  return (list(D=D, mu.0=mu.0))
}

f.detect.const <- function(m.0,T,K.w){
  ## Purpose: Computing the matrix m ((K+T-1) x T) of detection probabilities
  ##          in the time-invariant case
  ## Arguments: m.0 = delay distribution (length K.m)
  ##            T = length of detection period
  ##            K.w = length of infectivity profile. If K.w > K.m
  ##                  the first K.w-K.m rows of m are zero.
  ## Value: m = ((T+K-1) x T)matrix
  ##        m[i,j] = P(infection of day i-K is detected on day j)
  K.m <- length(m.0)
  K <- max(K.w,K.m)
  m <- matrix(0,nrow=T+K-1,ncol=T)
  for (s in ((1-K.m):(T-1))) {
    k.1 <- max(1-s,1) # ensures t=s+k.1>=1
    k.2 <- min(T-s,K.m) # ensures t=s+k-2<=T
    m[s+K,s+(k.1:k.2)] <- m.0[k.1:k.2]
  }
  m
}

get_initial_values <- function(D, T, K.w, K.m, w, M, m.plus, mu.0, lambda_cap=Inf) {
  ## Purpose: calculate quantities for initializing MCMC algorithm
  ##          when undetected infections are possible. In this case
  ##          the initial value of I is increased by 1/(1-m.plus).
  ##          The initial value for L also uses the prior.
  ## ------------------------------------------------------------------
  ## Arguments: D, T, K.w, K.m, w as usual. T should be > K.m
  ##     M = (K.m-1+T) x T matrix of delay distributions from infection to 
  ##         detection. Row sums are <1 if undected infections can occur
  ##     m.plus = probabilites that an infection on day s is never
  ##              detected (length T-1+K.m+K.w). It should satisfy
  ##              m.plus <= row sum(M), = iff 0 <= s <= T-K.m
  ##     mu.0 = prior means of I for first K.w days, already adjusted for
  ##            the possibility of undetected infections 
  ## --------------------------------------------------------------
  ## Value: a list with the following entries
  ##  - L: Initial values for L (length T-1+K.m)
  ##  - I: Initial values for I (length T-1+K.w +K.m)
  ##  - B: Initial values for B = infections detected in the window [1,T]
  ##       (length T-1+K.m)
  ##  - A.1:  initial values for A_{s,1}, 1 - K.m <= s < 0
  ## Author: Fabio Sigrist and HRK, Date: 01.04.2022
  T1 <- T - 1
  ## I: backshift of D by 10 days with constant extrapolation, adjusted
  ##    for undetected infections
  psi <- c(rep(D[1],K.m-10),D,rep(D[T],9))/(1 - m.plus[-(1:K.w)])
  psi <- f.EM(D,M,em.iter=10,psi)$psi[,11] ## improving fit to detected cases
  psi <- mu.0[K.w] +
    pmin(1, 2*(1:(K.m + T1))/K.m)*(psi - mu.0[K.w])
  # smooth combination of mu.0 and psi 
  I <- c(rpois(K.w, mu.0), round(psi)) # rounding to integers
  I <- pmax(I,1)  # replacing 0 by 1
  ## L: MLE based on the dynamics of I 
  L <- rep(NA,T1+K.m)
  for (s in 1:(T1+K.m)) L[s] <- log(I[K.w+s]/sum(w*I[K.w+s-(1:K.w)]))
  ## Initial values for A_{s,1}
  a.1 <- I[K.w + (1:K.m)]*M[1:K.m, 1]
  A.1 <- bal.sample(D[1], a.1/sum(a.1))$mult   
  ## Initial values for B
  b <- apply(M[ , -1 ], 1, sum) # probabilities to detect an infection which
  # occured on day s in [2,T]
  B <- floor(b * I[-(1:K.w)])
  B[1:K.m] <- B[1:K.m] + A.1
  # Generate a feasible allocation/count state. The positive floor above is
  # only a finite starting guess for L, never a restriction on sampled counts.
  for (attempt in seq_len(1000)) {
    proposal <- draw_global_I(I,L,D,w,M,mu.0,lambda_cap=lambda_cap)
    if (global_state_supported(proposal$I,proposal$B,D,L,w,M,mu.0,lambda_cap)) {
      return(list(I=proposal$I,B=proposal$B,A.1=proposal$A.1,L=L))
    }
  }
  stop("unable to construct a supported initial state")
}

bal.sample <- function(size=length(prob), prob) {
  ## Purpose: generating a balanced sample from (1,2,..,length(prob))
  ##          with additional output
  ## ----------------------------------------------------------------------
  ## Arguments: size=sample size
  ##            prob=vector of probabilites
  ## Results: mult=multiplicities of each value in the sample
  ##          index=index of values appearing in the sample
  ## ----------------------------------------------------------------------
  ## Author: Hans-Ruedi Kuensch, Date:  9 Jun 2005, 14:22
  w <- floor(size*cumsum(prob) + runif(1))
  w <- w-c(0,w[-length(prob)]) # multiplicities
  list(mult=w,index=rep(1:length(prob),w))  
}

f.EM <- function( D, M, em.iter, psi.0){
  ## EM-algorithm to estimate psi = E(I | D). 
  ## Arguments: D = deteceted cases (length T)
  ##            M = Matrix of delay distributions ((T+K-1)x(T-1)-matrix)
  ##            psi.0 = initial value (length T+K-1)
  ##            n.iter = number of EM iterations
  ## Value: List of 2 matrices
  ##        psi = iterates of psi by the EM-algorithm
  ##        pi.D = iterates of E(D) under psi.
  ##               The fixpoint of the EM-algorithm has D=pi.D
  ## If K.w>K.m, then r=K.w-K.m rows of M are zero and the first r values
  ## of psi are not defined. The psi's returned by the code have only length
  ## T+K-1-r. Currently M[T+K-1,T] must not be zero, I still have to
  ## take care of this.
  ## Version: April 26 HK
  T <- length(D)
  T1 <- T-1
  K <- nrow(M) - T1
  r <- min((1:nrow(M))[M[,1]>0])-1
  if (r>0) {
    M <- M[-(1:r),]
    psi.0 <- psi.0[-(1:r)]
  }
  psi <- matrix(psi.0,nrow=length(psi.0),ncol=em.iter+1)
  q <- apply(M,1,sum) # P(infection on day s detected in period 1:T)
  pi.D <- matrix(t(M)%*%psi.0,nrow=T,ncol=em.iter+1)
  # expected detections under psi
  for (n in (1:em.iter)) {
    ## Avoid 0/0 when a simulated epidemic is extinct (or when a boundary
    ## day has no supported infection ages).  Such observations carry no
    ## allocation information, so their E-step ratio is zero.  Rows with
    ## q=0 are outside the observation support and remain zero.
    ratio <- rep(0, T)
    supported <- pi.D[,n] > 0
    ratio[supported] <- D[supported] / pi.D[supported,n]
    psi.next <- rep(0, length(psi[,n]))
    supported.rows <- q > 0
    update <- as.numeric(M %*% ratio)
    psi.next[supported.rows] <- psi[supported.rows,n] *
      update[supported.rows] / q[supported.rows]
    psi.next[!is.finite(psi.next)] <- 0
    psi[,n+1] <- psi.next
    pi.D[,n+1] <- t(M)%*%psi[,n+1]
  }
  list(psi=psi,pi.D=pi.D)
}

f.MCMC <- function(save.every=1, burn.in=50, n.s=1000, boost.I=1, seed,
                   D, I, B, A.1, L, w, M, m.plus, mu.0, 
                   sigma=1.5, tau, em.iter=1, trace=FALSE,
                   obs_model=c("poisson", "negbin"), gamma=Inf,
                   latent_prior=c("rw", "ar1"), phi=0.95,
                   innovation_sigma=0.08, mu=NULL,
                   update_I_method=c("global", "block"),
                   block_size=10, rw_sd_logI=0.15, lambda_cap=Inf){
  ## Purpose: Gibbs sampling to estimate daily infections and
  ##          reproduction numbers from daily detections if there
  ##          is a positive non-detection probability.
  ##--------------------------------------------------------
  ## Arguments:
  ##     save.every = 1/(thinning rate)
  ##     burn.in = length of burn in period in multiples of save.every
  ##     n.s = desired number of samples
  ##     boost.I = number of updates of I and A for one update of L
  ##     seed = seed used for MCMC
  ##     D = vector of daily detections on day t, 1 <= t <= T (length T)
  ##     I = starting value for daily infections on day s,
  ##         1-K.m-K.w <= s <= T-1 (length T-1 + K.m + K.w)
  ##     B = starting value of infections on day s detected in [1,T]
  ##         for  1-K.m <= s <= T-1 and 1 <= t <= T (length T - 1 + K.m)
  ##     A.1 = starting value of infections on day s detected on day 1
  ##         for  2-K.m <= s <= 0 (length K.m-1)
  ##     L = starting value for log reproduction numbers on day s
  ##         for 1-K.m <= s <= T-1 (length T-1+K.m)
  ##     w = infectivity profile (length K.w)
  ##     M = matrix of delay distributions (size  = (T-1+K.m) x T)
  ##         M_{s,t} = P(detection on day t | infection occured on day s)
  ##            for 1 - K.m <= s <= T -1, 0 <= t <= T.
  ##     m.plus = probabilities that an infection on day s is never
  ##         detected (length T-1-K.m); must satisfy
  ##         m.plus <= 1- row sum(M) with equality for 0 <= s <= T-K.m 
  ##     mu.0 = prior mean of I for static prior (i.e. ignoring the
  ##            time dynamics) on day s < 1-K.m         
  ##     sigma = s.d. of prior for L[1-K.m]
  ##     tau = s.d. of prior for increments of L
  ##     em.iter = tuning parameter of the proposal for a new I
  ## Condition on input:
  ##     T = number of observations > K.m = maximal detection delay 
  ## Value: List with elements
  ##        I = sample of I (dim = (T-1+K.m+K.w) x (n.s+1)) obtained by
  ##            saving after i*save.every*boost.I updates of I where 
  ##            burn.in <= i <= burn.in + n.s
  ##        L = sample of L, (dim = (T-1+K.m) x (n.s+1)) obtained by
  ##            saving after i*save.every updates of L where
  ##            burn.in <= i <= burn.in + n.s
  ##        B = sample of B, (dim = (T-1+K.m) x (n.s+1)) obtained by
  ##            saving at the same time as I
  ##        A.1 = sample of A_{s,1} (dim = (K.m-1) x (n.s+1)) obtained by
  ##            saving at the same time as I
  ##        n.acc.I = n.acc.L= number of accepted proposals for I, resp. L
  ## Author: HRK and Fabio Sigrist, 18.05.2022
  ##
  ## Definitions
  set.seed(seed)
  obs_model <- match.arg(obs_model)
  latent_prior <- match.arg(latent_prior)
  update_I_method <- match.arg(update_I_method)
  if (obs_model == "negbin" && (!is.finite(gamma) || gamma <= 0)) {
    stop("For obs_model='negbin', gamma must be finite and > 0")
  }
  T <- length(D)
  T1 <- T-1
  K.w <- length(w)
  K.m <- length(I) - T1 - K.w
  K <- max(K.m,K.w)
  b <- apply(M,1,sum) # probabilities of detection within [1,T]
  u.init <- 1 - m.plus[1:(K.m -1 )] - b[1:(K.m - 1)]
  # probabilities of detection before day 1     
  u.end <- c(m.plus[1:(K.m - 1)], 1 - b[K.m + (0:T1)])
  # probabilities of not detecting up to day T
  ## Preparations for the Gibbs sampler and the output
  set.seed(seed)
  burn.in <- burn.in * save.every
  iter <- n.s * save.every + burn.in
  I.sim <- matrix(NA, nrow=T1 + K.m + K.w, ncol=n.s + 1)
  L.sim <- matrix(NA, nrow=T1 + K.m, ncol=n.s + 1)
  B.sim <- matrix(NA, nrow=T1 + K.m, ncol=n.s + 1)
  A.1.sim <- matrix(NA, nrow=K.m-1, ncol=n.s + 1)
  n.acc.I  <- n.acc.L <- 0
  s.count <- 1
  if (burn.in == 0) {
    I.sim[ , 1] <- I
    L.sim[ , 1] <- L
    B.sim[ , 1] <- B
    A.1.sim[ , 1] <- A.1
    s.count <- 2
  }
  cached_prior <- build.L.prior(length(L), latent_prior, sigma, tau, phi, innovation_sigma, mu)
  ## Gibbs iterations
  for (i in (1:iter)) {
    L.n <- update.L(L=L, I=I, w=w, sigma=sigma, tau=tau,
                    obs_model=obs_model, gamma=gamma,
                    latent_prior=latent_prior, phi=phi,
                    innovation_sigma=innovation_sigma, mu=mu,
                    lambda_cap=lambda_cap, prior=cached_prior)
    if (log(runif(1)) < L.n$acc[5]) {
      L <- L.n$M
      n.acc.L <- n.acc.L + 1
    }
    for (j in (1:boost.I)) {
      I.n <- update.I(I=I, B=B, D=D, L=L, w=w, M=M, b=b,
                      u.init=u.init, u.end=u.end, mu.0=mu.0,
                      em.iter=em.iter, obs_model=obs_model, gamma=gamma,
                      update_method=update_I_method, block_size=block_size,
                      rw_sd_logI=rw_sd_logI, lambda_cap=lambda_cap)
      if (log(runif(1)) < I.n$acc) {
        n.acc.I <- n.acc.I + 1
        I <- I.n$I.star
        B <- I.n$B.star
        A.1 <- I.n$A.1
      }
    }
    if ((i%%save.every==0) & (i >= burn.in)){
      I.sim[ , s.count] <- I
      L.sim[ , s.count] <- L
      B.sim[ , s.count] <- B
      A.1.sim[ , s.count] <- A.1
      s.count <- s.count + 1
    }
    if (trace) {
      if ( i%%1000 == 0) cat(".")
      if ( i%%10000 == 0) cat(paste0(" i=",i, " "))
    }
  }
  list(I.sim=I.sim, L.sim=L.sim, B.sim=B.sim, A.1=A.1.sim, n.acc.I=n.acc.I,
       n.acc.L=n.acc.L)
}

update.I <- function(I, B, D, L, w, M, b, u.init, u.end, mu.0,
                     em.iter, obs_model=c("poisson", "negbin"), gamma=Inf,
                     update_method=c("global", "block"),
                     block_size=10, rw_sd_logI=0.15, lambda_cap=Inf) {
  ## Purpose: Updating I given L and D on [1,T] and computing initial
  ##          values of the particle filter. Undetected infections can
  ##          occur, i.e. the delay distribution can be defective. 
  ## -----------------------------------------------------------
  ## Arguments:
  ##     I = current vector of infected cases on days s, 
  ##         -K.m-K.w < s < T (length T - 1 + K.m + K.w)
  ##     B = current value for infections on days 1 - K.m <= s <= T - 1
  ##         detected in the period [1,T] (length =T - 1 + K.m)
  ##     D = vector of detected cases in [1,T] (length T)
  ##     L = current vector of log(R) for -K.m < s < T (length T - 1 + K.m)
  ##     w = infectivity profile (length K.w)
  ##     M = matrix of probabilities for detection in [1,T] ((T + K.m - 1) x T)
  ##     u.init = probabilities that an infection on day s is detected
  ##              before day 1  for 1 - K.m <= S <= -1 (length K.m - 1)
  ##     u.end = probabilities that an infection on day s is not detected
  ##             until day T  for 1 - K.m <= s <= T - 1
  ##             (length T + K.m - 1)      
  ##     mu.0 = static prior mean of I for s < 1 - K.m (length K.w)
  ##     em.iter = number of EM iterations when calling f.psi
  ##--------------------------------------------------------------
  ## Value: list consisting of
  ##     I.star = proposed new vector of infected cases
  ##               (length T-1 + K.m + K.w)
  ##     U.end = proposed infections on day s detected after day T for
  ##           for T + 1 - K.m <= s <= T - 1 (length K.m - 1) 
  ##     B.star = proposed new vector of infected cases on day s detected
  ##               in [1,T] for 1 - K.m <= s <=T - 1 (length T - 1 + K.m)
  ##     A.1 = proposed new vector  of infected cases on day s detected
  ##           on day 1 for 2 - K.m <= s <= 0 (length K.m)
  ##     acc = log acceptance ratio
  ## Author: HK, Fabio Sigrist, 21.09.2022
  T <- length(D)
  T1 <- T-1
  K.w <- length(w)
  K.m <- length(I) - T1 - K.w
  obs_model <- match.arg(obs_model)
  update_method <- match.arg(update_method)
  if (obs_model == "negbin" && (!is.finite(gamma) || gamma <= 0)) {
    stop("For obs_model='negbin', gamma must be finite and > 0")
  }
  if (update_method == "global" && obs_model == "poisson") {
    return(update_I_global_poisson(I,B,D,L,w,M,mu.0,em.iter,lambda_cap))
  }
  ## computing psi.star for the new proposal I.star, given I
  psi.star <- f.psi(I, L, D, M, w, mu.0=mu.0, iter=em.iter)
  ## Drawing new values of A_{s,t} = number of infections on day s
  ## detected on day t = A[s,t] for 1-K.m <= s <=T-1, 1 <= t <= T
  A <- matrix(0, nrow=K.m + T1, ncol=T)
  pi.star <- rep(0, T)
  for (r in (1:T)) {
    nu <- (psi.star*M[, r])[r + K.m - (1:K.m)] # omit zeroes
    pi.star[r] <- sum(nu)
    if (D[r] > 0 && is.finite(pi.star[r]) && pi.star[r] > 0) {
      A[r + K.m - (1:K.m),r] <- rmultinom(1, D[r], nu/pi.star[r])
    } else {
      ## No observed cases on this day require no allocation.  Avoid passing
      ## NaN probabilities (0/0) to rmultinom for extinct/zero-count paths.
      A[r + K.m - (1:K.m),r] <- 0
    }
  }
  ## Proposal B.star = row sums of A,
  ##         I.star = B.star + cases not detected in [1,T]
  B.prop <- apply(A, 1, sum)
  I.prop  <- rep(0, K.w + K.m + T1)
  I.prop[1:K.w] <- rpois(K.w, mu.0) # no detections in [1:T] if s <= -K.m
  lam.star <- U  <- rep(NA,T1 + K.m)
  U.init <- rep(0,T1 + K.m)
  for (s in (1:(K.m - 1))) {
    lam.star[s] <- exp(L[s]) * sum(w*I.prop[s + ((K.w - 1):0)])
    ## conditional mean of I_{s+K.w} given the past
    if (obs_model == "poisson") {
      U[s] <- rpois(1, u.end[s]*lam.star[s])
      U.init[s] <- rpois(1, u.init[s]*lam.star[s])
    } else {
      p.nb <- (b[s]*lam.star[s] + gamma)/(lam.star[s] + gamma)
      U.tot <- rnbinom(1, size=B.prop[s] + gamma, prob=p.nb)
      u.sum <- u.end[s] + u.init[s]
      if (u.sum > 0) {
        U[s] <- rbinom(1, U.tot, u.end[s]/u.sum)
      } else {
        U[s] <- 0
      }
      U.init[s] <- U.tot - U[s]
    }
    I.prop[s + K.w] <-  B.prop[s] + U[s] + U.init[s]
  }   
  for (s in (K.m - 1 + (1:T))) {
    lam.star[s] <- exp(L[s]) * sum(w*I.prop[s + ((K.w - 1):0)])
    ## conditional mean of I_{T+s+K.w} given the past
    if (obs_model == "poisson") {
      U[s] <- rpois(1, u.end[s]*lam.star[s])
    } else {
      p.nb <- (b[s]*lam.star[s] + gamma)/(lam.star[s] + gamma)
      U[s] <- rnbinom(1, size=B.prop[s] + gamma, prob=p.nb)
    }
    ## infections not detected until day T
    I.prop[s + K.w] <-  B.prop[s] + U[s]
  }
  I.star <- I.prop
  B.star <- B.prop
  if (update_method == "block") {
    n.state <- T1 + K.m
    bsize <- max(1, min(block_size, n.state))
    s.start <- sample.int(n.state - bsize + 1, size=1)
    block_s <- s.start:(s.start + bsize - 1)
    block_i <- K.w + block_s
    I.star <- I
    B.star <- B
    # random-walk perturbation in log-space around current I on the selected block
    logI.block <- log(pmax(I[block_i], 1))
    I.star[block_i] <- round(exp(logI.block + rnorm(length(block_i), 0, rw_sd_logI)))
    I.star[block_i] <- pmax(I.star[block_i], 1)
    B.star[block_s] <- B.prop[block_s]
  }
  ## avoiding zeroes in the proposal
  I.star <- pmax(I.star, 1)
  lam.star <- rep(NA, T1 + K.m)
  for (s in (1:(T1 + K.m))) lam.star[s] <- sum(w*I.star[s + K.w - (1:K.w)])
  lam.star <- lam.star*exp(L)
  ## Computing parameters psi, pi.I and lam for proposing I 
  psi <- f.psi(I.star, L, D, M, w, mu.0=mu.0, iter=em.iter) 
  pi.I <- rep(0, T)
  for (r in (1:T)) pi.I[r] <- sum((psi*M[, r])[r + K.m - (1:K.m)])
  lam <- rep(NA, T1 + K.m)
  for (s in (1:(T1 + K.m))) lam[s] <- sum(w*I[s + K.w - (1:K.w)])
  lam <- lam*exp(L)
  ## computing acceptance ratio
  ## ``0 * log(0/0)`` evaluates to NaN in R.  Zero-count terms have a
  ## well-defined contribution of zero, so evaluate weighted log-ratios only
  ## where the corresponding count is positive.  This is important for short
  ## or near-extinct simulated epidemics, and keeps Poisson and NegBin fits
  ## numerically aligned with the Python simulator.
  weighted_log_ratio <- function(weight, numerator, denominator) {
    keep <- weight > 0
    result <- rep(0, length(weight))
    if (any(keep)) {
      index <- which(keep)
      n <- numerator[keep]
      d <- denominator[keep]
      both_zero <- n == 0 & d == 0
      result[index[!both_zero]] <- log(n[!both_zero] / d[!both_zero])
    }
    sum(weight * result)
  }
  if (obs_model == "poisson") {
    p.q.star <- weighted_log_ratio(B.star, lam.star, psi.star) - sum(b*lam.star)
    p.q.I <- weighted_log_ratio(B, lam, psi) - sum(b*lam)
  } else {
    p.q.star <- sum(dnbinom(B.star, size=gamma, prob=gamma/(b*lam.star + gamma), log=TRUE) -
                      dpois(B.star, b*psi.star, log=TRUE))
    p.q.I <- sum(dnbinom(B, size=gamma, prob=gamma/(b*lam + gamma), log=TRUE) -
                   dpois(B, b*psi, log=TRUE))
  }
  q.D <- weighted_log_ratio(D, pi.star, pi.I)
  acc <- p.q.star - p.q.I + q.D  
  list(I.star=I.star, B.star=B.star, A.1=A[2:K.m,1], acc=acc)
}

f.psi <- function(I, L, D, M, w, mu.0, iter=1, lambda_cap=Inf) {
  ## computing the parameter psi[1:(K.m+T-1)] from the current value of I
  ## which is the basis for updating I
  ## First psi_s for s<1 is obtained by smoothing I whereas for s>0
  ## psi_s is set to exp(L_s) \sum_k w_k psi_{s-k}.
  ## Then one or more EM-steps are made which take D into account.
  ## Author: Fabio Sigrist, HRK, 01.04.2022
  T <- length(D)
  T1 <- T-1
  K.w <- length(w)
  K.m <- length(I) - T1 - K.w
  psi <- rep(NA,K.w+K.m+T1)
  psi[1:K.w] <- smooth.spline(1:(K.m+K.w+3),sqrt(I[1:(K.m+K.w+3)]),
                              df=5)$y[1:K.w]^2
  for  (s in 1:(T1+K.m)) psi[K.w+s] <- renewal_intensity(sum(w*psi[K.w+s-(1:K.w)]),L[s],lambda_cap)
  psi <- psi[(K.w+1):(T1+K.m+K.w)]
  psi <- f.EM(D,M,em.iter=iter,psi)$psi[,iter+1]
  psi
}

build.L.prior <- function(nL, latent_prior=c("rw", "ar1"), sigma=1.5,
                          tau=0.02, phi=0.95, innovation_sigma=0.08,
                          mu=NULL) {
  ## Return the Gaussian-prior precision Q and mean vector for L.
  ## The AR(1) prior is stationary around a possibly time-varying deterministic
  ## mean: L_t - mu_t = phi * (L_{t-1} - mu_{t-1}) + eps_t.
  latent_prior <- match.arg(latent_prior)
  if (is.null(mu)) mu <- rep(0, nL)
  if (length(mu) == 1) mu <- rep(mu, nL)
  if (length(mu) != nL || any(!is.finite(mu))) {
    stop("mu must be NULL, scalar, or a finite vector with length(L)")
  }
  if (latent_prior == "rw") {
    if (!is.finite(sigma) || sigma <= 0 || !is.finite(tau) || tau <= 0) {
      stop("sigma and tau must be finite and positive for the random-walk prior")
    }
    Q <- diag(c(1, rep(2, max(nL - 2, 0)), if (nL > 1) 1 else NULL) / tau^2)
    if (nL == 1) Q <- matrix(1 / tau^2, nrow=1, ncol=1)
    Q[1, 1] <- Q[1, 1] + 1 / sigma^2
    if (nL > 1) {
      Q[cbind(1:(nL - 1), 2:nL)] <- -1 / tau^2
      Q[cbind(2:nL, 1:(nL - 1))] <- -1 / tau^2
    }
    ## The historical prior is centred at zero. Accepting mu here would silently
    ## change its meaning, so reject it explicitly.
    if (any(mu != 0)) stop("a non-zero mean is only supported for latent_prior='ar1'")
  } else {
    if (!is.finite(phi) || abs(phi) >= 1) stop("AR(1) phi must satisfy abs(phi) < 1")
    if (!is.finite(innovation_sigma) || innovation_sigma <= 0) {
      stop("AR(1) innovation_sigma must be finite and positive")
    }
    Q <- matrix(0, nrow=nL, ncol=nL)
    if (nL == 1) {
      Q[1, 1] <- (1 - phi^2) / innovation_sigma^2
    } else {
      diag(Q) <- c(1, rep(1 + phi^2, max(nL - 2, 0)), 1) / innovation_sigma^2
      Q[cbind(1:(nL - 1), 2:nL)] <- -phi / innovation_sigma^2
      Q[cbind(2:nL, 1:(nL - 1))] <- -phi / innovation_sigma^2
    }
  }
  list(Q=Q, mu=as.numeric(mu), natural=as.numeric(Q %*% mu))
}

log.L.prior <- function(L, latent_prior=c("rw", "ar1"), sigma=1.5,
                        tau=0.02, phi=0.95, innovation_sigma=0.08,
                        mu=NULL) {
  prior <- build.L.prior(length(L), latent_prior=latent_prior, sigma=sigma,
                         tau=tau, phi=phi,
                         innovation_sigma=innovation_sigma, mu=mu)
  centered <- L - prior$mu
  -0.5 * as.numeric(t(centered) %*% prior$Q %*% centered)
}

update.L <- function(L,I,w,sigma,tau,obs_model=c("poisson", "negbin"), gamma=Inf,
                     latent_prior=c("rw", "ar1"), phi=0.95,
                     innovation_sigma=0.08, mu=NULL, lambda_cap=Inf, prior=NULL) {
  ## Purpose: Updating L given I by Metropolis-Hastings
  ##          with Gaussian proposal
  ## ---------------------------------------------------------
  ## Arguments:
  ## L = current vector of log(reproduction number) (length T-1+K.m)
  ## I = current vector of infected cases (length T-1+K.m+K.w)
  ## w = infectivity profile=vector (length K.w)
  ## sigma = prior s.d of L_1, default value = 1.5
  ## tau = prior s.d of L_{s+1}-L_s, default value = 0.02
  ## --------------------------------------------------------
  ## Value: M = proposed new vector L
  ##        p.M = log p(M | I), log probability of proposed vector M
  ##        p.acc = log acceptance probability (up to truncation)
  ## Author: HRK and Fabio Sigrist, 01.04.2022
  obs_model <- match.arg(obs_model)
  latent_prior <- match.arg(latent_prior)
  if (obs_model == "negbin" && (!is.finite(gamma) || gamma <= 0)) {
    stop("For obs_model='negbin', gamma must be finite and > 0")
  }
  K.w <- length(w)
  nL <- length(L)
  kappa <- rep(NA,nL) #  = E( I_s | I_{s-(1:K.w)}, L)/R_s  under p
  for (s in (1:nL)) kappa[s] <- sum(w*I[s+K.w-(1:K.w)])
  I.obs <- I[K.w+(1:nL)]
  lam.L <- renewal_intensity(kappa,L,lambda_cap)
  if (is.null(prior)) prior <- build.L.prior(nL, latent_prior=latent_prior, sigma=sigma, tau=tau,
                         phi=phi, innovation_sigma=innovation_sigma, mu=mu)
  p.prior.L <- -0.5 * as.numeric(t(L - prior$mu) %*% prior$Q %*% (L - prior$mu))
  if (obs_model == "poisson") {
    p.L <- p.prior.L + sum(dpois(I.obs,lam.L,log=TRUE))  # capped Poisson target
  } else {
    p.L <- p.prior.L +
      sum(I.obs*L - (I.obs + gamma)*log(lam.L + gamma)) # log p(L | I), const removed
  }
  ## drawing the new proposal M
  Q.L <- prior$Q
  if (obs_model == "poisson") {
    Q <- Q.L + diag(lam.L)
    b <- prior$natural + I.obs - (1-L)*lam.L # defines the mean of the proposal
  } else {
    c1.L <- lam.L/(lam.L + gamma)
    c2.L <- gamma*lam.L/(lam.L + gamma)^2
    Q <- Q.L + diag((I.obs + gamma)*c2.L)
    b <- prior$natural + I.obs - (I.obs + gamma)*(c1.L - c2.L*L)
  }
  U <- chol(Q)
  z  <- rnorm(nL)
  M <- backsolve(U,z+backsolve(U,b,transpose=TRUE))
  q.M.L <- -0.5*sum(z^2) + sum(log(diag(U)))
  # log density for proposing the move L -> M
  ## Computing other terms needed for the acceptance probability  
  ## precision matrix Q and vector b for M instead of L
  lam.M <- renewal_intensity(kappa,M,lambda_cap)
  if (obs_model == "poisson") {
    Q <- Q + diag(lam.M - lam.L) # replacing lam.L by lam.M
    b <- b + (1 - L)*lam.L - (1 - M)*lam.M
    p.prior.M <- -0.5 * as.numeric(t(M - prior$mu) %*% prior$Q %*% (M - prior$mu))
    p.M <- p.prior.M + sum(dpois(I.obs,lam.M,log=TRUE))
    U <- chol(Q)
    z <- U%*%L - backsolve(U,b,transpose=TRUE)
  } else {
    c1.M <- lam.M/(lam.M + gamma)
    c2.M <- gamma*lam.M/(lam.M + gamma)^2
    Q <- Q.L + diag((I.obs + gamma)*c2.M)
    b.M <- prior$natural + I.obs - (I.obs + gamma)*(c1.M - c2.M*M)
    p.prior.M <- -0.5 * as.numeric(t(M - prior$mu) %*% prior$Q %*% (M - prior$mu))
    p.M <- p.prior.M + sum(I.obs*M - (I.obs + gamma)*log(lam.M + gamma))
    U <- chol(Q)
    z <- U%*%L - backsolve(U,b.M,transpose=TRUE)
  }
  q.L.M <- -0.5*sum(z^2) + sum(log(diag(U))) # log q(L | M,I)
  p.acc <- p.M - p.L + q.L.M - q.M.L
  return(list(M=M, acc=c(p.M,p.L,q.L.M,q.M.L,p.acc)))
}

simulate.m.const <- function(R, I.0, w, m, T,
                             obs_model=c("poisson", "negbin"), gamma=Inf) {
  ## Purpose: Simulate data for given reproduction numbers with
  ##          time-invariant detection probabilites
  ## -----------------------------------------------------------
  ## Arguments: 
  ## R = assumed reproduction numbers for days [1-K.m,T-1]
  ## I.0 = starting values for infections on days [1-K.m-K.w,-K.m] 
  ## w = infectivity profile=vector (length K.w)
  ## m = detection profile=vector (length K.m)
  ## T = number of observation points
  ## obs_model = model for simulating infections: "poisson" or "negbin"
  ## gamma = negative-binomial overdispersion parameter
  ## --------------------------------------------------------------
  ## Value: list with 2 entries: I.sim (length = T-1+K.m+K.w), D.sim (length = T)
  ##        The first K.w values of I.sim are equal to I.0
  ## Author: HRK, Fabio Sigrist, Date: 04.04.2022
  K.w <- length(w)
  K.m <- length(m)
  obs_model <- match.arg(obs_model)
  if (obs_model == "negbin" && (!is.finite(gamma) || gamma <= 0)) {
    stop("For obs_model='negbin', gamma must be finite and > 0")
  }
  I <- I.0
  A <- matrix(0,nrow=T+K.m-1,ncol=T-1+2*K.m)
  for (s in (1:(T+K.m-1))) {
    lambda <- R[s]*sum(w*I[s + K.w - (1:K.w)])
    I.new <- if (obs_model == "poisson") {
      rpois(1, lambda)
    } else {
      rnbinom(1, size=gamma, prob=gamma/(lambda + gamma))
    }
    I <- c(I,I.new)
    A[s,s + (1:K.m)] <- rmultinom(1,I[s+K.w],m)
  }
  D <- apply(A[,K.m+(1:T)],2,sum)
  list(I.sim=I,D.sim=D)
}

f.predict <- function(I, L, U.end, w, r.1, tau) {
  ## Purpose: predicting the values of I and L on day t and of D on day
  ##          t+1 from a sample of I_{t-1:t-K.w} L_t and U.end = U_{s,t}
  ## ------------------------------------------------------------------
  ## Arguments:
  ##     I = sample of the most recent K.w values of I, ordered backward
  ##         in time, i.e. I_{t-1} , ..., I_{t-K.w}, (dim = K.w x N)        
  ##     L = sample of the most recent value L_t (length = N)
  ##     U.end = sample of infections on day s, t + 1 - K.m <= s <= t - 1,
  ##             not detected until day t (dim = (K.m -1) x N)
  ##     w = infectivity distribution
  ##     r.1 = probability that an infection on day s not detected until
  ##           day t is detected on day t + 1, t + 1 - K.m <= s <= t - 1
  ##     tau = prior s.d. of increments of L
  ## Value: List with elements    
  ##     I.hat = sample of prediction distribution of I_t
  ##     L.hat = sample of prediction distribution of L_t
  ##     lam.D = sample of conditional mean of D_{t+1} given 
  ##             the values of the state at time t and the value L_t
  ##     D.hat = sample of D_{t+1} given the values of the state at time t
  N <- ncol(I)
  r.1 <- pmin(1, pmax(0, r.1))
  L.hat <- L + rnorm(N, 0, tau)
  lam <- exp(L.hat) * apply(I * w, 2, sum)
  I.hat <- rpois(N, lam)
  lam <- I.hat * r.1[K.m] + apply(U.end * r.1[1:(K.m-1)], 2, sum)
  D.hat <- rbinom(N, I.hat, r.1[K.m])
  for (i in 1:N) {
    D.hat[i] <- D.hat[i] + sum(rbinom(K.m-1, U.end[, i], r.1[1:(K.m-1)]))
  }
  list(I.hat=I.hat, L.hat=L.hat, lam.D=lam, D.hat=D.hat)
}

f.detect.cond <- function(m.0, T){
  ## Purpose: Computing the ((K.m+T-1) x T) matrix M of conditional
  ##   detection probabilities in the time-invariant case
  ##   P(detection on day t | infection on day s, no detection until day 0)
  ##   for 1-K.m <= s <= T-1, 1 <= t <= T 
  ## Arguments: m.0 = delay distribution (length K.m)
  ##            T = length of detection period
  ## Value: M = ((K.m-1+T) x T) matrix
  K.m <- length(m.0)
  u <- 1-cumsum(m.0)
  M <- matrix(0,nrow=T+K.m-1,ncol=T)
  for (s in (1:(K.m-1))) {
    k  <- min(s,T) # number of non-zero entries in row s
    M[s,1:k] <- m.0[K.m-s+(1:k)]/u[K.m-s]
  }
  for (s in (0:(T-1))) {
    k <- min(T-s,K.m) # number of non-zero entries in row s+K.m
    M[s+K.m,s+(1:k)] <- m.0[1:k]
  }
  M
}

f.MCMC.seq <- function(D, I, B, A.1, L, M, r.1, h, w, sigma, tau, em.iter,
                       trace=FALSE, trace_outer=FALSE, q_low = 0.05, q_up = 0.95, I.true=NULL, R.true=NULL,
                       pre_processing_window = "full_window", choose_initial_values = "plain",
                       burn.in = 50, boost.I = 10,
                       obs_model=c("poisson", "negbin"), gamma=Inf,
                       update_I_method=c("global", "block"),
                       block_size=10, rw_sd_logI=0.15) {
  ## Purpose: Sequential updating by MCMC. On input a sample is required
  ##    of I, L, the first column and the row sums B of A given D_{1:t.0}.
  ##    Then iteratively samples given D_{i+1, i+t.0} are generated by
  ##    MCMC for i=1,...,t.up, using the current sample for initialization
  ##    and for the prior of the first K.w values of I_s.  
  ##    The dimensions of I, L and B remain constant. 
  ## Arguments:
  ##   D = infections on day s, 1 <= s <= t.end = t.0 + t.up
  ##   I = sample of I_s, 1 - K.m - K.w <= s <= t.0 - 1, given D_{1:t.0}
  ##       (dim = (t.0 + K.m + K.w -1) x N)
  ##   L = sample of L_s, 1 - K.m <= s <= t.0 - 1, given D_{1:t.0}
  ##       (dim = (t.0 + K.m -1) x N)
  ##   B = sample of infections on day s detected in 1:t.0 for 
  ##       1 - K.m <= s <= t.0 - 1, given D_{1:t.0} (dim = (t.0 + K.m -1) x N)
  ##   A.1 = sample of A_{s,1}; 2-K.m <= s <= 0, given D_{1:t.0}
  ##         (dim = (K.m -1) x N) (note that A_{1-K.m,1} = B_{1-K.m})
  ##   M = matrix with elements P(detection on day t | infection on day s)
  ##       for 1-K.m <= s <= t.0 - 1,  1 <= t <= t.0 ( (t.0 + K.m -1) x t.0)
  ##   r.1 = P(detection on day 1 | infection on day s, no detection until 
  ##           day 0) for 1 - K.m <= s <= 0 (length K.m)
  ##   h = number of initial values of A_{s,t.0+1} 1 - K.m <= s <= h - K.m
  ##       which are drawn ignoring D_{t.0+1}
  ## Value: List with elements
  ##   I = sample of (I_s, s in (t.up + 1 - K.m-K.w):(t.end-1) given
  ##       D_{1:t.end} ( dim = (t.0 + K.m + K.w -1) x N)
  ##   L = sample of (L_s,t.up + 1-K.m <= s <= t.end-1) given D_{1:t.end}
  ##       ( dim = (t.0 + K.m -1) x N )
  ##   B = sample of infections on day s detected in (1 + t.up):t.end for
  ##       1 + t.up - K.m <= s <= t.end - 1 given D_{1:t.end}
  ##       ( dim = t.0 + K.m -1) x N)
  ##   A.1 = sample of A_{s,1+t.up}; 2 + t.up - K.m <= s <= t.up,
  ##       given D_{1:t.end} ( dim = (K.m - 1) x N)
  ##   I.hat = sample of I_{t.end} given D_{1:t.end} (length N)
  ##   L.hat = sample of L_{t.end} given D_{1:t.end} (length N)
  ##   D.hat = sample of D_{t.end+1} given D_{1:t.end}
  ##   q1.I = empirical 5%-quantiles of I_s given D_{1:t} for
  ##       t-t.0 <= s <= t-1 and t.0 <= t <= t.end
  ##   q2.I, q3.I = same thing for  50%- and 95%-quantiles
  ##   q1.R, q2.R, q3.R = same thing for quantiles of R=exp(L)
  ##   q1.I.hat, ..., q1.R.hat,..., q1.D.hat, ... q3.D.hat =
  ##      same thing for one step predictions
  ##   n.acc.I = n.acc.L = number of accepted proposals at iteration 1:t.up
  ## --------------------------------------------------------------------
  if (!(choose_initial_values %in% c("plain", "previous_samples"))) stop("'choose_initial_values' option not supported")
  obs_model <- match.arg(obs_model)
  update_I_method <- match.arg(update_I_method)
  if (obs_model == "negbin" && (!is.finite(gamma) || gamma <= 0)) {
    stop("For obs_model='negbin', gamma must be finite and > 0")
  }
  ## Preparations
  N <- ncol(I) ## sample size
  K.w <- length(w)
  K.m  <- nrow(A.1) + 1
  if (pre_processing_window == "full_window") {
    if(length(dim(D))>1) stop("D has wrong format")
    t.end <- length(D)
  } else if (pre_processing_window == "sequential") {
    t.end <- dim(D)[1]
  } else {
    stop("preproc_method not supported")
  }
  
  i.last <- nrow(L) # last row index of L, B and M
  t.0 <- i.last + 1 - K.m # length of observation window
  t.up <- t.end - t.0 ## number of update steps 
  ## Initializing U.end = cases not detected until day t.0 and
  ## predicting next values of I, L and D
  U.end <- I[t.0 + K.w + 1:(K.m - 1), ] - B[t.0 + 1:(K.m - 1), ]
  res.pred <- f.predict(I=I[t.0 + K.m + K.w - 1:K.w, ],
                        L=L[i.last, ], U.end=U.end, w=w,
                        r.1=r.1, tau=tau)
  I.hat <- res.pred$I.hat
  L.hat <- res.pred$L.hat
  lam.D <- res.pred$lam.D 
  D.hat <- res.pred$D.hat
  ## storing of quantiles of input and 
  ## reserving storage space for further quantiles
  q1.I <- q2.I <- q3.I <- matrix(NA, nrow = t.end + K.m - 1 , ncol = t.up +1)
  nt_I <- t.0 - 1 + K.m
  q1.I[1:nt_I, 1] <- apply(tail(I, c(nt_I, NA)), 1, quantile, probs=q_low)
  q2.I[1:nt_I, 1] <- apply(tail(I, c(nt_I, NA)), 1, quantile, probs=0.5)
  q3.I[1:nt_I, 1] <- apply(tail(I, c(nt_I, NA)), 1, quantile, probs=q_up)
  q1.R <- q2.R <- q3.R <- matrix(NA, nrow = t.end - 1, ncol = t.up +1)
  nt_R <- t.0 - 1
  q1.R[1:nt_R, 1] <- exp(apply(tail(L, c(nt_R, NA)), 1, quantile, probs=q_low))
  q2.R[1:nt_R, 1] <- exp(apply(tail(L, c(nt_R, NA)), 1, quantile, probs=0.5))
  q3.R[1:nt_R, 1] <- exp(apply(tail(L, c(nt_R, NA)), 1, quantile, probs=q_up))
  ind_obs_R <- (K.m+1):(K.m+nt_R)
  
  q1.D.hat <- q2.D.hat <- q3.D.hat <- rep(NA, t.up + 1)
  q1.D.hat[1] <- quantile(D.hat, probs=q_low)
  q2.D.hat[1] <- quantile(D.hat, probs=0.5)
  q3.D.hat[1] <- quantile(D.hat, probs=q_up)
  n.acc.I <- n.acc.L <- rep(0,t.up)  
  ## Sequential MCMC given D_{i+(1:t.0)} for i=1, ..., t.up
  for (i in 1:t.up) {
    if (trace_outer) {
      cat(".")
      if(i%%10 == 0) cat(paste0(" ",i, " / ",t.up)," ")
    }
    ## choosing detection data
    if (pre_processing_window == "full_window") {
      D_iw <- D[i + (1:t.0)]
    } else if (pre_processing_window == "sequential") {
      D_iw <- D[i + (1:t.0), i+1]
    }
    ## choosing prior mean of first K.w values of I 
    mu.0 <- apply(I[2:(K.w + 1), ], 1, mean)
    ## choosing initial values
    if (choose_initial_values == "previous_samples") {
      ## Poisson likelihood of current sample values given D_{t.0+i}
      if (pre_processing_window == "full_window") {
        omega <- - lam.D + D[t.0 + i]*log(lam.D)
      } else if (pre_processing_window == "sequential") {
        omega <- - lam.D + D[t.0 + i,i+1]*log(lam.D)
      }
      omega <- exp(omega - max(omega))
      omega <- omega/sum(omega)
      ## selecting and extending one of the current values for initializing
      j <- sample(x=1:N, size=1, prob=omega) 
      L.init <- c(L[-1, j], L.hat[j])
      I.init <- c(I[-1, j], I.hat[j])
      U <- c(U.end[ , j], I.hat[j])
      A.1 <- A.1[ , j]
      A.ext <- rep(0, K.m)
      A.ext[1:h] <- rbinom(h, U[1:h], r.1[1:h])
      if (pre_processing_window == "full_window") {
        D.adj <- D[t.0 + i] - sum(A.ext)
      } else if (pre_processing_window == "sequential") {
        D.adj <- D[t.0 + i,i+1] - sum(A.ext)
      }
      ext  <-  TRUE ##  indicator whether A.ext needs to be computed
      while (ext) {
        A.ext[-(1:h)]  <-
          rmultinom(1, D.adj, U[-(1:h)] * r.1[-(1:h)])
        ext  <-  any(U < A.ext)
      }
      B.init <- c(B[-1, j], 0) - c(A.1, rep(0, t.0)) +
        c(rep(0, t.0 - 1), A.ext)
    } else if (choose_initial_values == "plain") {
      init_val  <- get_initial_values(D=D_iw, T=t.0, K.w=K.w, K.m=K.m, w=w, M=M_seq,
                                      m.plus=rep(p.nd, K.w+K.m+t.0-1), mu.0=mu.0)
      I.init <- init_val$I
      B.init <- init_val$B
      A.1 <- init_val$A.1
      L.init <- init_val$L
    }
    ## call MCMC and extract required results
    res.gibbs  <-  f.MCMC(save.every=1, burn.in=burn.in, n.s=N-1,
                          boost.I=boost.I,  seed=17, D=D_iw,
                          I=I.init, B=B.init, A.1=A.1, L=L.init, w=w,
                          M=M, m.plus=rep(p.nd, K.w+K.m+t.0), mu.0=mu.0,
                          tau=tau, em.iter=em.iter, trace=trace,
                          obs_model=obs_model, gamma=gamma,
                          update_I_method=update_I_method,
                          block_size=block_size, rw_sd_logI=rw_sd_logI)
    I <- res.gibbs$I
    L <- res.gibbs$L
    B <- res.gibbs$B
    A.1 <- res.gibbs$A.1
    U.end <- I[t.0 + K.w + 1:(K.m - 1), ] - B[t.0 + 1:(K.m - 1), ]
    ## compute predictions of values on the next day
    res.pred <- f.predict(I=I[t.0 + K.m + K.w - 1:K.w, ], L=L[i.last, ], 
                          U.end=U.end, w=w, r.1=r.1, tau=tau)
    I.hat <- res.pred$I.hat
    L.hat <- res.pred$L.hat
    lam.D <- res.pred$lam.D
    D.hat <- res.pred$D.hat
    ## computing quantiles for output
    q1.I[i + 1:nt_I, i + 1] <- apply(tail(I,c(nt_I, NA)), 1, quantile, probs=q_low)
    q2.I[i + 1:nt_I, i + 1] <- apply(tail(I,c(nt_I, NA)), 1, quantile, probs=0.5)
    q3.I[i + 1:nt_I, i + 1] <- apply(tail(I,c(nt_I, NA)), 1, quantile, probs=q_up)
    q1.R[i + 1:nt_R, i + 1] <- exp(apply(tail(L,c(nt_R, NA)), 1, quantile, probs=q_low))
    q2.R[i + 1:nt_R, i + 1] <- exp(apply(tail(L,c(nt_R, NA)), 1, quantile, probs=0.5))
    q3.R[i + 1:nt_R, i + 1] <- exp(apply(tail(L,c(nt_R, NA)), 1, quantile, probs=q_up))
    
    ind_obs_R <- (K.m+1):(K.m+nt_R)
    
    q1.D.hat[i + 1] <- quantile(D.hat, probs=q_low)
    q2.D.hat[i + 1] <- quantile(D.hat, probs=0.5)
    q3.D.hat[i + 1] <- quantile(D.hat, probs=q_up)
    n.acc.I[i] <- res.gibbs$n.acc.I
    n.acc.L[i] <- res.gibbs$n.acc.L
  }
  list(I = I, L = L, B = B,  A.1 = A.1, I.hat = I.hat, L.hat = L.hat,
       D.hat = D.hat, q1.I = q1.I, q2.I = q2.I, q3.I = q3.I, q1.R = q1.R,
       q2.R = q2.R, q3.R = q3.R, q1.D.hat = q1.D.hat, q2.D.hat = q2.D.hat, 
       q3.D.hat = q3.D.hat, n.acc.I = n.acc.I, n.acc.L = n.acc.L)        
}
