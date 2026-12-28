# Adapted from Hans Künsch and Fabio Sigrist. See SOURCE.md for attribution.
# Experiment 05 only. One random-walk fit per 42-day Swiss window.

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

get_D_mu.0 <- function(cases, t.1, t.2, K.w, K.m) {
  D <- preproc.data.mult(cases, t.1, t.2, s.window="periodic", t.window=15)
  ## Prior means of I for K days before the start of the observation window
  weekday <- apply(matrix(cases[t.1-(K.m:1)],nrow=7,ncol=4),1,mean) # weekday means
  weekday <- weekday - mean(weekday) # weekday effects
  mu <- cases[t.1-(K.m:1)] - rep(weekday,4) # weekday effects removed
  mu.0 <- rep(mean(tail(mu,n=7)),K.w)
  return (list(D=D, mu.0=mu.0))
}

# One window. Preserve the original storage order, including the last warm-up draw.
fit_window <- function(save.every=1, burn.in=50, n.s=1000, boost.I=1, seed,
                       D, I, B, A.1, L, w, M, m.plus, mu.0,
                       sigma=1.5, tau, em.iter=1, trace=FALSE) {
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
  ## Gibbs iterations
  for (i in (1:iter)) {
    L.n <- update_window_L(L, I, w, sigma, tau)
    if (log(runif(1)) < L.n$acc[5]) {
      L <- L.n$M
      n.acc.L <- n.acc.L + 1
    }
    for (j in (1:boost.I)) {
      I.n <- update_window_I(I=I, B=B, D=D, L=L, w=w, M=M, b=b,
                      u.init=u.init, u.end=u.end, mu.0=mu.0,
                      em.iter=em.iter)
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

# The window calculation tracks undetected cases at both ends separately.
update_window_I <- function(I, B, D, L, w, M, b, u.init, u.end, mu.0, em.iter) {
  T <- length(D)
  T1 <- T-1
  K.w <- length(w)
  K.m <- length(I) - T1 - K.w
  ## computing psi.star for the new proposal I.star, given I
  psi.star <- proposal_means(I, L, D, M, w, em.iter, window_intensity)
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
    U[s] <- rpois(1, u.end[s]*lam.star[s])
    U.init[s] <- rpois(1, u.init[s]*lam.star[s])
    I.prop[s + K.w] <-  B.prop[s] + U[s] + U.init[s]
  }
  for (s in (K.m - 1 + (1:T))) {
    lam.star[s] <- exp(L[s]) * sum(w*I.prop[s + ((K.w - 1):0)])
    ## conditional mean of I_{T+s+K.w} given the past
    U[s] <- rpois(1, u.end[s]*lam.star[s])
    ## infections not detected until day T
    I.prop[s + K.w] <-  B.prop[s] + U[s]
  }
  I.star <- I.prop
  B.star <- B.prop
  ## avoiding zeroes in the proposal
  I.star <- pmax(I.star, 1)
  lam.star <- rep(NA, T1 + K.m)
  for (s in (1:(T1 + K.m))) lam.star[s] <- sum(w*I.star[s + K.w - (1:K.w)])
  lam.star <- lam.star*exp(L)
  ## Computing parameters psi, pi.I and lam for proposing I
  psi <- proposal_means(I.star, L, D, M, w, em.iter, window_intensity)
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
  p.q.star <- weighted_log_ratio(B.star, lam.star, psi.star) - sum(b*lam.star)
  p.q.I <- weighted_log_ratio(B, lam, psi) - sum(b*lam)
  q.D <- weighted_log_ratio(D, pi.star, pi.I)
  acc <- p.q.star - p.q.I + q.D
  list(I.star=I.star, B.star=B.star, A.1=A[2:K.m,1], acc=acc)
}

window_intensity <- function(kappa, L) exp(L) * kappa

update_window_L <- function(L, I, w, sigma, tau) {
  K.w <- length(w)
  nL <- length(L)
  kappa <- rep(NA,nL) #  = E( I_s | I_{s-(1:K.w)}, L)/R_s  under p
  for (s in (1:nL)) kappa[s] <- sum(w*I[s+K.w-(1:K.w)])
  I.obs <- I[K.w+(1:nL)]
  lam.L <- kappa*exp(L)
  prior <- build.L.prior(nL, "rw", sigma=sigma, tau=tau)
  p.prior.L <- -0.5 * as.numeric(t(L - prior$mu) %*% prior$Q %*% (L - prior$mu))
  p.L <- p.prior.L + sum(I.obs*L - lam.L)  # log p(L | I)
  ## drawing the new proposal M
  Q.L <- prior$Q
  Q <- Q.L + diag(lam.L)
  b <- prior$natural + I.obs - (1-L)*lam.L # defines the mean of the proposal
  U <- chol(Q)
  z  <- rnorm(nL)
  M <- backsolve(U,z+backsolve(U,b,transpose=TRUE))
  q.M.L <- -0.5*sum(z^2) + sum(log(diag(U)))
  # log density for proposing the move L -> M
  ## Computing other terms needed for the acceptance probability
  ## precision matrix Q and vector b for M instead of L
  lam.M <- kappa*exp(M) # lambda with L replaced by M
  Q <- Q + diag(lam.M - lam.L) # replacing lam.L by lam.M
  b <- b + (1 - L)*lam.L - (1 - M)*lam.M
  p.prior.M <- -0.5 * as.numeric(t(M - prior$mu) %*% prior$Q %*% (M - prior$mu))
  p.M <- p.prior.M + sum(I.obs*M - lam.M)  # log p(M | I)
  U <- chol(Q)
  z <- U%*%L - backsolve(U,b,transpose=TRUE)
  q.L.M <- -0.5*sum(z^2) + sum(log(diag(U))) # log q(L | M,I)
  p.acc <- p.M - p.L + q.L.M - q.M.L
  return(list(M=M, acc=c(p.M,p.L,q.L.M,q.M.L,p.acc)))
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

# Move the observation window by one day, using the previous infection draws
# to initialize the next window's prior. Predictions consume the original RNG stream.
f.MCMC.seq <- function(D, I, B, A.1, L, M, r.1, w, tau, em.iter,
                       trace=FALSE, trace_outer=FALSE, q_low=.05, q_up=.95,
                       burn.in=50, boost.I=10) {
  N <- ncol(I) ## sample size
  K.w <- length(w)
  K.m  <- nrow(A.1) + 1
  t.end <- length(D)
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
    D_iw <- D[i + (1:t.0)]
    ## choosing prior mean of first K.w values of I
    mu.0 <- apply(I[2:(K.w + 1), ], 1, mean)
    ## choosing initial values
    init_val <- initial_trajectory(D_iw, w, M, mu.0)
    I.init <- init_val$I
    B.init <- init_val$B
    A.1 <- init_val$A.1
    L.init <- init_val$L
    ## call MCMC and extract required results
    res.gibbs  <-  fit_window(save.every=1, burn.in=burn.in, n.s=N-1,
                          boost.I=boost.I,  seed=17, D=D_iw,
                          I=I.init, B=B.init, A.1=A.1, L=L.init, w=w,
                          M=M, m.plus=rep(0, K.w+K.m+t.0), mu.0=mu.0,
                          tau=tau, em.iter=em.iter, trace=trace)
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
