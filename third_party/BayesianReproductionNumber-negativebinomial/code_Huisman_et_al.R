## This is an adaption (option to do different form of smoothing) of the code of Huisman et al. (2022)

## First are function definitions followed by code that does 
##    (i) estimation of infections
##    (ii) estimation of R-values
##    (iii) bootstrapping


library(tidyverse)
library(EpiEstim) # for function 'estimate_R'

###############################
## Auxiliary functions
###############################
make_ecdf_from_gammas <- function(shape, scale, numberOfSamples = 1E6) {
  #### Build empirical CDF from draws summing samples from two gamma distributions
  draws <-
    rgamma(numberOfSamples, shape = shape[1], scale = scale[1]) +
    rgamma(numberOfSamples, shape = shape[2], scale = scale[2])
  return(Vectorize(ecdf(draws)))
}

get_vector_constant_waiting_time_distr <- function(shape_incubation,
                                                   scale_incubation,
                                                   shape_onset_to_report,
                                                   scale_onset_to_report,
                                                   length_out = 200,
                                                   n_random_samples = 1E6) {
  
  F_h <- make_ecdf_from_gammas(shape = c(shape_incubation, shape_onset_to_report), scale = c(scale_incubation, scale_onset_to_report))
  
  f <- Vectorize(function(x){
    if(x < 0) {
      return(0)
    } else if(x < 0.5) {
      return(F_h(0.5))
    } else {
      return(F_h(round(x + 1E-8) + 0.5) - F_h(round(x + 1E-8) - 0.5))
    }
  })
  
  x <- 0:(length_out - 1)
  
  return(f(x))
}

get_matrix_constant_waiting_time_distr <- function(waiting_time_distr,
                                                   all_dates) {
  N <- length(all_dates)
  
  if(length(all_dates) >= length(waiting_time_distr)) {
    waiting_time_distr <- c(waiting_time_distr, rep(0, times = N - length(waiting_time_distr)))
  }
  
  delay_distribution_matrix <- matrix(0, nrow = N, ncol = N)
  for(i in 1:N) {
    delay_distribution_matrix[, i ] <-  c(rep(0, times = i - 1 ), waiting_time_distr[1:(N - i + 1)])
  }
  
  return(delay_distribution_matrix)
}

getGammaParams <- function(meanParam, sdParam){
  # find gamma parameters from mean/sd of distribution
  shapeParam <- meanParam^2 / (sdParam^2)
  scaleParam <- (sdParam^2) / meanParam
  return(list(shape = shapeParam, scale = scaleParam))
}
getSimIncidence <- function(simulation){
  
  observation_df <- simulation %>%
    dplyr::select(date, value = observations) %>%
    mutate(data_type = 'Simulated',
           source = 'ETH',
           variable = 'incidence',
           region = 'Simulated',
           country = 'Simulated',
           date_type = 'report',
           local_infection = TRUE)
  
  return(observation_df)
}

###############################
## Function for smoothing
###############################
getLOESSCases <- function(dates, count_data, days_incl = 21, degree = 1, truncation = 0) {
  # smooth time series with LOESS method
  
  if (truncation != 0) {
    dates <- dates[1:(length(dates) - truncation)]
    count_data <- count_data[1:(length(count_data) - truncation)]
  }
  
  n_points <- length(unique(dates))
  
  sel_span <- days_incl / n_points
  n_pad <- round(length(count_data) * sel_span * 0.5)
  c_data <- data.frame(value = c(rep(0, n_pad), count_data),
                       date_num = c(seq(as.numeric(dates[1]) - n_pad, as.numeric(dates[1]) - 1),
                                    as.numeric(dates)))
  # c_data <- data.frame(value = count_data, date_num = as.numeric(dates)) # without zero-padding
  
  c_data.lo <- loess(value ~ date_num, data = c_data, span = sel_span, degree = degree)
  
  smoothed <- predict(c_data.lo)
  smoothed[smoothed < 0] <- 0
  raw_smoothed_counts <- smoothed[(n_pad + 1):length(smoothed)]
  # raw_smoothed_counts <- smoothed
  normalized_smoothed_counts <-
    raw_smoothed_counts * sum(count_data, na.rm = TRUE) / sum(raw_smoothed_counts, na.rm = TRUE)
  
  if (truncation != 0) {
    normalized_smoothed_counts <- append(normalized_smoothed_counts, rep(NA, truncation))
  }
  return(normalized_smoothed_counts)
}

###############################
## Function for block boostrap
###############################
Block_boot_overlap_func <- function(ts, block_size){
  ### overlapping block bootstrap
  
  # get the weekdays for each position of ts
  weekdays_index <- (1:length(ts)) %% 7
  weekdays_index[which(weekdays_index==0)] <- 7
  
  ts_boot <-c()
  last_day_index <- 7
  
  ###### get the ts_boot: make sure glue wrt the correct days
  while(length(ts_boot) < length(ts)){
    start_index <- sample(1:(length(ts)-block_size+1), 1)
    sampled_index <- start_index:(start_index+block_size-1)
    sampled_weekdays <- weekdays_index[sampled_index]
    
    # make sure the day related to the first sample is after the previous ts_boot
    first_day_index <- which(sampled_weekdays==last_day_index)[1] + 1
    ts_boot_index <- sampled_index[first_day_index:block_size]
    
    last_day_index <- tail(weekdays_index[ts_boot_index],1)
    
    ts_boot <- c(ts_boot, ts[ts_boot_index])
  }
  
  # take the same length as previous ts
  ts_boot <- ts_boot[1:length(ts)]
  
  return(ts_boot)
}

###############################
## Functions for infection values estimation ("deconvolution")
###############################
iterate_RL <- function(
    initial_estimate,
    original_incidence,
    delay_distribution_matrix,
    threshold_chi_squared = 1,
    max_iterations = 100,
    max_delay,
    verbose = FALSE) {
  
  current_estimate <- initial_estimate
  N <- length(current_estimate)
  N0 <- N - max_delay
  chi_squared <- Inf
  count <- 1
  
  delay_distribution_matrix <- delay_distribution_matrix[1:length(current_estimate), 1:length(current_estimate)]
  truncated_delay_distribution_matrix <- delay_distribution_matrix[(1 + max_delay):NROW(delay_distribution_matrix),, drop = F]
  
  Q_vector <- apply(truncated_delay_distribution_matrix, MARGIN = 2, sum)
  
  while(chi_squared > threshold_chi_squared & count <= max_iterations) {
    
    if (verbose) {
      cat("\t\tStep: ", count, " - Chi squared: ", chi_squared, "\n")
    }
    
    E <- as.vector(delay_distribution_matrix %*% current_estimate)
    B <- replace_na(original_incidence/E, 0)
    
    current_estimate <- current_estimate / Q_vector *  as.vector(crossprod(B, delay_distribution_matrix))
    current_estimate <- replace_na(current_estimate, 0)
    
    chi_squared <- 1/N0 * sum((E[(max_delay + 1): length(E)] - original_incidence[(max_delay + 1) : length(original_incidence)])^2/E[(max_delay + 1): length(E)], na.rm = TRUE)
    count <- count + 1
  }
  
  return(current_estimate)
}

do_deconvolution <- function(
    incidence_data,
    days_further_in_the_past = 30,
    verbose = FALSE,
    delay_distribution_matrix,
    initial_delta,
    max_iterations = 100
) {
  
  # use mode of 'constant_delay_distribution'. -1 because indices are offset by one as the delay can be 0.
  
  first_guess_delay <- initial_delta
  
  if (verbose) {
    cat("\tDelay on first guess: ", first_guess_delay, "\n")
  }
  
  first_recorded_incidence <-  with(filter(incidence_data, cumsum(value) > 0), value[which.min(date)])
  last_recorded_incidence <- with(incidence_data, value[which.max(date)])
  
  minimal_date <- min(incidence_data$date) - days_further_in_the_past
  maximal_date <- max(incidence_data$date)
  
  first_guess <- incidence_data %>%
    mutate(date = date - first_guess_delay) %>%
    complete(date = seq.Date(minimal_date, min(date), by = "days"),
             fill = list(value = first_recorded_incidence)) %>% # left-pad with first recorded value
    complete(date = seq.Date(max(date), maximal_date, by = "days"),
             fill = list(value = last_recorded_incidence)) %>% # right-pad with last recorded value
    arrange(date) %>% 
    filter(date >=  minimal_date)
  
  original_incidence <- incidence_data %>% 
    complete(date = seq.Date(minimal_date, maximal_date, by = "days"),
             fill = list(value = 0)) %>% 
    pull(value)
  
  final_estimate <- iterate_RL(
    first_guess$value,
    original_incidence,
    delay_distribution_matrix = delay_distribution_matrix,
    max_delay = days_further_in_the_past,
    max_iterations = max_iterations,
    verbose = verbose)
  
  deconvolved_dates <- first_guess %>% pull(date)
  
  result <- tibble(date = deconvolved_dates, value = final_estimate)
  
  result <- result %>%
    filter(date <= maximal_date - first_guess_delay)
  
  return(result)
}

get_infection_incidence_by_deconvolution <- function(
    data_subset,
    constant_delay_distribution,
    constant_delay_distribution_incubation = c(),
    is_onset_data = F,
    is_local_cases = TRUE,
    smooth_incidence = TRUE,
    smooth_para_deConv,
    empirical_delays  = tibble(),
    n_bootstrap = 5,
    days_further_in_the_past = 30,
    days_further_in_the_past_incubation = 5,
    max_iterations = 100,
    verbose = FALSE) {
  
  #TODO make the days_further_in_the_past type specific
  
  if(nrow(data_subset) == 0) {
    return(tibble())
  }
  
  data_type_subset <- unique(data_subset$data_type)[1]
  
  # exclude leading zeroes
  data_subset <- data_subset %>%
    arrange(date) %>%
    filter(cumsum(value) > 0)
  
  if(nrow(data_subset) == 0) {
    return(tibble())
  }
  
  minimal_date <- min(data_subset$date) - days_further_in_the_past
  maximal_date <- max(data_subset$date)
  all_dates <- seq(minimal_date, maximal_date, by = "days")
  
  is_empirical = (nrow(empirical_delays) > 0)
  
  if( is_onset_data ) {
    delay_distribution_matrix_incubation <- get_matrix_constant_waiting_time_distr(
      constant_delay_distribution_incubation,
      all_dates)
    
    initial_delta_incubation <- min(which(cumsum(constant_delay_distribution_incubation) > 0.5)) - 1 # take median value (-1 because index 1 corresponds to zero days)
  } else {
    if(is_empirical) { 
      delay_distribution_matrix_onset_to_report <- get_matrix_empirical_waiting_time_distr(
        empirical_delays,
        all_dates[(days_further_in_the_past_incubation + 1):length(all_dates)])
      
      delay_distribution_matrix_incubation <- get_matrix_constant_waiting_time_distr(
        constant_delay_distribution_incubation,
        all_dates)
      
      initial_delta_incubation <- min(which(cumsum(constant_delay_distribution_incubation) > 0.5)) - 1 # take median value (-1 because index 1 corresponds to zero days)
      initial_delta_report <-  median(empirical_delays$delay, na.rm = TRUE)
    } else {
      delay_distribution_matrix <- get_matrix_constant_waiting_time_distr(
        constant_delay_distribution,
        all_dates)
      
      ## COMMENT_FABIO: this implies that I is calculated only for $t \leq T-10$ 
      initial_delta <- min(which(cumsum(constant_delay_distribution) > 0.5)) - 1 # take median value (-1 because index 1 corresponds to zero days)
    }
  }
  
  results <- list(tibble())
  
  for (bootstrap_replicate_i in 0:n_bootstrap) {
    
    if (verbose) {
      cat("    Bootstrap replicate: ", bootstrap_replicate_i, "\n")
    }
    
    if (bootstrap_replicate_i == 0) {
      time_series <- data_subset
    } else {
      time_series <- get_bootstrap_replicate(data_subset)
    }
    
    ### add option 2: smoothing at log-scale 
    # if (smooth_incidence == "smooth-on-log-scale") {
    #   
    #   smoothed_incidence_data_log <- time_series %>%
    #     complete(date = seq.Date(min(date), max(date), by = "days"), fill = list(value = 0)) %>% 
    #     mutate(value = getLOESSCases(dates = date, count_data = ifelse(value>0, log(value), 0)  ))     # using default 21 days for smoothing parameter
    #   
    #   smoothed_incidence_data <- smoothed_incidence_data_log
    #   smoothed_incidence_data$value <- ifelse(smoothed_incidence_data_log$value>0, exp(smoothed_incidence_data_log$value), 0)
    #   
    #   raw_total_incidence <- sum(time_series$value, na.rm = TRUE)
    #   smoothed_total_incidence <- sum(smoothed_incidence_data$value, na.rm = TRUE)
    #   
    #   if (smoothed_total_incidence > 0) {
    #     smoothed_incidence_data <- smoothed_incidence_data %>%
    #       mutate(value = value * raw_total_incidence / smoothed_total_incidence)
    #   }
    # }
    
    if (smooth_incidence) {
      smoothed_incidence_data <- time_series %>%
        complete(date = seq.Date(min(date), max(date), by = "days"), fill = list(value = 0)) %>% 
        mutate(value = getLOESSCases(dates = date, count_data = value, days_incl = smooth_para_deConv))
      
      raw_total_incidence <- sum(time_series$value, na.rm = TRUE)
      smoothed_total_incidence <- sum(smoothed_incidence_data$value, na.rm = TRUE)
      
      if (smoothed_total_incidence > 0) {
        smoothed_incidence_data <- smoothed_incidence_data %>%
          mutate(value = value * raw_total_incidence / smoothed_total_incidence)
      }
    } 
    if (!smooth_incidence){
      smoothed_incidence_data <- time_series  %>%
        complete(date = seq.Date(min(date), max(date), by = "days"), fill = list(value = 0))
    }
    
    ##############
    
    if (is_onset_data) {
      deconvolved_infections <-  do_deconvolution(smoothed_incidence_data,
                                                  delay_distribution_matrix = delay_distribution_matrix_incubation,
                                                  days_further_in_the_past = days_further_in_the_past,
                                                  initial_delta = initial_delta_incubation,
                                                  max_iterations = max_iterations,
                                                  verbose = verbose)
    } else {
      if(is_empirical) {
        # perform the deconvolution in two steps
        deconvolved_symptom_onsets <- do_deconvolution(smoothed_incidence_data,
                                                       delay_distribution_matrix = delay_distribution_matrix_onset_to_report,
                                                       days_further_in_the_past = days_further_in_the_past - days_further_in_the_past_incubation,
                                                       initial_delta = initial_delta_report,
                                                       max_iterations = max_iterations,
                                                       verbose = verbose)
        
        deconvolved_infections <- do_deconvolution(deconvolved_symptom_onsets,
                                                   delay_distribution_matrix = delay_distribution_matrix_incubation,
                                                   days_further_in_the_past = days_further_in_the_past_incubation,
                                                   initial_delta = initial_delta_incubation,
                                                   max_iterations = max_iterations,
                                                   verbose = verbose)
      } else {
        deconvolved_infections <-  do_deconvolution(smoothed_incidence_data,
                                                    delay_distribution_matrix = delay_distribution_matrix,
                                                    days_further_in_the_past = days_further_in_the_past,
                                                    initial_delta = initial_delta,
                                                    max_iterations = max_iterations,
                                                    verbose = verbose)
      }
    }
    
    ## COMMENT_FABIO: this implies that I is calculated only for $-4 \leq t \leq T-10$ 
    deconvolved_infections <- deconvolved_infections %>% slice((days_further_in_the_past -5 + 1):n())
    
    data_type_name <- paste0("infection_", data_type_subset)
    
    ## dataframe containing results
    deconvolved_infections <- tibble(
      date = deconvolved_infections$date,
      region = unique(time_series$region)[1],
      country = unique(time_series$country)[1],
      source = unique(time_series$source)[1],
      local_infection = is_local_cases,
      data_type = data_type_name,
      replicate = bootstrap_replicate_i,
      value = deconvolved_infections$value
    )
    
    results <- c(results, list(deconvolved_infections))
  }
  
  return(bind_rows(results))
}

###############################
## Functions for R-value estimation
###############################
getIntervalEnds <- function(
    interval_ends,
    region_i,
    swissRegions = c("LIE", "AG", "AI", "AR", "BE", "BL", "BS", "FR", "GE", "GL",
                     "GR", "grR Central Switzerland", "grR Eastern Switzerland",
                     "grR Espace Mittelland", "grR Lake Geneva Region", "grR Northwestern Switzerland",
                     "grR Ticino", "grR Zurich", "JU", "LU", "NE", "NW", "OW", "SG",
                     "SH", "SO", "SZ", "TG", "TI", "UR", "VD", "VS", "ZG", "ZH")) {
  ## Intervention Dates for the European countries
  
  if ("data.frame" %in% class(interval_ends)) {
    if (region_i %in% swissRegions) {
      region_i <- "CHE"
    }
    
    # in Re estimation, the interval starts on interval_end + 1
    # so the intervention start dates need to be shifted to -1
    interventionDataSubset <- interval_ends %>%
      mutate(shift_date = as_date(ifelse(type == "end", date, date - 1))) %>%
      filter(region == region_i,
             measure != "testing",
             shift_date != "9999-01-01")
    
    region_interval_ends <- sort(unique(pull(interventionDataSubset, "shift_date")))
    
  } else {
    region_interval_ends <- interval_ends
  }
  if (length(region_interval_ends) < 1) {
    region_interval_ends <- c(Sys.Date())
  }
  return(region_interval_ends)
}

addCustomIntervalEnds <- function(region_interval_ends,
                                  additional_interval_ends,
                                  region_i,
                                  data_type_i,
                                  swissRegions = c("LIE", "AG", "AI", "AR", "BE", "BL", "BS", "FR", "GE", "GL",
                                                   "GR", "grR Central Switzerland", "grR Eastern Switzerland",
                                                   "grR Espace Mittelland", "grR Lake Geneva Region", "grR Northwestern Switzerland",
                                                   "grR Ticino", "grR Zurich", "JU", "LU", "NE", "NW", "OW", "SG",
                                                   "SH", "SO", "SZ", "TG", "TI", "UR", "VD", "VS", "ZG", "ZH")) {
  
  if (region_i %in% swissRegions) {
    region_i <- "CHE"
  }
  interventionDataSubset <- additional_interval_ends %>%
    filter(region == region_i &
             (data_type == data_type_i | data_type == "all"))
  
  all_interval_ends <- sort(unique(c(region_interval_ends, pull(interventionDataSubset, "date"))))
  return(all_interval_ends)
}

estimateRe <- function(
    dates,
    incidenceData,
    estimateOffsetting = 10,
    rightTruncation = 0,
    leftTruncation = 5,
    method = "Cori",
    variationType = "slidingWindow",
    interval_ends = c("2020-03-13", "2020-03-16", "2020-03-20"),
    minimumCumul = 5,
    windowLength= 4,
    mean_si = 4.8,
    std_si  = 2.3) {
  ### Apply EpiEstim R estimation method to 'incidenceData' timeseries with 'dates' the dates associated
  ##
  ## 'estimateOffsetting' is the number of days the estimates are to be shifted towards the past
  ##    (to account for delay between infection and testing/hospitalization/death..)
  ## 'ledtTruncation' is the number of days of estimates that should be ignored at the start of the time series
  ## 'method' takes value either 'Cori' or  'WallingaTeunis'. 'Cori' is the classic EpiEstim R(t) method, 'WallingaTeunis'
  ##    is the method by Wallinga and Teunis (also implemented in EpiEstim)
  ## 'minimumCumul' is the minimum cumulative count the incidence data needs to reach before the first Re estimate is
  ##    attempted (if too low, EpiEstim can crash)
  ## 'windowLength' is the size of the sliding window used in EpiEstim
  ## 'mean_si' and 'std_si' are the mean and SD of the serial interval distribution used by EpiEstim
  
  offset <- 1
  cumulativeIncidence <- 0
  while (cumulativeIncidence < minimumCumul) {
    if (offset > nrow(incidenceData)) {
      return(data.frame(date = c(), variable = c(), value = c(), estimate_type = c()))
    }
    cumulativeIncidence <- cumulativeIncidence + incidenceData[offset, 1]
    offset <- offset + 1
  }
  
  ## offset needs to be at least two for EpiEstim
  offset <- max(2, offset)
  
  rightBound <- nrow(incidenceData) - (windowLength - 1)
  
  if (rightBound < offset) { ## no valid data point, return empty estimate
    return(data.frame(date = c(), variable = c(), value = c(), estimate_type = c()))
  }
  
  ## generate start and end bounds for Re estimates
  if (variationType == "step") {
    
    # index in incidenceData that corresponds to the interval_end date
    interval_end_indices <- sapply(
      interval_ends,
      function(x) {
        which(dates == as.Date(x))[1]
      }
    )
    
    #starts and end indices of the intervals (numeric vector)
    # t_start = interval_end + 1
    t_start <- c(offset, na.omit(interval_end_indices) + 1)
    t_end <- c(na.omit(interval_end_indices), nrow(incidenceData))
    
    if (offset >= nrow(incidenceData)) {
      return(data.frame(date = c(), variable = c(), value = c(), estimate_type = c()))
    }
    
    # remove intervals if the offset is greater than the
    # end of the interval
    while (offset > t_end[1]) {
      t_start <- t_start[-1]
      t_start[1] <- offset
      t_end <- t_end[-1]
    }
    
    # make sure there are no intervals beyond the length of the data
    while (t_start[length(t_start)] >= nrow(incidenceData)) {
      t_end <- t_end[-length(t_end)]
      t_start <- t_start[-length(t_start)]
    }
    
    outputDates <- dates[t_start[1]:t_end[length(t_end)]]
    
  } else if (variationType == "slidingWindow") {
    # computation intervals corresponding to every position of the
    # sliding window
    t_start <- seq(offset, rightBound)
    t_end <- t_start + windowLength - 1
    outputDates <- dates[t_end]
  } else {
    print("Unknown time variation.")
    return(data.frame(date = c(), variable = c(), value = c(), estimate_type = c()))
  }
  
  ## offset dates to account for delay between infection and recorded event (testing, hospitalization, death...)
  outputDates <- outputDates - estimateOffsetting
  
  if (method == "Cori") {
    R_instantaneous <- estimate_R(
      incidenceData,
      method = "parametric_si",
      config = make_config(
        list(
          mean_si = mean_si,
          std_si = std_si,
          t_start = t_start,
          t_end = t_end,
          mean_prior = 1)
      )
    )
  } else if (method == "WallingaTeunis") {
    R_instantaneous <- wallinga_teunis(
      incidenceData,
      method = "parametric_si",
      config = list(
        mean_si = mean_si, std_si = std_si,
        t_start = t_start,
        t_end = t_end,
        n_sim = 10)
    )
  } else {
    print("Unknown estimation method")
    return(data.frame(date = c(), variable = c(), value = c(), estimate_type = c()))
  }
  
  if (variationType == "step") {
    R_mean <- unlist(lapply(seq_along(t_start),
                            function(x) {
                              rep(R_instantaneous$R$`Mean(R)`[x], t_end[x] - t_start[x] + 1)
                            }
    ))
    R_highHPD <- unlist(lapply(seq_along(t_start),
                               function(x) {
                                 rep(R_instantaneous$R$`Quantile.0.975(R)`[x], t_end[x] - t_start[x] + 1)
                               }
    ))
    R_lowHPD <- unlist(lapply(seq_along(t_start),
                              function(x) {
                                rep(R_instantaneous$R$`Quantile.0.025(R)`[x], t_end[x] - t_start[x] + 1)
                              }
    ))
  } else {
    
    R_mean <- R_instantaneous$R$`Mean(R)`
    R_highHPD <- R_instantaneous$R$`Quantile.0.975(R)`
    R_lowHPD <- R_instantaneous$R$`Quantile.0.025(R)`
    
    ### sample R from posterior. 
    #R_sample <- sample_posterior_R(R_instantaneous, n=length(R_mean), window = 1:length(R_mean))
    
    # save(R_instantaneous, file = "SimulatedSetting/R_instantaneous.RData")
    
  }
  
  if (rightTruncation > 0) {
    if (rightTruncation >= length(outputDates)) {
      return(data.frame(date = c(), variable = c(), value = c(), estimate_type = c()))
    }
    originalLength <- length(outputDates)
    outputDates <- outputDates[-seq(originalLength, by = -1, length.out = rightTruncation)]
    
    R_mean <- R_mean[-seq(originalLength, by = -1, length.out = rightTruncation)]
    R_highHPD <- R_highHPD[-seq(originalLength, by = -1, length.out = rightTruncation)]
    R_lowHPD <- R_lowHPD[-seq(originalLength, by = -1, length.out = rightTruncation)]
    
    # Ask: ok to put it here?
    # R_sample <- R_sample[-seq(originalLength, by = -1, length.out = rightTruncation)]
  }
  
  if (leftTruncation > 0) {
    if (leftTruncation >= length(outputDates)) {
      return(data.frame(date = c(), variable = c(), value = c(), estimate_type = c()))
    }
    originalLength <- length(outputDates)
    outputDates <- outputDates[-seq(1, leftTruncation)]
    
    R_mean <- R_mean[-seq(1, leftTruncation)]
    R_highHPD <- R_highHPD[-seq(1, leftTruncation)]
    R_lowHPD <- R_lowHPD[-seq(1, leftTruncation)]
    
    # Ask: ok to put it here?
    #R_sample <- R_sample[-seq(1, leftTruncation)]
  }
  
  result <- data.frame(
    date = outputDates,
    R_mean = R_mean,
    R_highHPD = R_highHPD,
    R_lowHPD = R_lowHPD)
  #R_sample = R_sample)
  
  result <- reshape2::melt(result, id.vars = "date")
  colnames(result) <- c("date", "variable", "value")
  result$estimate_type <- paste0(method, "_", variationType)
  
  return(result)
}

doReEstimation <- function(
    data_subset,
    slidingWindow = 1,
    methods,
    variationTypes,
    interval_ends = c("2020-04-01"),
    delays,
    truncations) {
  
  end_result <-  data.frame()
  
  for (method_i in methods) {
    for (variation_i in variationTypes) {
      
      if(nrow(data_subset %>% filter(local_infection == F)) > 0) {
        incidence_data_local <- data_subset %>% filter(local_infection == TRUE) %>% pull(value)
        incidence_data_import <- data_subset %>% filter(local_infection == FALSE) %>% pull(value)
        
        incidence_data <- data.frame(local = incidence_data_local,
                                     imported = incidence_data_import)
      } else {
        incidence_data <- data.frame(I = data_subset %>% filter(local_infection == TRUE) %>% pull(value))
      }
      
      dates <- data_subset %>% filter(local_infection == TRUE) %>% pull(date)
      
      offsetting <- delays[method_i]
      
      leftTrunc <- truncations$left[method_i]
      rightTrunc <- truncations$right[method_i]
      
      result <- estimateRe(
        dates = dates,
        incidenceData = incidence_data,
        windowLength =  slidingWindow,
        estimateOffsetting = offsetting,
        rightTruncation = rightTrunc,
        leftTruncation = leftTrunc,
        method = method_i,
        variationType = variation_i,
        interval_ends = interval_ends)
      if (nrow(result) > 0) {
        result$region <- unique(data_subset$region)[1]
        result$country <- unique(data_subset$country)[1]
        result$source <- unique(data_subset$source)[1]
        result$data_type <- unique(data_subset$data_type)[1]
        result$replicate <- unique(data_subset$replicate)[1]
        ## need to reorder columns in 'results' dataframe to do the same as in data
        result <- result[, c(
          "date", "region", "country", "source", "data_type", "estimate_type",
          "replicate", "value", "variable")]
        end_result <- bind_rows(end_result, result)
      }
    }
  }
  
  return(end_result)
}

doAllReEstimations <- function(
    data,
    slidingWindow = 3,
    methods = c("Cori", "WallingaTeunis"),
    variationTypes = c("step", "slidingWindow"),
    all_delays,
    truncations,
    interval_ends = c("2020-04-01"),
    additional_interval_ends,
    trace=FALSE,
    ...) {
  ## Perform R(t) estimations with EpiEstim on each 'region' of the data, with each 'method' and on each 'data_type'
  ## 'region' is the geographical region
  ## 'data_type' can be 'confirmed' for confirmed cases, 'deaths' for fatalities,
  ##    'hospitalized' for hospitalization data directly from hospitals (not via openZH here)
  
  results_list <- list()
  
  for (source_i in unique(data$source)) {
    if (trace) cat("estimating Re for data source: ", source_i, "...\n")
    for (region_i in unique(data$region)) {
      if (trace) cat("  Region: ", region_i, "\n")
      
      ## take region specific interval_ends
      region_interval_ends <- getIntervalEnds(interval_ends, region_i, ...)
      
      ## Run EpiEstim
      for (data_type_i in unique(data$data_type)) {
        subset_data <- data %>% filter(region == region_i & source == source_i & data_type == data_type_i)
        if (nrow(subset_data) == 0) {
          next
        }
        if (trace) cat("    Data type: ", data_type_i, "\n")
        
        delay_i <- all_delays[[data_type_i]]
        all_interval_ends <- addCustomIntervalEnds(region_interval_ends,
                                                   additional_interval_ends,
                                                   region_i,
                                                   data_type_i)
        
        for (replicate_i in unique(unique(subset_data$replicate))) {
          subset_data_rep <- subset(subset_data, subset_data$replicate == replicate_i)
          results_list <- c(results_list,
                            list(
                              doReEstimation(
                                subset_data_rep,
                                slidingWindow = slidingWindow,
                                methods = methods,
                                variationTypes = variationTypes,
                                interval_ends = all_interval_ends,
                                delays = delay_i,
                                truncations = truncations
                              )
                            )
          )
        }
      }
    }
  }
  
  return(bind_rows(results_list))
}

###############################
## Function that combines estimation of infections and R-values
###############################
Get_allRe_func <- function(data_obs, IncubationParams, OnsetToCountParams,
                           smooth_para_deConv,
                           timevarying = FALSE, 
                           delay = 0,
                           smooth_incidence = TRUE){
  
  # 1. estimatedInfections
  infection_df <- getSimIncidence(data_obs)
  
  constant_delay_distributions <- list("Simulated" = get_vector_constant_waiting_time_distr(
    IncubationParams$shape, IncubationParams$scale,
    OnsetToCountParams$shape, OnsetToCountParams$scale),
    "Symptoms" = get_vector_constant_waiting_time_distr(
      IncubationParams$shape, IncubationParams$scale,
      0, 0))
  
  # load empirical delays
  if (timevarying){
    delays_onset_to_count <- getEmpCountDelayDist(infection_df$value, IncubationParams, OnsetToCountParams)
  } else {
    delays_onset_to_count <- tibble()  
  }
  
  ## COMMENT_FABIO: This returns I only for $-4\leq t \leq T-10$ 
  estimatedInfections <- get_infection_incidence_by_deconvolution(
    data_subset = infection_df,
    is_local_cases = TRUE,
    constant_delay_distribution = constant_delay_distributions[['Simulated']],
    constant_delay_distribution_incubation = constant_delay_distributions[["Symptoms"]],
    max_iterations = 100,
    smooth_incidence = smooth_incidence,
    smooth_para_deConv = smooth_para_deConv,
    empirical_delays = delays_onset_to_count,
    n_bootstrap = 0,
    verbose = FALSE)
  
  # 2. estimateReTS
  
  all_delays <- list("infection_Simulated" = c(Cori = delay))
  
  ## COMMENT_FABIO: This implies that another $5$ days are dropped at the beginning of the observation period 
  truncations <- list(left = c(Cori = 5), right = c(Cori = 0))
  
  rawEstimatedRe <- doAllReEstimations(
    estimatedInfections,
    slidingWindow = 3,
    #slidingWindow = 1,
    methods = "Cori",
    variationTypes = c("slidingWindow"),
    all_delays = all_delays,
    truncations = truncations,
    interval_ends = max(estimatedInfections$date),
    additional_interval_ends = data.frame(region = "Simulated",
                                          data_type = "Simulated",
                                          date = max(estimatedInfections$date)))
  
  estimatedRe <- as_tibble(rawEstimatedRe)
  
  ### return 0x0 data_frame for AI
  
  # summarisedRe <- estimatedRe %>%
  #   filter(variable == R_est_type) %>%
  #   dplyr::select(date, value)
  
  return(list(estimatedRe,estimatedInfections))
}

## Function that combines estimation and bootstrap
estimate_Huisman_method <- function(observations, date, n_boot = 100, block_size = 10,
                                    days_incl = 21,
                                    IncubationParams = getGammaParams(meanParam = 5.3, sdParam = 3.2),
                                    OnsetToCountParams = getGammaParams(5.5, 3.8),
                                    smooth_para_deConv = 21,
                                    alpha = 0.95, trace = FALSE, preproc_method="stl_mult") {
  data_obs <- data.frame(date=date, observations=observations)
  data_obs$date <- as.Date(data_obs$date)
  data_obs_maybe_smoothed <- data_obs
  if (preproc_method=="stl_add") {
    data_obs_maybe_smoothed$observations <- preproc.data.add(cases=observations, t.1=1, t.2=length(observations),
                                                             s.window=7, t.window=15)
    smooth_incidence <- FALSE
  } else if (preproc_method=="stl_mult") {
    data_obs_maybe_smoothed$observations <- preproc.data.mult(cases=observations, t.1=1, t.2=length(observations),
                                                              s.window=7, t.window=15)
    smooth_incidence <- FALSE
  } else if (preproc_method=="none") { 
    smooth_incidence <- FALSE
  } else if (preproc_method=="loess") {
    smooth_incidence <- TRUE
  } else {
    stop("preproc_method not supported")
  }
  # R_est based on the original data: used as middle point for some CI
  allRe_posterior_ori <- Get_allRe_func(data_obs=data_obs_maybe_smoothed,
                                        IncubationParams=IncubationParams,
                                        OnsetToCountParams=OnsetToCountParams,
                                        smooth_para_deConv=smooth_para_deConv,
                                        timevarying = FALSE, delay = 0, smooth_incidence=smooth_incidence)
  R_est_ori <- allRe_posterior_ori[[1]] %>% filter(variable == "R_mean") %>% dplyr::select(date, value)
  # Prepare data for bootstrap
  data_obs_log <- data_obs
  data_obs_log$log_observations <- log(data_obs_log$observations + 1)
  smoothed_incidence_data <- data_obs_log %>%
    complete(date = seq.Date(min(date), max(date), by = "days"), fill = list(log_observations = 0)) %>%
    mutate(log_loess = getLOESSCases(dates = date, count_data = log_observations, days_incl=days_incl),
           log_diff = log_observations - log_loess)
  log_diff <- smoothed_incidence_data$log_diff
  
  all_boot_R_mean <- data.frame()
  all_boot_I <- data.frame()
  for (i_huis in 1:n_boot) {
    # Create bootstrap sample
    log_diff_boot <- Block_boot_overlap_func(log_diff, block_size)
    log_smoothed_data <- smoothed_incidence_data$log_loess
    ts_boot <- exp(log_diff_boot + log_smoothed_data) - 1
    ts_boot[ts_boot<0] <- 0
    ts_boot <- round(ts_boot)
    data_obs_boot <- smoothed_incidence_data[,c(1,2)]
    if (preproc_method=="stl_add") {
      ts_boot <- preproc.data.add(cases=ts_boot, t.1=1, t.2=length(ts_boot),
                                  s.window=7, t.window=15)
    } else if (preproc_method=="stl_mult") {
      ts_boot <- preproc.data.mult(cases=ts_boot, t.1=1, t.2=length(ts_boot),
                                   s.window=7, t.window=15)
    }
    data_obs_boot$observations <- ts_boot
    # Estimate R and collect results
    allRe_posterior_boot <- Get_allRe_func(data_obs=data_obs_boot, 
                                           IncubationParams=IncubationParams,
                                           OnsetToCountParams=OnsetToCountParams,
                                           smooth_para_deConv=smooth_para_deConv,
                                           timevarying = FALSE, delay = 0, smooth_incidence=smooth_incidence)
    R_mean_boot <- allRe_posterior_boot[[1]] %>% filter(variable == "R_mean") %>% dplyr::select(date, value)
    all_boot_R_mean = bind_rows(all_boot_R_mean, R_mean_boot)
    I_boot <- allRe_posterior_boot[[2]] %>% dplyr::select(date, value)
    all_boot_I = bind_rows(all_boot_I, I_boot)
    if (trace) {
      if ( i_huis%%10 == 0) cat(".")
    }
  }
  low_quan <- (1-alpha)/2
  high_quan <- 1-(1-alpha)/2
  Summarize_boot_R_mean <- all_boot_R_mean %>% group_by(date) %>% 
    summarize( sd = sd(value), var = var(value), mean = mean(value), median = median(value), .groups = "drop")
  ### Normal CI with 'R_est_ori' as middle point
  CI_lower <- R_est_ori$value - qnorm(high_quan)*Summarize_boot_R_mean$sd
  CI_upper <- R_est_ori$value + qnorm(high_quan)*Summarize_boot_R_mean$sd
  CI_upper[CI_upper<0] <- CI_lower[CI_lower<0] <- 0
  R_est <- data.frame(mean=R_est_ori$value, ql=CI_lower, qu=CI_upper, 
                      median = Summarize_boot_R_mean$median, date=R_est_ori$date)
  # Infections
  # use analogous bootstrap confidence intervals for I as for R
  #       (Huisman et al. do not calculate confidence intervals for I)
  I_est <- all_boot_I %>% group_by(date) %>% 
    summarize( ql = quantile(value,probs=low_quan), qu = quantile(value,probs=high_quan), 
               mean = mean(value), median = quantile(value, probs=0.5), .groups = "drop")
  return(list(R_est=R_est,I_est=I_est))
}
