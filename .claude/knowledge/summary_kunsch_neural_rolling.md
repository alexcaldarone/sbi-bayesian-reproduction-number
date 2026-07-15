# Kunsch--Sigrist sequential inference adapted to neural posteriors

Kunsch and Sigrist analyze a fixed moving window of detections whenever a new
observation arrives. They rerun their window MCMC rather than stitching draws from
adjacent windows. Because estimates near the new left boundary can disagree with
older estimates, they recommend replacing results only in the later half of each
window and retaining earlier posterior quantiles elsewhere.

The neural implementation uses the same statistical contract. Four fixed-width
amortized posteriors are trained on aligned crops from long parent epidemics. At
inference, each new 42-day window supplies posterior samples on 69 latent days,
but only its final 21 latent-day marginals overwrite the global result. The first
window initializes the unavoidable warm-start region and the final window supplies
the current nowcast region.

The arbitrary-length result stores samples by day and source-window metadata.
Columns across days are not full posterior paths, so only daily metrics and
uncertainty summaries are valid. Adaptive initial-infection conditioning is
deferred unless local-position CRPS and coverage demonstrate that boundary bias
persists inside the retained half.
