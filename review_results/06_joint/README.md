# Existing joint-hyperparameter evidence — comments 17–18

The new figures use only the saved joint (L, I, phi, sigma) draws. The fixed-parameter MCMC overlay has been removed because it targets a different posterior. BayesFlow has 2,000 Swiss draws and CFM has 1,000; no new fitting or sampling is performed.

Solid and dashed contours enclose 50% and 90% of each estimated joint posterior on the original parameter scale. Both panels use a 128 by 128 histogram with Gaussian smoothing and reflection at the prior bounds. The methods share a bandwidth, and the numerical enclosed masses are recorded in provenance.json.

The Pearson correlation of the saved joint draws is −0.48 for each estimator. The two pairs of panels appear together in Figure 8.

The predefined region phi<0.82 contains 7.15% of BayesFlow draws and 16.5% of CFM draws. No saved Swiss hyperparameter draw is outside its prior range. This measures proximity to the boundary, not sensitivity to changing it. A wider-prior experiment remains deferred.

Archived 200-case simulation results show 90% phi/sigma coverage of 81.5%/83.5% for BayesFlow and 89.5%/82.5% for CFM. These undercoverage results qualify calibration claims. L and raw-count I metrics are reported on their original scales; log(1+I) errors are unavailable and cannot be reconstructed from aggregate raw-I RMSE. BayesFlow L median RMSE and coverage were independently recomputed from its raw test draws and match the saved summary. Other simulation values are explicitly archived summaries, not newly recomputed metrics. The two methods' test sets are not claimed to be identical.

The archived Swiss profile is kept separate from the new rounded fixed-parameter campaign. CFM's stored detection array is fractional and differs from re-running the current Python STL routine by at most 0.00538 detections (numerical/version provenance is not fully retained). BayesFlow's cache contains no detection array, so its historical input cannot be independently hash-verified from the saved draws. This limitation is disclosed rather than claiming a new matched comparison.

`provenance.json` records source/checkpoint hashes, sample counts, original scales and availability. The outputs contain the quantiles, joint plot and full simulation evidence table.

```sh
PYTHONPATH=src python scripts/report_saved_joint.py --source-root /path/to/original/repository
```

Comments 17–18 are partially addressed through existing evidence and explicit limitations. Hierarchical MCMC, wider-prior sensitivity and retraining are deferred. Comments 8/24 are addressed for the changed plots and recipe.

The joint simulators retained each hyperparameter pair while retrying epidemics with zero total detections or infections at least half the numerical cap, up to 20 retries. For CFM the archived training record gives 0.10356 retries per epidemic on average. The 200-case fixed-horizon evaluation recorded 0.06 retries per epidemic and zero residual degenerate cases. These recovery figures describe data generated under this selection rule.
