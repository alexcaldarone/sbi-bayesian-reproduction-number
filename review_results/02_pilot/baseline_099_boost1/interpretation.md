# Case 99, one infection update per L update

The process completed normally at 100,000 retained draws per chain after 2,000 warm-up iterations. It failed diagnostic qualification: maximum rank-normalized split Rhat 1.033949 (log1p I coordinate 124), minimum bulk ESS 163.515 (L coordinate 124), minimum tail ESS 388.115 (log1p I coordinate 124). Required: Rhat<1.01 and both ESS>=400. Elapsed time 1157.548 s.

The worst coordinates lie in the final three latent days. Under the exported delay distribution, only 2.803%, 0.791%, and 0.096% of infections on those respective days can be detected before the observation boundary. Infection proposals were accepted 4.43–5.05% of the time, compared with roughly 73% for L. This is consistent with slow exploration of coupled latent trajectories in a weakly observed boundary region. It is not proof of another target implementation error or evidence that the correction worsened mixing.

Historical outputs also failed: all four saved simulated fits in results/simulated_mcmc_comparison/mcmc and all 30 European fits in results/eu_mcmc_bayesflow/mcmc were marked unconverged. Those are different datasets and runs (17,500 retained draws and older diagnostics); no old-sampler case 99 fit with the new protocol was found. Their numerical diagnostics are not an apples-to-apples comparison with this run.

The planned five- and ten-infection-update pilots remain necessary before choosing a setting. This failed fit must not populate baseline accuracy rows or be labelled a reference. Large archives are preserved outside Git at the checksummed locations in archive_locations.json.
