# Swiss fixed-parameter analysis

The interrupted Swiss fit resumed from 11,501 retained draws in each of four saved chains. The earlier stop ledger and chain files are preserved. Only Switzerland was run. The 25-case baseline campaign remains stopped.

## Results

Four chains completed 100,000 retained iterations each after 2,000 warm-up iterations. The largest rank-normalized split R-hat was 1.0706 and the minimum bulk or tail ESS was 58.5. 45 of 254 latent coordinates failed at least one threshold. The resumed R process ran for 47.4 minutes of wall time. The sampler recorded 51.9 minutes across the two sessions. This clock was last saved at the 10,000-draw check before the interruption, so it omits time spent between that check and the saved 11,501st draw. The run reached its iteration limit. The comparison omits MCMC widths and neural–MCMC agreement.

The smallest retained dynamic infection count across chains was 139. The four chains recorded 0 zeros across all retained dynamic infection coordinates. Acceptance of the global infection updates ranged from 2.42% to 2.68% across chains. The infection count on 7 December had the largest R-hat and lowest bulk ESS. The historical rationale for excluding zero was sticking after a zero occurred. A same-input comparison with the earlier sampler is unavailable.

| Estimator | Mean 90% width, R | Final 14, R | Mean 90% width, infections | Final 14, infections | Sampling seconds for 2,000 draws |
|---|---:|---:|---:|---:|---:|
| BayesFlow CNN–LSTM | 0.322 | 0.361 | 724.2 | 1,511.8 | 6.0 |
| BayesFlow Transformer | 0.422 | 0.492 | 1,285.3 | 2,658.4 | 6.3 |
| CFM | 0.283 | 0.332 | 724.1 | 1,527.4 | 154.3 |

The reproduction-number averages use 31 August–7 December 2020 (99 days). The infection averages use 3 August–7 December (127 days). Both final windows cover 24 November–7 December. Neural sampling times exclude loading and writing the archives. Each estimator uses the same 100 detections from 31 August–8 December. Python STL removes the seasonal component of log-transformed detections, retains trend and remainder, rescales to the original total and rounds once to nonnegative integers. The reference uses the frozen AR(1) prior with phi 0.95, innovation SD 0.08, a smooth mean, Poisson seed mean 300, exported kernels and renewal cap 10⁷. See checkpoint_profiles.json for training-record availability.

## Reproduction

Run from the code repository root with its Python dependencies and the R packages in renv.lock. SOURCE_ROOT holds the archived checkpoints and OUT is the working directory. To resume the November run exactly, copy the six RDS files listed below from its preserved Swiss archive into an empty OUT/reference directory. The runner checks input, sampler and protocol identity. An empty reference directory instead runs all warm-up and retained draws anew. Neural seeds for CNN–LSTM, Transformer and CFM are 61000, 261000 and 161000. CFM uses 100 Euler steps.

```sh
export PYTHONPATH=src
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
Rscript --vanilla scripts/run_validated_reference.R --manifest review_results/inputs/swiss/manifest.json --output-dir "$OUT/reference" --boost-i 5
python scripts/sample_campaign_neural.py --source-root "$SOURCE_ROOT" --output "$OUT/neural" --datasets swiss --cores 4
python scripts/report_matched_swiss.py --neural-root "$OUT/neural" --output "$OUT/comparison"
```

The saved states are chain_1.rds through chain_4.rds, config.rds and elapsed.rds. The probability target, chain RNG states and stopping rules were preserved. The protocol uses 5,000-draw diagnostic blocks, a limit of 100,000 retained draws per chain or two elapsed hours, four CPU cores, and five global infection updates per log-reproduction-number update. Qualification requires every non-deterministic reported coordinate to have R-hat below 1.01 and both ESS measures at least 400.

swiss_comparison.csv contains whole-period, preceding-day and final-14-day results, including 90% and 95% interval widths. swiss_quantiles.csv contains five daily quantiles. validation.json records an independent read-back of the raw draws, intervals, dates and qualification decision. reference/ contains per-coordinate diagnostics and chain summaries. movement.csv records accepted proposals including warm-up and the minimum retained infection counts. archives.json identifies the raw outputs with relative paths and SHA-256 checksums. provenance.json identifies the actual posterior archives, seeds, checkpoints and software. The previous simulated-replicate numbers played no role in this analysis.

The legacy fresh-training Experiment 04 recipe has its own checkpoint profile. Its validation rejects mismatched detections and unqualified or simulated MCMC inputs. The archived-checkpoint report above produces the revised paper figure.

To check the zero-count observation directly, read each saved reference chain with R. `min(state$draws_I)` and `sum(state$draws_I == 0)` give its minimum and total number of zeros over retained dynamic infection draws. `state$acc_I` counts accepted global proposals including warm-up.
