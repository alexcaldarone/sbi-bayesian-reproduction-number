# Global sampler pilot

This is an ongoing pilot, not a qualified production campaign. Completed
configuration outcomes are in pilot_outcomes.csv; pilot_status.json records
whether the complete representative pilot has finished and opened the
production gate. Both passing and failing configurations are retained.

Case 99 with one infection update per L update completed normally at the
iteration limit but failed diagnostic qualification. Its minimum ESS was
163.515 and maximum Rhat 1.033949; 94/254 coordinates failed at least one
criterion. The worst values were in the final three latent days, although
slow mixing also affected early and interior coordinates. Global infection
acceptance was 4.43–5.05%. Weak observation of the boundary and coupled
trajectory updates are plausible contributors, not a demonstrated unique
cause or evidence of another target bug.

With five infection updates, case 99 qualified at 90,000 retained draws per
chain: maximum Rhat 1.008197, minimum ESS 439.542, elapsed 2465.955 s. Its minimum
effective-sample rate was 0.178244 per second. Increasing infection-update
frequency therefore produced a usable fit for this case within the agreed
budget. The ten-update candidate also qualified, at 60,000 retained draws per chain
(maximum Rhat 1.009136, minimum ESS 437.360, elapsed 2742.820 s). Its minimum
effective-sample rate was 0.159456 per second, below the five-update setting's
0.178244. Five infection updates are therefore selected for the representative
checks on cases 86/143 and Switzerland. Those checks are ongoing; passing
case 99 alone does not open the 25-case batch.

The four saved historical simulated fits and 30 European fits all carry
failed diagnostic flags. They used other data, 17,500 retained draws and
older diagnostic definitions. No matching old-sampler case 99 run was found;
we cannot infer the causal effect of the corrections on mixing from them.
See 02_historical_diagnostics.json for sources and checksums.

Reproduce the compact report with:

```sh
python scripts/report_reference_pilot.py --pilot /path/to/pilot
PYTHONPATH=src python scripts/archive_reference_results.py --run /path/to/completed-fit --archive /path/to/durable-fit --report review_results/02_pilot/fit-name
```

Large chain archives are stored outside Git. Each fit directory here has an
archive_locations.json with durable locations, sizes and checksums. The
individual chains include exact resume states; no averaging of chain
quantiles is used to create a posterior summary.
