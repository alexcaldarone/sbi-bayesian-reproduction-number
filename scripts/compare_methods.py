"""Load trained SBI checkpoints, evaluate them against fresh test sets,
write metrics.csv + plots + config.json to results/<timestamp>/.

Replicates the §6, §8 logic from the notebook (fixed-truth comparison +
2x2 misspecification study with SBC-style metrics).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from _common import (
    dump_config,
    load_yaml,
    make_results_dir,
    resolve_device,
    resolve_lam0,
    seed_all,
)


def _simulate_test_set(prior, lam0, n_obs, observation, gamma, seed):
    from sbi_bayesianreproductionnumber.training.simulate_dataset import simulate_theta_D
    seed_all(seed)
    theta = prior.sample((n_obs,)).float()
    D = simulate_theta_D(theta, lam0, observation=observation, gamma=gamma, seed=seed,
                         log_every=0)
    return theta, D


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--results-dir", default=None)
    p.add_argument("--test-n", type=int, default=None,
                   help="override both n_obs_npe and n_obs_mcmc (for smoke runs)")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    device = resolve_device(cfg.get("device"))
    results_dir = Path(args.results_dir) if args.results_dir else make_results_dir()

    from sbi_bayesianreproductionnumber.evaluation.metrics import (
        evaluate_multi_coverage,
        summary,
    )
    from sbi_bayesianreproductionnumber.evaluation.plots import (
        plot_rank_histogram,
        plot_tau2_posterior_hist,
        plot_true_vs_posterior_mean,
        savefig,
    )
    from sbi_bayesianreproductionnumber.evaluation.sampling import sample_post_tau2
    from sbi_bayesianreproductionnumber.evaluation.tau_evaluation import evaluate
    from sbi_bayesianreproductionnumber.training.priors import build_joint_prior

    pr = cfg["prior"]
    prior = build_joint_prior(
        low_tau2=pr["low_tau2"], high_tau2=pr["high_tau2"],
        log_R0_mean=pr.get("log_R0_mean", 0.0),
        log_R0_sd=pr.get("log_R0_sd", 1.5),
        device=device,
    )
    lam0 = resolve_lam0(cfg["lam0"])

    # 1. Generate test sets — one per observation model.
    test_cfg = cfg["test"]
    n_npe = args.test_n if args.test_n is not None else test_cfg["n_obs_npe"]
    n_mcmc = args.test_n if args.test_n is not None else test_cfg["n_obs_mcmc"]
    test_sets = {}
    for obs in test_cfg["observations"]:
        gamma = test_cfg.get("gamma") if obs == "negbin" else None
        max_n = max(n_npe, n_mcmc)
        theta_t, D_t = _simulate_test_set(prior, lam0, max_n, obs, gamma,
                                          seed=hash(obs) & 0xFFFF)
        test_sets[obs] = (theta_t, D_t)
        print(f"Generated {max_n} test obs for {obs}")

    # 2. Run the §6 fixed-truth comparison.
    ft = cfg["fixed_truth"]
    theta_true = torch.tensor([ft["tau"], ft["log_R0"]])
    from sbi_bayesianreproductionnumber.simulator.epidemic import simulate_D
    np.random.seed(42)
    D_obs = {obs: simulate_D(theta_true, lam0,
                             observation=obs,
                             gamma=test_cfg.get("gamma") if obs == "negbin" else None)
             for obs in test_cfg["observations"]}
    true_tau2 = ft["tau"] ** 2

    fig_fixed, axes_fixed = plt.subplots(
        len(test_cfg["observations"]),
        len([m for m in cfg["methods"] if m["train_obs"] in test_cfg["observations"]]) // len(test_cfg["observations"]) or 1,
        figsize=(12, 4 * len(test_cfg["observations"])),
        squeeze=False,
    )

    # 3. Per-method: load, sample, score.
    rows = []
    sample_cache: dict[str, dict[str, np.ndarray]] = {}
    for m_idx, m in enumerate(cfg["methods"]):
        name = m["name"]
        # checkpoint path: explicit cfg path > <results-dir>/checkpoints/<name>.pt
        ckpt = m.get("checkpoint")
        if not ckpt:
            ckpt = str(results_dir / "checkpoints" / f"{name}.pt")
        train_obs = m["train_obs"]
        n_samples = m.get("n_samples", 2000)
        n_obs_used = n_mcmc if m["kind"] != "sbi_posterior_amortised" else n_npe

        print(f"\n=== {name}  ckpt={ckpt} ===")
        if not Path(ckpt).exists():
            print(f"  WARNING: checkpoint not found, skipping")
            continue
        posterior = torch.load(ckpt, weights_only=False)

        # fixed-truth marginal tau^2 histogram
        sample_cache[name] = {}
        for obs_name, D_o in D_obs.items():
            n_fix = (ft["n_samples_npe"] if "npe" in name.lower()
                     else ft["n_samples_mcmc"])
            tau2_samples = sample_post_tau2(posterior, D_o.to(device), n_fix)
            sample_cache[name][obs_name] = tau2_samples

        # SBC-style evaluation against each test set
        for eval_obs in test_cfg["observations"]:
            theta_t, D_t = test_sets[eval_obs]
            print(f"  evaluate {name}  eval_obs={eval_obs}  n={n_obs_used}")
            out = evaluate(
                posterior, theta_t.to(device), D_t.to(device),
                n_samples=n_samples, max_obs=n_obs_used,
                label=f"{name}->{eval_obs}",
            )
            s = summary(out)
            cov = evaluate_multi_coverage(out)
            rows.append({
                "method": name,
                "train_obs": train_obs,
                "eval_obs": eval_obs,
                "spec": "spec" if train_obs == eval_obs else "missp",
                "bias": s["bias"],
                "rmse": s["rmse"],
                "cov50": cov[0.5], "cov80": cov[0.8],
                "cov90": cov[0.9], "cov95": cov[0.95],
                "width95": s["width95"],
                "n_obs": n_obs_used,
                "n_samples": n_samples,
            })

            # rank histogram & true-vs-mean scatter
            fig, ax = plt.subplots(1, 2, figsize=(10, 4))
            plot_rank_histogram(ax[0], out["ranks"], n_samples=n_samples,
                                title=f"{name}: ranks ({eval_obs})")
            plot_true_vs_posterior_mean(ax[1], out,
                                         label=f"{name}: {train_obs}->{eval_obs}")
            savefig(fig, results_dir / "plots" / f"{name}__{eval_obs}.png")
            plt.close(fig)

    # 4. Fixed-truth comparison grid.
    methods_by_train = {}
    for m in cfg["methods"]:
        methods_by_train.setdefault(m["train_obs"], []).append(m["name"])
    fig, axes = plt.subplots(
        len(methods_by_train), max(len(v) for v in methods_by_train.values()),
        figsize=(4 * max(len(v) for v in methods_by_train.values()),
                 3 * len(methods_by_train)),
        squeeze=False,
    )
    for r_idx, (obs, names) in enumerate(methods_by_train.items()):
        for c_idx, name in enumerate(names):
            ax = axes[r_idx, c_idx]
            samples = sample_cache[name][obs]
            plot_tau2_posterior_hist(
                ax, samples, true_tau2,
                color="steelblue" if obs == "poisson" else "indianred",
                title=f"{name} ({obs})",
            )
    fig.suptitle(rf"Fixed-truth $\tau^2 = {true_tau2:.4f}$", y=1.02)
    fig.tight_layout()
    savefig(fig, results_dir / "plots" / "fixed_truth_tau2.png")
    plt.close(fig)

    # 5. Dump metrics.csv + config.
    metrics_path = results_dir / "metrics.csv"
    if rows:
        with metrics_path.open("w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print(f"Wrote {metrics_path}")
    dump_config(results_dir, cfg, extras={"script": "compare_methods.py"})
    print(f"Run dir: {results_dir}")


if __name__ == "__main__":
    main()
