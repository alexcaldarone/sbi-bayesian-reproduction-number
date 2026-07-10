"""Intervention / spike stress-test: freeze an OU-trained posterior, test scripted R breaks (OOD).

The model is trained only on smooth OU log-R paths, so a sharp step / spike is
near-zero-probability under its prior. This script feeds such scripted breaks to a
**frozen** posterior (inference only -- it does NOT retrain on the scenario, which
would defeat the OOD framing) and measures how the smooth prior deforms the break:
detection lag, break-aligned bias, and credible-band width inflation.

Works with BOTH the transformer + discrete normalizing flow (``--model discrete_nf``,
a pickled sbi posterior) and the flow-matching posterior (``--model flow_matching``).

    PYTHONPATH=src python scripts/experiment_scripted_intervention.py \
        --model flow_matching --checkpoint results/.../flow_matching_li.pt \
        --scenario all
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import torch
from plotly.subplots import make_subplots

from sbi_bayesianreproductionnumber.evaluation.figure_io import (
    PALETTE,
    add_line,
    apply_style,
    save_vector,
)

from _common import dump_config, make_results_dir, resolve_device, seed_all  # noqa: E402
from _posterior_models import MODEL_KINDS, load_model, sample_LI  # noqa: E402
from _scripted_experiment_common import (  # noqa: E402
    evaluate_samples,
    plot_coverage,
    plot_examples,
    write_outputs,
)

from sbi_bayesianreproductionnumber.evaluation.scripted_metrics import (  # noqa: E402
    break_window_metrics,
    detection_lag,
    peak_attenuation,
)
from sbi_bayesianreproductionnumber.simulator.constants import K_m, N_DYN, T  # noqa: E402
from sbi_bayesianreproductionnumber.simulator.scripted import (  # noqa: E402
    apply_reporting_scenario,
    make_intervention_mean_curve,
    make_observed_R_curve,
    simulate_scripted_L_I_D_batch,
)
from sbi_bayesianreproductionnumber.training.simulate_dataset import (  # noqa: E402
    simulate_L_I_D_batch,
)


# Two scenario families:
#   type="scripted"        -> deterministic L (make_observed_R_curve + simulate_scripted_L_I_D_batch)
#   type="ou_intervention" -> stochastic OU L with a mean drop (make_intervention_mean_curve +
#                             simulate_L_I_D_batch): "continue as normal -> drop -> continue as normal".
SCENARIOS: dict[str, dict] = {
    "S1": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 1.6, "post_value": 0.7, "change_day": 50},
           "change_day": 50, "direction": "down"},
    "S2": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 1.6, "post_value": 0.7, "change_day": 85},
           "change_day": 85, "direction": "down"},
    "S3": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 0.8, "post_value": 1.6, "change_day": 50},
           "change_day": 50, "direction": "up"},
    "S4": {"type": "scripted", "kind": "dieout",
           "params": {"pre_value": 2.0, "post_value": 1.2, "change_day": 50},
           "change_day": 50, "direction": "down"},
    "S5": {"type": "scripted", "kind": "pulse",
           "params": {"base": 1.0, "spike": 2.5, "start_day": 45, "width": 10, "shape": "rect"},
           "change_day": 45, "direction": "pulse"},
    "S6": {"type": "scripted", "kind": "piecewise",
           "params": {"segments": [{"start": 0, "value": 0.9}, {"start": 18, "value": 1.3},
                                   {"start": 36, "value": 1.7}, {"start": 55, "value": 0.75}]},
           "change_day": 55, "direction": "down"},
    # OU-intervention: natural stochastic dynamics with a ramped mean drop.
    "O1": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 6, "direction": "down"},
    "O2": {"type": "ou_intervention", "mode": "transient",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 6, "hold": 14, "decay": 14,
           "direction": "down"},
    # Sharper-drop stress ladder (run with --phi 0.95 --sigma 0.08 so only the mean is
    # sharpened): steepness = drop / ramp days, magnitude = log(R_pre) - log(R_post).
    # steepness sweep: fixed magnitude 1.3 -> 0.7, decreasing ramp.
    "O3": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 3, "direction": "down"},
    "O4": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.3, "R_post": 0.7, "change_day": 50, "ramp": 1, "direction": "down"},
    # magnitude sweep: fixed 1-day step, increasing drop size.
    "O5": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 1.6, "R_post": 0.5, "change_day": 50, "ramp": 1, "direction": "down"},
    "O6": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 2.0, "R_post": 0.4, "change_day": 50, "ramp": 1, "direction": "down"},
    "O7": {"type": "ou_intervention", "mode": "sustained",
           "R_pre": 2.5, "R_post": 0.35, "change_day": 50, "ramp": 1, "direction": "down"},
    # sharp down + sharp recover (measured on the down leg only, like O2).
    "O8": {"type": "ou_intervention", "mode": "transient",
           "R_pre": 2.0, "R_post": 0.5, "change_day": 50, "ramp": 1, "hold": 10, "decay": 3,
           "direction": "down"},
}


def plot_break_profiles(out_dir, bw: dict, scenario_id: str) -> None:
    offsets = np.asarray(bw["offsets"])
    fig = make_subplots(rows=1, cols=2, subplot_titles=(
        f"{scenario_id}: signed bias (median R - true R)",
        f"{scenario_id}: 95% band width"))
    fig.add_vline(x=0, line_dash="dash", line_color=PALETTE["gray"], row=1, col=1)
    fig.add_hline(y=0, line_color=PALETTE["gray"], line_width=0.8, row=1, col=1)
    add_line(fig, offsets, bw["signed_bias_profile"], color=PALETTE["red"], row=1, col=1)
    fig.add_vline(x=0, line_dash="dash", line_color=PALETTE["gray"], row=1, col=2)
    add_line(fig, offsets, bw["width_profile"], color=PALETTE["blue"], row=1, col=2)
    if bw["width_baseline"] is not None and np.isfinite(bw["width_baseline"]):
        fig.add_hline(y=bw["width_baseline"], line_dash="dot", line_color=PALETTE["gray"],
                      annotation_text="far baseline", row=1, col=2)
    fig.update_xaxes(title_text="day - change")
    apply_style(fig, subplots=True, width=1000, height=430)
    save_vector(fig, out_dir / "plots" / "break_aligned_profiles")


def generate_scenario_data(spec, args):
    """Return (L, I, D, ref_R_obs, change_day, direction) for a scenario.

    ``ref_R_obs`` (T,) is the reference R curve over observed days for detection-lag
    thresholds: the deterministic scripted curve, or the *intended* mean ``exp(mu)`` for
    OU-intervention scenarios (whose L is stochastic per trajectory).
    """
    stype = spec.get("type", "scripted")
    change_day, direction = spec["change_day"], spec["direction"]
    if stype == "scripted":
        R_obs = make_observed_R_curve(spec["kind"], T=T, **spec["params"])
        L, I, D = simulate_scripted_L_I_D_batch(
            R_obs, args.n_test, args.lam0,
            observation=args.observation, gamma=args.gamma, seed=args.seed)
        return L, I, D, R_obs, change_day, direction
    if stype == "ou_intervention":
        mu_pre = float(np.log(spec["R_pre"]))
        delta = float(np.log(spec["R_pre"]) - np.log(spec["R_post"]))
        mu_eff = make_intervention_mean_curve(
            N_DYN, change_day + (K_m - 1), mu_pre=mu_pre, delta=delta,
            ramp=spec.get("ramp", 1), mode=spec["mode"],
            hold=spec.get("hold", 14), decay=spec.get("decay", 14))
        L, I, D = simulate_L_I_D_batch(
            torch.zeros(args.n_test, 2), args.lam0,
            observation=args.observation, gamma=args.gamma, seed=args.seed,
            latent="ou", latent_params={"phi": args.phi, "sigma": args.sigma, "mu": mu_eff})
        ref_R_obs = np.exp(mu_eff[K_m - 1:K_m - 1 + T])
        return L, I, D, ref_R_obs, change_day, direction
    raise ValueError(f"unknown scenario type: {stype!r}")


def run_scenario(loaded, scenario_id, spec, args, out_root) -> dict:
    L, I, D, ref_R_obs, change_day, direction = generate_scenario_data(spec, args)

    D_eval = apply_reporting_scenario(D, args.reporting)
    print(f"  sampling {args.n_post} posteriors x {args.n_test} obs ...")
    L_s, I_s = sample_LI(loaded, D_eval, args.n_post)

    metrics, coverage = evaluate_samples(
        L, I, L_s, I_s, include_crossing_lag=(direction == "down"))

    R_med_obs = np.exp(np.median(L_s, axis=1))[:, K_m - 1:K_m - 1 + T]  # (N, T)
    R_true = np.exp(L.numpy())                                          # (N, N_DYN)
    R_samples = np.exp(L_s)                                             # (N, S, N_DYN)
    change_idx = change_day + (K_m - 1)

    inter = {
        "scenario": scenario_id, "type": spec.get("type", "scripted"),
        "change_day": change_day, "direction": direction, "reporting": args.reporting,
        "break_window_R": break_window_metrics(R_true, R_samples, change_idx=change_idx),
    }
    if direction == "pulse":
        start, width = int(spec["params"]["start_day"]), int(spec["params"]["width"])
        inter["onset_lag"] = detection_lag(ref_R_obs, R_med_obs, change_day=start, direction="up")
        inter["offset_lag"] = detection_lag(
            ref_R_obs, R_med_obs, change_day=min(start + width, T - 1), direction="down")
        inter["peak"] = peak_attenuation(R_true, R_samples)
    else:
        inter["detection_lag_50"] = detection_lag(
            ref_R_obs, R_med_obs, change_day=change_day, direction=direction, level_frac=0.5)
        inter["detection_lag_90"] = detection_lag(
            ref_R_obs, R_med_obs, change_day=change_day, direction=direction, level_frac=0.9)
    metrics["intervention"] = inter
    metrics["R_obs_reference"] = np.asarray(ref_R_obs).tolist()

    sc_dir = out_root / scenario_id
    (sc_dir / "plots").mkdir(parents=True, exist_ok=True)
    write_outputs(sc_dir, metrics, coverage)
    plot_examples(sc_dir, L, I, D_eval, L_s, I_s, title_prefix=scenario_id)
    plot_coverage(sc_dir, coverage, title=f"{scenario_id} coverage")
    plot_break_profiles(sc_dir, inter["break_window_R"], scenario_id)
    return metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=MODEL_KINDS, required=True)
    p.add_argument("--checkpoint", required=True,
                   help="flow_matching: *.pt (state_dict+ctor); discrete_nf: posterior.pkl")
    p.add_argument("--scenario", default="S1",
                   help="'all', a single id, or a comma-separated subset "
                        f"(e.g. O1,O2,O3,O4). Known ids: {list(SCENARIOS)}")
    p.add_argument("--lam0", type=float, default=120.0)
    p.add_argument("--phi", type=float, default=0.95, help="OU-intervention scenarios only")
    p.add_argument("--sigma", type=float, default=0.08, help="OU-intervention scenarios only")
    p.add_argument("--observation", choices=("poisson", "negbin"), default="poisson")
    p.add_argument("--gamma", type=float, default=None)
    p.add_argument("--reporting", default="complete",
                   help="complete | right_truncated_{7,14,21} | partial_final_14")
    p.add_argument("--n-test", type=int, default=200)
    p.add_argument("--n-post", type=int, default=500)
    p.add_argument("--n-ode-steps", type=int, default=50, help="flow_matching only")
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--tag", default="")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.observation == "negbin" and args.gamma is None:
        p.error("--gamma is required when --observation negbin")
    if args.scenario == "all":
        scenarios = list(SCENARIOS)
    else:
        scenarios = []
        for sid in (s.strip() for s in args.scenario.split(",")):
            if not sid:
                continue
            if sid not in SCENARIOS:
                p.error(f"--scenario: unknown id {sid!r}; use 'all' or a comma-separated "
                        f"subset of {list(SCENARIOS)}")
            if sid not in scenarios:
                scenarios.append(sid)
        if not scenarios:
            p.error("--scenario must be 'all' or a comma-separated list of ids")
    if args.smoke:
        args.n_test = min(args.n_test, 4)
        args.n_post = min(args.n_post, 8)
        args.n_ode_steps = min(args.n_ode_steps, 5)

    device = resolve_device(args.device)
    seed_all(args.seed)
    print(f"loading {args.model} <- {args.checkpoint}  (device={device})")
    loaded = load_model(args.model, args.checkpoint, device, n_steps=args.n_ode_steps)

    scenario_tag = args.tag or ("all" if args.scenario == "all" else "-".join(scenarios))
    out_root = make_results_dir(root="results/scripted_intervention",
                                suffix=f"{args.model}-{scenario_tag}")
    print(f"results dir: {out_root}")

    all_metrics = {}
    for sid in scenarios:
        spec = SCENARIOS[sid]
        label = spec.get("kind") or spec.get("mode") or spec.get("type")
        print(f"=== scenario {sid} ({label}) ===")
        all_metrics[sid] = run_scenario(loaded, sid, spec, args, out_root)

    dump_config(out_root, vars(args))
    with (out_root / "intervention_summary.json").open("w") as f:
        json.dump({sid: m["intervention"] for sid, m in all_metrics.items()},
                  f, indent=2, default=str)
    print(f"\nDone. Artifacts in {out_root}")


if __name__ == "__main__":
    main()
