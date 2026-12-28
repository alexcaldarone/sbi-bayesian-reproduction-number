"""Accuracy at each horizon, showing the sample SD across training seeds."""

import matplotlib.pyplot as plt

from .publication import MODEL_COLORS, apply_publication_style, save_pdf


def render(summary, output):
    apply_publication_style()
    fig, axes = plt.subplots(2, 4, figsize=(8.0, 5.6), layout="constrained")
    labels = {"rmse": "RMSE", "crps": "CRPS", "coverage90": "90% coverage", "ks": "KS distance"}
    for i, (target, label) in enumerate([("L", r"$L$"), ("log1p_I", r"$\log(1+I)$")]):
        for j, (key, title) in enumerate(labels.items()):
            ax = axes[i, j]
            for method, name in [("bayesflow", "BayesFlow"), ("cfm", "CFM")]:
                r = summary[(summary.method == method) & (summary.target == target)].sort_values(
                    "T"
                )
                ax.errorbar(
                    r["T"],
                    r[key + "_mean"],
                    yerr=r[key + "_std"],
                    label=name,
                    color=MODEL_COLORS[method],
                    marker="o",
                    capsize=2,
                )
            if key == "coverage90":
                ax.axhline(0.9, color="#666666", linestyle="--", linewidth=1)
            ax.set(
                xlabel="Observation days",
                title=title,
                xticks=[100, 308, 500],
                ylabel=label if j == 0 else "",
            )
    axes[0, 0].legend()
    save_pdf(fig, output)
