"""Shared, deterministic stage runner for the nine paper recipes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np
import torch
import yaml

from sbi_bayesianreproductionnumber.datasets import (
    epidemic_config_from_mapping,
    load_epidemic_batch,
    save_epidemic_batch,
)
from sbi_bayesianreproductionnumber.evaluation.metrics import trajectory_metrics
from sbi_bayesianreproductionnumber.simulation import simulate_epidemics
from sbi_bayesianreproductionnumber.training.api import (
    BayesFlowTrainingConfig,
    CFMTrainingConfig,
    build_bayesflow,
    build_cfm,
)
from experiments._renderers import render_publication_artifacts


STAGES = ("prepare", "train", "evaluate", "summarize", "render")


class ExperimentRunner:
    def __init__(self, directory: Path, *, smoke: bool = False):
        self.directory = directory.resolve()
        self.config = yaml.safe_load((self.directory / "config.yaml").read_text())
        self.smoke = smoke
        self.output = self.directory / (".smoke" if smoke else "outputs")
        self.output.mkdir(parents=True, exist_ok=True)
        self.simulator = epidemic_config_from_mapping(self.config["simulator"])

    @property
    def dataset_path(self) -> Path:
        return self.output / "evaluation_dataset.npz"

    def prepare(self) -> None:
        if not self.smoke:
            caches = sorted(path for path in (self.directory / "cache").glob("*") if path.is_file())
            if not caches:
                raise FileNotFoundError(f"no committed cache found for {self.config['experiment']}")
            state = {
                "schema_version": "1.0",
                "experiment": self.config["experiment"],
                "paper_results": self.config["paper_results"],
                "seeds": self.config["seeds"],
                "logical_artifacts": self.config["artifacts"],
                "cache_sha256": {
                    path.relative_to(self.directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
                    for path in caches
                },
                "mode": "committed-paper-cache",
            }
            (self.output / "recipe_state.json").write_text(json.dumps(state, indent=2) + "\n")
            return
        n = int(self.config["evaluation"]["n_cases"])
        n = min(n, int(self.config["smoke"]["n_cases"]))
        batch = simulate_epidemics(self.simulator, n=n, seed=int(self.config["seeds"]["evaluation"]))
        save_epidemic_batch(batch, self.dataset_path)

    def train(self) -> None:
        """Exercise supported constructors in smoke mode; record full rerun commands otherwise."""
        if not self.smoke:
            (self.output / "model_checks.json").write_text(json.dumps({
                "mode": "committed-paper-cache",
                "logical_artifacts": self.config["artifacts"],
                "checkpoint_publication_deferred": True,
                "scientific_training_commands": self.config["commands"].get("train", []),
            }, indent=2) + "\n")
            return
        batch = load_epidemic_batch(self.dataset_path)
        bf = build_bayesflow(
            batch,
            BayesFlowTrainingConfig(
                architecture="cnn_lstm", summary_dim=16, hidden_features=16,
                num_transforms=2, batch_size=2, max_num_epochs=1, stop_after_epochs=1,
            ),
        )
        cfm = build_cfm(
            batch,
            CFMTrainingConfig(
                d_model=8, n_heads=2, n_encoder_layers=1, n_vector_layers=1,
                dim_feedforward=16, dropout=0.0, epochs=1, batch_size=2,
            ),
        )
        D = torch.from_numpy(batch.D[:1])
        with torch.no_grad():
            summary_shape = list(bf.embedding(D).shape)
            L = torch.from_numpy(batch.L[:1])
            I = torch.from_numpy(batch.I[:1])
            theta_mask = torch.ones_like(L, dtype=torch.bool)
            d_mask = torch.ones_like(D, dtype=torch.bool)
            cfm.fit_standardizer(L, I, theta_mask)
            cfm_loss = float(cfm.loss(L, I, D, theta_mask, d_mask))
        (self.output / "model_checks.json").write_text(json.dumps({
            "bayesflow_target_dim": bf.target_dim,
            "bayesflow_summary_shape": summary_shape,
            "cfm_finite_loss": bool(np.isfinite(cfm_loss)),
            "cfm_loss": cfm_loss,
            "mode": "smoke-forward-pass",
            "full_training_commands": self.config["commands"].get("train", []),
        }, indent=2) + "\n")

    def evaluate(self) -> None:
        """Exercise the result schema in smoke mode; inventory paper caches otherwise."""
        if not self.smoke:
            cache_inventory = {}
            for path in sorted((self.directory / "cache").glob("*")):
                if not path.is_file():
                    continue
                cache_inventory[path.relative_to(self.directory).as_posix()] = {
                    "bytes": path.stat().st_size,
                    "rows": max(len(path.read_text(errors="ignore").splitlines()) - 1, 0),
                }
            (self.output / "evaluation.json").write_text(json.dumps({
                "schema_version": "1.0",
                "experiment": self.config["experiment"],
                "paper_results": self.config["paper_results"],
                "mode": "committed-paper-cache",
                "cache_inventory": cache_inventory,
                "scientific_evaluation_commands": self.config["commands"].get("evaluate", []),
            }, indent=2) + "\n")
            return
        batch = load_epidemic_batch(self.dataset_path)
        draws = int(self.config["evaluation"]["posterior_draws"])
        draws = min(draws, int(self.config["smoke"]["posterior_draws"]))
        rng = np.random.default_rng(int(self.config["seeds"]["posterior"]))
        L_samples = batch.L[:, None, :] + rng.normal(0, 0.08, (len(batch), draws, batch.config.n_dyn))
        I_scale = np.maximum(np.sqrt(batch.I[:, None, :] + 1.0), 1.0)
        I_samples = np.maximum(batch.I[:, None, :] + rng.normal(size=L_samples.shape) * I_scale, 0.0)
        metrics = {
            "L": trajectory_metrics(batch.L, L_samples),
            "R": trajectory_metrics(np.exp(batch.L), np.exp(L_samples)),
            "I": trajectory_metrics(batch.I, I_samples),
        }
        np.savez_compressed(
            self.output / "posterior_cache.npz",
            L=L_samples.astype(np.float32), I=I_samples.astype(np.float32),
        )
        (self.output / "evaluation.json").write_text(json.dumps({
            "schema_version": "1.0",
            "experiment": self.config["experiment"],
            "paper_results": self.config["paper_results"],
            "summary_metrics": metrics,
            "n_cases": len(batch),
            "posterior_draws": draws,
            "scientific_evaluation_commands": self.config["commands"].get("evaluate", []),
        }, indent=2) + "\n")

    def summarize(self) -> None:
        if not self.smoke:
            if self.config.get("table_cache"):
                source = self.directory / self.config["table_cache"]
                if not source.exists():
                    raise FileNotFoundError(f"committed table cache is missing: {source}")
                for filename in self.config["outputs"]:
                    if filename.endswith(".csv"):
                        destination = self.output / filename
                        destination.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(source, destination)
            return
        payload = json.loads((self.output / "evaluation.json").read_text())
        with (self.output / "summary.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=("target", "rmse", "mae", "bias", "coverage90", "width90", "crps"),
            )
            writer.writeheader()
            for target, metrics in payload["summary_metrics"].items():
                writer.writerow({"target": target, **metrics})

    def render(self) -> None:
        if not self.smoke:
            render_publication_artifacts(self.directory, self.config, self.output)
            return
        batch = load_epidemic_batch(self.dataset_path)
        with np.load(self.output / "posterior_cache.npz") as cache:
            L = cache["L"]
            I = cache["I"]
        filenames = ["smoke_preview.pdf"]
        for filename in filenames:
            output = self.output / filename
            output.parent.mkdir(parents=True, exist_ok=True)
            with PdfPages(output) as pdf:
                for page in range(int(self.config.get("pdf_pages", 1))):
                    fig, axes = plt.subplots(2, 1, figsize=(8.0, 5.5), sharex=True)
                    for ax, truth, draws, label in (
                        (axes[0], np.exp(batch.L[0]), np.exp(L[0]), r"$R_t$"),
                        (axes[1], batch.I[0], I[0], "infections"),
                    ):
                        q05, q50, q95 = np.quantile(draws, [0.05, 0.5, 0.95], axis=0)
                        ax.fill_between(np.arange(len(truth)), q05, q95, alpha=0.25)
                        ax.plot(q50, label="posterior median")
                        ax.plot(truth, color="black", linewidth=1, label="truth")
                        ax.set_ylabel(label)
                    axes[0].legend(frameon=False, ncol=2)
                    axes[-1].set_xlabel("latent day")
                    suffix = f" — page {page + 1}" if int(self.config.get("pdf_pages", 1)) > 1 else ""
                    fig.suptitle(self.config["title"] + suffix + (" — smoke" if self.smoke else ""))
                    fig.tight_layout()
                    pdf.savefig(fig)
                    plt.close(fig)

    def run(self, stage: str) -> None:
        if stage == "all":
            for name in STAGES:
                getattr(self, name)()
            return
        getattr(self, stage)()


def run_experiment(directory: str | Path) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=(*STAGES, "all"), nargs="?", default="all")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    ExperimentRunner(Path(directory), smoke=args.smoke).run(args.stage)
