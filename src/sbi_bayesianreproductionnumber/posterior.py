"""Posterior checkpoint, sampling and evaluation APIs."""

from __future__ import annotations

import importlib.metadata
import json
import pickle
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .evaluation.metrics import trajectory_metrics
from .models.estimators.joint_li import JointLISequenceEstimator
from .models.sbi.flow_matching_li import LIFlowMatchingPosterior
from .types import CheckpointMetadata, EpidemicBatch, EpidemicConfig, EvaluationResult, PosteriorSamples


METADATA_SCHEMA_VERSION = "1.0"
_DEPENDENCIES = ("numpy", "scipy", "torch", "sbi", "pandas", "matplotlib")


class BayesFlowEstimator(JointLISequenceEstimator):
    """Supported BayesFlow-style SNPE/MAF estimator for joint ``(L, I)`` inference."""

    def __init__(self, *args, density_estimator: str = "maf", **kwargs):
        super().__init__(*args, density_estimator=density_estimator, **kwargs)


ConditionalFlowMatchingPosterior = LIFlowMatchingPosterior


def _git_commit() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def dependency_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for package in _DEPENDENCIES:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def build_checkpoint_metadata(
    *, method: str, architecture: str, simulator: EpidemicConfig, seed: int,
    training: dict[str, Any], artifact_id: str | None = None,
) -> CheckpointMetadata:
    """Construct complete, versioned checkpoint provenance."""
    return CheckpointMetadata(
        schema_version=METADATA_SCHEMA_VERSION,
        method=method,
        architecture=architecture,
        observation_length=simulator.observation_length,
        k_m=simulator.k_m,
        n_dyn=simulator.n_dyn,
        simulator=simulator.to_dict(),
        seed=int(seed),
        training=training,
        dependencies=dependency_versions(),
        git_commit=_git_commit(),
        artifact_id=artifact_id,
    )


def metadata_path(checkpoint: str | Path) -> Path:
    path = Path(checkpoint)
    return path.with_suffix(path.suffix + ".metadata.json")


def write_checkpoint_metadata(checkpoint: str | Path, metadata: CheckpointMetadata) -> Path:
    path = metadata_path(checkpoint)
    path.write_text(json.dumps(metadata.to_dict(), indent=2, sort_keys=True) + "\n")
    return path


def save_posterior(
    posterior: BayesFlowEstimator | LIFlowMatchingPosterior,
    checkpoint: str | Path,
    metadata: CheckpointMetadata,
) -> Path:
    """Save a supported posterior and its required metadata sidecar."""
    path = Path(checkpoint)
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(posterior, JointLISequenceEstimator):
        if posterior.posterior is None:
            raise RuntimeError("cannot save an unfitted BayesFlow estimator")
        with path.open("wb") as handle:
            pickle.dump(posterior.posterior, handle)
    elif isinstance(posterior, LIFlowMatchingPosterior):
        constructor = posterior.constructor
        torch.save(
            {"method": "flow_matching", "ctor": constructor, "state_dict": posterior.state_dict()},
            path,
        )
    else:  # pragma: no cover
        raise TypeError(f"unsupported posterior type: {type(posterior).__name__}")
    write_checkpoint_metadata(path, metadata)
    return path


def _read_metadata(path: Path) -> tuple[dict[str, Any], bool]:
    canonical = metadata_path(path)
    legacy = path.with_suffix(".json")
    if canonical.exists():
        return json.loads(canonical.read_text()), False
    if legacy.exists():
        data = json.loads(legacy.read_text())
        return {
            "schema_version": "legacy",
            "method": data.get("method", "bayesflow" if path.suffix == ".pkl" else "flow_matching"),
            "architecture": data.get("architecture", "legacy"),
            "observation_length": int(data.get("observation_length", 100)),
            "k_m": int(data.get("k_m", 28)),
            "n_dyn": int(data.get("n_dyn", 127)),
            "simulator": data.get("simulator", data),
            "seed": data.get("seed", -1),
            "training": data.get("training", {}),
            "dependencies": data.get("dependencies", {}),
            "git_commit": data.get("git_commit", "unknown"),
        }, True
    return {
        "schema_version": "legacy",
        "method": "bayesflow" if path.suffix == ".pkl" else "flow_matching",
        "architecture": "legacy",
        "observation_length": 100,
        "k_m": 28,
        "n_dyn": 127,
        "simulator": EpidemicConfig().to_dict(),
        "seed": -1,
        "training": {},
        "dependencies": {},
        "git_commit": "unknown",
    }, True


def _validate_compatibility(metadata: dict[str, Any], expected: EpidemicConfig | None) -> None:
    if expected is None:
        return
    mismatches: list[str] = []
    if int(metadata["observation_length"]) != expected.observation_length:
        mismatches.append(
            f"observation_length: checkpoint={metadata['observation_length']}, requested={expected.observation_length}"
        )
    if int(metadata["k_m"]) != expected.k_m:
        mismatches.append(f"k_m: checkpoint={metadata['k_m']}, requested={expected.k_m}")
    simulator = metadata.get("simulator", {})
    for key in (
        "k_w", "latent", "phi", "sigma", "mean_kind", "lam0", "observation", "gamma",
        "infer_phi", "phi_range", "infer_sigma", "sigma_range",
    ):
        if key not in simulator:
            continue
        actual, requested = simulator[key], getattr(expected, key)
        if isinstance(requested, tuple):
            equal = np.allclose(np.asarray(actual, dtype=float), np.asarray(requested, dtype=float))
        elif isinstance(requested, bool):
            equal = actual is requested
        elif actual is not None and requested is not None and isinstance(requested, (float, int)):
            equal = np.isclose(float(actual), float(requested))
        else:
            equal = actual == requested
        if not equal:
            mismatches.append(f"{key}: checkpoint={actual!r}, requested={requested!r}")
    if mismatches:
        raise ValueError("incompatible checkpoint: " + "; ".join(mismatches))


def _load_legacy_pickle(path: Path, device: str) -> object:
    original_torch_load = torch.load

    def mapped_torch_load(*args, **kwargs):
        kwargs.setdefault("map_location", device)
        return original_torch_load(*args, **kwargs)

    torch.load = mapped_torch_load
    try:
        with path.open("rb") as handle:
            posterior = pickle.load(handle)
    finally:
        torch.load = original_torch_load
    embedding = getattr(getattr(posterior, "posterior_estimator", None), "net", None)
    embedding = getattr(embedding, "_embedding_net", None)
    per_step = getattr(embedding, "per_step", None)
    if per_step is not None and not hasattr(per_step, "observation_length"):
        per_step.observation_length = int(per_step.d_pos_embedding.num_embeddings)
        per_step.n_dyn = int(per_step.latent_pos_embedding.num_embeddings)
        per_step.k_m = per_step.n_dyn - per_step.observation_length + 1
    return posterior


class LoadedPosterior:
    """Uniform sampler around supported BayesFlow and CFM checkpoints."""

    def __init__(self, raw: object, metadata: dict[str, Any], *, device: str, legacy: bool):
        self.raw = raw
        self.metadata = metadata
        self.device = device
        self.legacy = legacy

    @property
    def observation_length(self) -> int:
        return int(self.metadata["observation_length"])

    @property
    def n_dyn(self) -> int:
        return int(self.metadata["n_dyn"])

    @torch.no_grad()
    def sample(
        self, observations: np.ndarray | torch.Tensor, n_samples: int, *, n_steps: int = 100
    ) -> PosteriorSamples:
        D = torch.as_tensor(observations, dtype=torch.float32)
        if D.ndim == 1:
            D = D[None, :]
        if D.ndim != 2 or D.shape[1] != self.observation_length:
            raise ValueError(
                f"expected observations with length {self.observation_length}, got {tuple(D.shape)}"
            )
        L_out, I_out, phi_out, sigma_out = [], [], [], []
        method = str(self.metadata["method"])
        for observation in D:
            x = observation.to(self.device)
            if method in {"flow_matching", "cfm", "conditional_flow_matching"}:
                L, I = self.raw.sample(x, n_samples, n_steps=n_steps, max_batch=128)
                samples = None
            else:
                raw = getattr(self.raw, "posterior", self.raw)
                samples = raw.sample((n_samples,), x=x, show_progress_bars=False)
                L = samples[:, : self.n_dyn]
                I = torch.expm1(samples[:, self.n_dyn : 2 * self.n_dyn]).clamp(min=0.0)
            L_out.append(L.detach().cpu().numpy())
            I_out.append(I.detach().cpu().numpy())
            if samples is not None:
                cursor = 2 * self.n_dyn
                training = self.metadata.get("training", {})
                if training.get("infer_phi"):
                    phi_out.append(samples[:, cursor].detach().cpu().numpy())
                    cursor += 1
                if training.get("infer_sigma"):
                    sigma_out.append(torch.exp(samples[:, cursor]).detach().cpu().numpy())
        return PosteriorSamples(
            L=np.stack(L_out), I=np.stack(I_out),
            phi=np.stack(phi_out) if phi_out else None,
            sigma=np.stack(sigma_out) if sigma_out else None,
        )


def load_posterior(
    checkpoint: str | Path, *, expected_config: EpidemicConfig | None = None, device: str = "cpu"
) -> LoadedPosterior:
    """Load legacy paper or versioned BayesFlow/CFM checkpoints safely."""
    path = Path(checkpoint)
    if not path.exists():
        raise FileNotFoundError(path)
    metadata, legacy = _read_metadata(path)
    _validate_compatibility(metadata, expected_config)
    method = str(metadata["method"])
    if path.suffix == ".pkl" or method in {"bayesflow", "discrete_nf", "snpe"}:
        raw = _load_legacy_pickle(path, device)
    else:
        payload = torch.load(path, map_location=device, weights_only=False)
        if isinstance(payload, LIFlowMatchingPosterior):
            raw = payload
        else:
            constructor = dict(payload.get("ctor", {}))
            constructor.setdefault("k_m", int(metadata["k_m"]))
            raw = LIFlowMatchingPosterior(**constructor)
            raw.load_state_dict(payload["state_dict"])
        raw.to(device).eval()
    return LoadedPosterior(raw, metadata, device=device, legacy=legacy)


def evaluate_posterior(
    posterior: LoadedPosterior,
    batch: EpidemicBatch,
    *, n_samples: int = 1000, interval_level: float = 0.90,
    include_samples: bool = False, n_steps: int = 100,
) -> EvaluationResult:
    """Evaluate one posterior with a stable summary/per-case/curve schema."""
    if posterior.observation_length != batch.config.observation_length:
        raise ValueError("posterior and evaluation batch use different observation lengths")
    samples = posterior.sample(batch.D, n_samples, n_steps=n_steps)
    targets = {
        "L": (batch.L, samples.L),
        "R": (np.exp(batch.L), np.exp(samples.L)),
        "I": (batch.I, samples.I),
    }
    summaries = {
        name: trajectory_metrics(truth, draws, interval_level=interval_level)
        for name, (truth, draws) in targets.items()
    }
    per_case: list[dict[str, Any]] = []
    for index in range(len(batch)):
        row: dict[str, Any] = {"case": index}
        for name, (truth, draws) in targets.items():
            row[name] = trajectory_metrics(
                truth[index : index + 1], draws[index : index + 1],
                interval_level=interval_level,
            )
        per_case.append(row)
    tail = (1.0 - interval_level) / 2.0
    curves = {
        name: {
            "truth": truth.tolist(),
            "lower": np.quantile(draws, tail, axis=1).tolist(),
            "median": np.median(draws, axis=1).tolist(),
            "upper": np.quantile(draws, 1.0 - tail, axis=1).tolist(),
        }
        for name, (truth, draws) in targets.items()
    }
    return EvaluationResult(
        metadata={
            "schema_version": "1.0", "checkpoint": posterior.metadata,
            "evaluation_seed": batch.seed, "n_cases": len(batch),
            "n_samples": n_samples, "interval_level": interval_level,
        },
        summary_metrics=summaries,
        per_case_metrics=per_case,
        curves=curves,
        posterior_samples=samples if include_samples else None,
    )
