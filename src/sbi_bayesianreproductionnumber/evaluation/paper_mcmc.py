"""Fixed-budget Poisson AR(1) fits for experiments 01–04 and 09."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from ..datasets import epidemic_config_from_mapping, load_epidemic_batch
from ..types import EpidemicBatch, EpidemicConfig
from .reference_contract import BASELINE_IDS, file_hashes, write_contract


def digest(*arrays: np.ndarray) -> str:
    """Compare archived integer inputs independently of the NPZ container."""
    return hashlib.sha256(
        b"".join(np.asarray(a, dtype="<f4").tobytes() for a in arrays)
    ).hexdigest()


def settings(config: dict) -> list[str]:
    evaluation = config["evaluation"]
    if "countries" in evaluation:
        return ["europe"]
    if "scenarios" in evaluation:
        return list(evaluation["scenarios"])
    if "gamma_grid" in evaluation:
        return ["poisson", *(f"gamma_{g}" for g in evaluation["gamma_grid"])]
    return ["swiss"] if "start_date" in evaluation else ["baseline"]


def case_ids(config: dict, setting: str, smoke: bool) -> list[int]:
    if setting == "examples":
        return config["examples"]["indices"]
    if setting == "swiss":
        return [0]
    if setting == "baseline" and not smoke:
        return list(BASELINE_IDS)
    return list(range(config["smoke" if smoke else "evaluation"]["n_cases"]))


def check_model(config: dict, smoke: bool) -> EpidemicConfig:
    simulator = dict(config["simulator"])
    if smoke:
        simulator["observation_length"] = 12
    actual = epidemic_config_from_mapping(simulator)
    if actual != EpidemicConfig(observation_length=12 if smoke else 100, lam0=300):
        raise ValueError("the matched reference requires the smooth Poisson AR(1) baseline")
    return actual


def checked_batch(config: dict, output: Path, setting: str, smoke: bool) -> EpidemicBatch:
    """Read the assumed-model batch, including misspecified data generated in 02–03."""
    stem = "paired_evaluation" if setting == "baseline" else setting
    batch = load_epidemic_batch(output / "datasets" / f"{stem}.npz")
    ids = case_ids(config, setting, smoke)
    if batch.config != check_model(config, smoke) or len(batch) != len(ids):
        raise ValueError(f"{setting}: different simulator or case count, repeat prepare")
    if setting == "baseline" and json.loads((output / "datasets/case_ids.json").read_text()) != ids:
        raise ValueError("baseline selection changed")
    if not smoke and config["input_sha256"][setting] != digest(batch.I, batch.D):
        raise ValueError(f"{setting}: counts differ from the original held-out set")
    return batch


def swiss_input(config: dict, output: Path, smoke: bool) -> np.ndarray:
    sim = check_model(config, smoke)
    with np.load(output / "swiss_observations.npz") as data:
        d = data["D"]
    if d.shape != (sim.observation_length,) or (d < 0).any() or not np.array_equal(d, np.rint(d)):
        raise ValueError("invalid Swiss counts")
    if not smoke and (
        str(config["evaluation"]["start_date"]) != "2020-08-31"
        or digest(d) != config["input_sha256"]["swiss"]
    ):
        raise ValueError("Swiss dates or counts differ from the matched 100-day study")
    return d


@dataclass(frozen=True)
class Fit:
    setting: str
    case: int
    seed: int
    chains: int
    cores: int
    warmup: int
    retained: int
    boost: int
    pooled_draws: int = 2000
    country: str | None = None

    @property
    def name(self) -> str:
        if self.country:
            return self.country
        if self.setting == "examples":
            return f"index_{self.case:03d}"
        return "swiss" if self.setting == "swiss" else f"{self.setting}_{self.case:03d}"

    def run(self, root: Path, output: Path, detections: np.ndarray) -> None:
        directory = output / "mcmc" / self.name
        manifest = directory / "inputs/manifest.json"
        write_contract(
            manifest.parent,
            detections,
            dataset_id=self.name,
            observed_start=date(2020, 8, 31) if self.setting in ("swiss", "europe") else None,
        )
        subprocess.run(
            [
                "Rscript",
                "--vanilla",
                "src/R/run_ar1.R",
                "--manifest",
                str(manifest),
                "--output-dir",
                str(directory),
                "--fixed-total",
                str(self.warmup + self.retained),
                "--warmup",
                str(self.warmup),
                "--chains",
                str(self.chains),
                "--cores",
                str(self.cores),
                "--boost-i",
                str(self.boost),
                "--pooled-draws",
                str(self.pooled_draws),
                "--seed",
                str(self.seed),
            ],
            cwd=root,
            check=True,
        )

    def verify(self, output: Path, detections: np.ndarray) -> dict:
        """A fixed-length fit must be complete, irrespective of how well it mixed."""
        directory = output / "mcmc" / self.name
        if not (directory / "completed.flag").is_file():
            raise ValueError(f"incomplete MCMC campaign, missing {self.name}")
        inputs = directory / "inputs"
        metadata = json.loads((directory / "metadata.json").read_text())
        expected = {
            "seed": self.seed,
            "chains": self.chains,
            "pooled_draws": self.pooled_draws,
            "warmup": self.warmup,
            "boost_I": self.boost,
            "max_retained": self.retained,
            "manifest_md5": file_hashes(inputs / "manifest.json")["md5"],
        }
        if (
            metadata["dataset"] != self.name
            or not metadata["completed"]
            or any(metadata["config"][k] != v for k, v in expected.items())
        ):
            raise ValueError(f"inconsistent MCMC settings for {self.name}")
        manifest = json.loads((inputs / "manifest.json").read_text())
        for entry in manifest["files"].values():
            if file_hashes(inputs / entry["path"])["sha256"] != entry["sha256"]:
                raise ValueError(f"modified MCMC inputs for {self.name}")
        if not np.array_equal(np.loadtxt(inputs / "detections.csv", skiprows=1), detections):
            raise ValueError(f"MCMC and neural detections differ for {self.name}")
        return metadata


def fits(config: dict, setting: str, smoke: bool) -> list[Fit]:
    if setting == "examples":
        params = config["examples"]
        seed_base = params["seed"]
        pooled = params["posterior_draws"]
    elif setting == "europe":
        params = config["evaluation"]["mcmc"]
        seed_base = config["seeds"]["mcmc"]
        pooled = config["evaluation"]["posterior_draws"]
    else:
        params = config["mcmc"]
        seed_base = config["seeds"]["mcmc"]
        pooled = 2000
    jobs = []
    for case in case_ids(config, setting, smoke):
        seed = int(seed_base)
        if setting == "baseline":
            # 86, 99 and 143 used the pilot seed. Case 99 replays the pilot prefix.
            if case not in (86, 99, 143):
                seed += 10007 * case
        elif setting.startswith("O"):
            seed += 10000 * (int(setting[1:]) - 1) + case
        else:
            seed += case
        jobs.append(
            Fit(
                setting,
                case,
                seed,
                2 if smoke else params["chains"],
                1 if smoke else params["cores"],
                2 if smoke else params["burn_in"],
                8 if smoke else params["retained_per_chain"],
                params["boost_i"],
                pooled,
                config["evaluation"]["countries"][case] if setting == "europe" else None,
            )
        )
    return jobs


def quantiles(path: Path, n_days: int) -> dict[str, np.ndarray]:
    """Full pooled draws determine medians and intervals, including at the boundary."""
    frame = pd.read_csv(path / "quantiles_all_retained.csv")
    result = {}
    for target in ("L", "log1p_I", "I", "R"):
        rows = frame[frame.target == target]
        values = rows[["q025", "q05", "q50", "q95", "q975"]].to_numpy().T
        if (
            not np.array_equal(rows["index"], np.arange(n_days))
            or not np.isfinite(values).all()
            or (np.diff(values, axis=0) < 0).any()
        ):
            raise ValueError(f"invalid quantiles for {path.name}/{target}")
        result[target] = values
    return result


def figure_detections(here: Path, config: dict, output: Path, setting: str, smoke: bool):
    """Match the series and case order used by the neural estimates."""
    sim = check_model(config, smoke)
    if setting == "examples":
        with np.load(here / "examples.npz") as data:
            np.testing.assert_array_equal(data["index"], config["examples"]["indices"])
            counts = data["D"]
        if digest(counts) != config["input_sha256"]["examples"]:
            raise ValueError("Figure 3 detections differ from the frozen examples")
    else:
        study = config["evaluation"]
        if str(study["window_start"]) != "2020-08-31":
            raise ValueError("European observation dates changed")
        with np.load(output / "eu_observations.npz") as data:
            countries = study["countries"][:1] if smoke else study["countries"]
            if data["countries"].tolist() != countries:
                raise ValueError("European country order changed")
            counts = data["D"]
        key = hashlib.sha256(np.asarray(counts, dtype="<i8").tobytes()).hexdigest()
        if not smoke and key != config["input_sha256"]:
            raise ValueError("European detections differ from the archived inputs")
    if counts.shape != (len(case_ids(config, setting, smoke)), sim.observation_length):
        raise ValueError(f"expected one {sim.observation_length}-day detection series per dataset")
    return counts


def verify_figure_fits(here: Path, config: dict, output: Path, setting: str) -> None:
    """Reject partial or mismatched fits before combining them with neural estimates."""
    if not (output / "mcmc").is_dir():
        return
    smoke = output.name == ".smoke"
    counts = figure_detections(here, config, output, setting, smoke)
    for job, d in zip(fits(config, setting, smoke), counts, strict=True):
        job.verify(output, d)


def run(here: Path) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--smoke", action="store_true", help="two chains of ten iterations for testing"
    )
    parser.add_argument(
        "--plan", action="store_true", help="show jobs without fitting or loading data"
    )
    config = yaml.safe_load((here / "config.yaml").read_text())
    parser.add_argument("--dataset", help="run one exact identifier from --plan")
    parser.set_defaults(examples=False)
    if "examples" in config:
        parser.add_argument("--examples", action="store_true", help="fit Figure 3 instead of Table 2")
    args = parser.parse_args()
    output = here / (".smoke" if args.smoke else "outputs")
    if args.examples:
        if args.smoke:
            parser.error("--examples selects the four full Figure 3 fits in experiment 01")
        output = output / "examples"
    count = 0
    for setting in (["examples"] if args.examples else settings(config)):
        jobs = fits(config, setting, args.smoke)
        if args.dataset:
            jobs = [job for job in jobs if job.name == args.dataset]
        if not jobs:
            continue
        count += len(jobs)
        if args.plan:
            for job in jobs:
                print(
                    f"{job.name} seed={job.seed} chains={job.chains} warmup={job.warmup} "
                    f"retained={job.retained} boost_I={job.boost} pooled={job.pooled_draws}"
                )
            continue
        if setting in ("examples", "europe"):
            data = figure_detections(here, config, output, setting, args.smoke)
        elif setting == "swiss":
            data = swiss_input(config, output, args.smoke)[None, :]
        else:
            data = checked_batch(config, output, setting, args.smoke).D
        ids = case_ids(config, setting, args.smoke)
        for job in jobs:
            print(f"Fitting {job.name}", flush=True)
            job.run(here.parents[1], output, data[ids.index(job.case)])
    if not count:
        parser.error("unknown --dataset, see --plan")
    print(f"{count} dataset(s) {'planned' if args.plan else 'completed'}.")
