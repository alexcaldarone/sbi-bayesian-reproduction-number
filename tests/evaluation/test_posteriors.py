"""Posterior-adapter loading + uniform sampling seam."""

from __future__ import annotations

import torch

from sbi_bayesianreproductionnumber.evaluation.posteriors import (
    FlowAdapter,
    LTauFlowAdapter,
    SbiPosteriorAdapter,
    load_posterior,
)
from sbi_bayesianreproductionnumber.models.sbi import LIFlow, LTauFlow
from sbi_bayesianreproductionnumber.simulator.constants import N_DYN, T


def test_load_li_flow_checkpoint_sniffed(tmp_path):
    ctor = {"lstm_hidden": 8, "gru_hidden": 8}
    model = LIFlow(**ctor)
    ckpt = tmp_path / "li_flow.pt"
    torch.save({"state_dict": model.state_dict(), "ctor": ctor}, ckpt)  # no 'method' key

    adapter = load_posterior(ckpt)                       # must sniff li_flow from i_head.*
    assert isinstance(adapter, FlowAdapter)
    assert adapter.kind == "li_flow"
    assert adapter.targets == {"L", "I"}

    D = torch.zeros(2, T)
    out = adapter.sample_paths_batch(D, n=4)
    assert set(out) == {"L", "I"}
    assert out["L"].shape == (2, 4, N_DYN)
    assert out["I"].shape == (2, 4, N_DYN)


def test_load_ltau_flow_checkpoint_sniffed(tmp_path):
    ctor = {"lstm_hidden": 8, "gru_hidden": 8}
    model = LTauFlow(**ctor)
    ckpt = tmp_path / "ltau.pt"
    torch.save({"state_dict": model.state_dict(), "ctor": ctor}, ckpt)

    adapter = load_posterior(ckpt)                       # sniff ltau_flow from tau_head.*
    assert isinstance(adapter, LTauFlowAdapter)
    assert adapter.targets == {"L", "tau2"}

    out = adapter.sample_paths_batch(torch.zeros(1, T), n=5)
    assert out["L"].shape == (1, 5, N_DYN)
    assert out["tau2"].shape == (1, 5)
    assert (out["tau2"] >= 0).all()


def test_sbi_adapter_splits_joint_columns(fake_posterior):
    adapter = SbiPosteriorAdapter(fake_posterior)
    assert adapter.targets == {"L", "tau2"}
    out = adapter.sample_paths_batch(torch.zeros(3, T), n=6)
    assert out["L"].shape == (3, 6, N_DYN)
    assert out["tau2"].shape == (3, 6)
    assert (out["tau2"] >= 0).all()


def test_legacy_embedding_keys_are_remapped(tmp_path):
    # simulate a pre-refactor checkpoint: embedding.encoder.X stored flat as embedding.X
    ctor = {"lstm_hidden": 8, "gru_hidden": 8}
    sd = LIFlow(**ctor).state_dict()
    legacy = {k.replace("embedding.encoder.", "embedding.", 1): v for k, v in sd.items()}
    assert any(k.startswith("embedding.block") for k in legacy)   # genuinely flattened
    ckpt = tmp_path / "legacy.pt"
    torch.save({"state_dict": legacy, "ctor": ctor}, ckpt)

    adapter = load_posterior(ckpt)                                # must remap and load
    out = adapter.sample_paths_batch(torch.zeros(1, T), n=3)
    assert out["L"].shape == (1, 3, N_DYN)


def test_explicit_method_override(tmp_path):
    ctor = {"lstm_hidden": 8, "gru_hidden": 8}
    model = LIFlow(**ctor)
    ckpt = tmp_path / "model.pt"
    torch.save({"state_dict": model.state_dict(), "ctor": ctor}, ckpt)
    adapter = load_posterior(ckpt, kind="li_flow")
    assert isinstance(adapter, FlowAdapter)
