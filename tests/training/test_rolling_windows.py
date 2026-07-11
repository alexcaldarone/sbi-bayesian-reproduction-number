from types import SimpleNamespace

import torch

from sbi_bayesianreproductionnumber.training.rolling_windows import (
    crop_rolling_windows,
    stack_rolling_windows,
)


def _parent(T=10, k_m=3, shift=0):
    return SimpleNamespace(
        D=torch.arange(T).float() + shift,
        L=torch.arange(T + k_m - 1).float() + 10 * shift,
        I=torch.arange(T + k_m - 1).float() + 100 + 10 * shift,
    )


def test_crops_preserve_parent_alignment_without_restart():
    parents = [_parent(), _parent(shift=20)]
    crops = crop_rolling_windows(
        parents,
        window_size=4,
        windows_per_parent=5,
        boundary_fraction=0.1,
        k_m=3,
        seed=4,
    )
    assert len(crops) == 10
    for crop in crops:
        parent = parents[crop.parent_index]
        s = crop.observed_start
        assert torch.equal(crop.D, parent.D[s:s + 4])
        assert torch.equal(crop.L, parent.L[s:s + 6])
        assert torch.equal(crop.I, parent.I[s:s + 6])

    L, I, D = stack_rolling_windows(crops)
    assert L.shape == I.shape == (10, 6)
    assert D.shape == (10, 4)


def test_crop_validation_rejects_short_or_misaligned_parents():
    short = _parent(T=3)
    try:
        crop_rolling_windows([short], window_size=4, k_m=3)
    except ValueError as exc:
        assert "shorter" in str(exc)
    else:
        raise AssertionError("expected a short-parent error")

    bad = _parent()
    bad.L = bad.L[:-1]
    try:
        crop_rolling_windows([bad], window_size=4, k_m=3)
    except ValueError as exc:
        assert "latent length" in str(exc)
    else:
        raise AssertionError("expected an alignment error")
