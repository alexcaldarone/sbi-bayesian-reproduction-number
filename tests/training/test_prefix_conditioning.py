from __future__ import annotations

import torch

from sbi_bayesianreproductionnumber.models.sbi import PrefixEpidemicEmbedding
from sbi_bayesianreproductionnumber.training.prefix_conditioning import (
    build_prefix_conditioning,
    unpack_prefix_conditioning,
)


def test_prefix_conditioning_layout_and_mask():
    D = torch.arange(20, dtype=torch.float32).reshape(2, 10)
    encoded = build_prefix_conditioning(D, torch.tensor([4, 7]))
    assert encoded.shape == (2, 31)
    counts, mask, time, cutoff = unpack_prefix_conditioning(encoded)
    assert torch.equal(counts[0, 4:], torch.zeros(6))
    assert mask[0].sum() == 4 and mask[1].sum() == 7
    assert time[0, 0] == 0 and time[0, -1] == 1
    torch.testing.assert_close(cutoff[:, 0], torch.tensor([3 / 9, 6 / 9]))


def test_padding_values_cannot_change_embedding():
    first = torch.arange(10, dtype=torch.float32).unsqueeze(0)
    second = first.clone()
    second[:, 6:] = 1e6
    encoded_first = build_prefix_conditioning(first, 6)
    encoded_second = build_prefix_conditioning(second, 6)
    assert torch.equal(encoded_first, encoded_second)
    embedding = PrefixEpidemicEmbedding(
        summary_dim=8, cnn_branch_channels=2, lstm_hidden=8, lstm_layers=1,
    ).eval()
    with torch.no_grad():
        assert torch.equal(embedding(encoded_first), embedding(encoded_second))
