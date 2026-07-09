from __future__ import annotations

import torch
from torch import nn

from sbi_bayesianreproductionnumber.training.custom_loops import train_flow


class RecordingFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.offset = nn.Parameter(torch.tensor(0.0))
        self.eval_batch_sizes: list[int] = []

    def log_prob(self, L, I, D):
        batch = L.shape[0]
        if not self.training:
            self.eval_batch_sizes.append(batch)
        return self.offset.expand(batch)


def test_train_flow_batches_validation_evaluation():
    n, batch = 23, 4
    L = torch.zeros(n, 5)
    I = torch.zeros(n, 5)
    D = torch.zeros(n, 3)
    model = RecordingFlow()

    train_flow(
        model,
        (L, I),
        D,
        n_epochs=1,
        batch=batch,
        val_frac=0.4,
        device="cpu",
        log_every=1,
    )

    assert model.eval_batch_sizes
    assert max(model.eval_batch_sizes) <= batch
    assert sum(model.eval_batch_sizes) == int(0.4 * n)
