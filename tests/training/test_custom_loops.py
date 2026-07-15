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


def test_train_flow_accepts_parent_disjoint_validation_data():
    train_n, val_n, batch = 9, 5, 2
    train = tuple(torch.zeros(train_n, width) for width in (5, 5, 3))
    validation = tuple(torch.zeros(val_n, width) for width in (5, 5, 3))
    model = RecordingFlow()
    train_flow(
        model,
        (train[0], train[1]),
        train[2],
        n_epochs=1,
        batch=batch,
        device="cpu",
        validation_data=((validation[0], validation[1]), validation[2]),
    )
    assert sum(model.eval_batch_sizes) == val_n
    assert max(model.eval_batch_sizes) <= batch
