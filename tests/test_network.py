"""Tests the network and its training."""

import numpy as np
import pytest
import torch
from torch import nn
from torch.utils import data

from src import network
from src import network_datasets


def _dataset(count: int = 64) -> network_datasets.FCNNDataset:
    generator = np.random.default_rng(0)
    return network_datasets.FCNNDataset(
        inputs=generator.normal(size=(count, 4)),
        targets=generator.normal(size=count),
        counter_ids=generator.integers(1, 4, size=count),
    )


def _model() -> network.MultiHeadNetwork:
    torch.manual_seed(0)
    return network.MultiHeadNetwork(
        input_dim=4, num_shared_layers=1, shared_width=8, num_heads=3
    )


def test_loss_compares_each_prediction_with_its_own_target() -> None:
    """The reported loss is that of the head of each day's own counter."""
    dataset, model = _dataset(), _model()
    with torch.no_grad():
        own_head = model(dataset.inputs)[
            torch.arange(len(dataset)), dataset.counter_ids - 1
        ]
    expected = ((own_head - dataset.targets) ** 2).mean().item()
    loss = network.train_loop(
        data.DataLoader(dataset, batch_size=len(dataset)),
        model,
        nn.MSELoss(),
        torch.optim.SGD(model.parameters(), lr=0.0),
    )
    assert loss == pytest.approx(expected, rel=1e-5)


def test_training_reduces_the_loss() -> None:
    """The network can learn a small dataset."""
    model = _model()
    batches = data.DataLoader(_dataset(), batch_size=64)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    losses = [
        network.train_loop(batches, model, nn.MSELoss(), optimizer)
        for _ in range(200)
    ]
    assert losses[-1] < 0.2 * losses[0]


def test_predictions_use_the_head_and_range_of_the_counter() -> None:
    """Counts are converted with the range of the right counter."""
    model, dataset = _model(), _dataset(3)
    ranges = np.array([[0, 100], [50, 250], [10, 20]])
    predicted = network.predict(model, dataset.inputs, [1, 2, 3], ranges)
    with torch.no_grad():
        outputs = model(dataset.inputs).diagonal().numpy()
    expected = outputs * [100, 200, 10] + [0, 50, 10]
    np.testing.assert_allclose(predicted, expected, rtol=1e-5)
