"""Searches for the best network with random settings.

Usage:
    uv run python scripts/training/sweep.py --runs 100
    uv run python scripts/training/sweep.py --runs 1 --offline

Logs all runs to Weights & Biases, unless --offline is given. Settings are
compared on the validation set. Only the best network is tested on the test
set, once, at the end. Its weights and scores are written to
results/model_checkpoints/.
"""

import argparse
import copy
import dataclasses
import json
import logging
import os
import random

import numpy as np
import torch
from torch import nn
from torch.utils import data
import wandb

from src import config
from src import network
from src import network_datasets

PROJECT = "strava_for_cycling_infrastructure"
BATCH_SIZE = 10_000
# Epochs without improvement on the validation set before a run stops.
PATIENCE = 25
MIN_IMPROVEMENT = 1e-4


@dataclasses.dataclass(frozen=True)
class Settings:
    """Settings of one run."""

    learning_rate: float
    num_shared_layers: int
    shared_width: int
    num_head_layers: int
    head_width: int
    epochs: int


def random_settings(generator: random.Random) -> Settings:
    """Draws settings at random."""
    return Settings(
        learning_rate=generator.uniform(1e-5, 5e-3),
        num_shared_layers=generator.randint(1, 4),
        shared_width=generator.randint(8, 256),
        num_head_layers=generator.randint(1, 4),
        head_width=generator.randint(4, 64),
        epochs=generator.randint(100, 500),
    )


def load_set(name: str) -> network_datasets.FCNNDataset:
    """Loads a set that split_training_data.py wrote."""
    arrays = np.load(config.NETWORK_DIR / f"{name}_minmax.npz")
    return network_datasets.FCNNDataset(**arrays)


def mean_absolute_error(
    model: network.MultiHeadNetwork, dataset: network_datasets.FCNNDataset
) -> float:
    """Returns the mean absolute error in cyclists per day."""
    ranges = network.load_counter_ranges()
    counter_ids = dataset.counter_ids.numpy()
    predicted = network.predict(
        model, dataset.inputs.numpy(), counter_ids, ranges
    )
    counted = network.to_cyclists(dataset.targets.numpy(), counter_ids, ranges)
    return float(np.abs(predicted - counted).mean())


def train(
    settings: Settings,
    training: network_datasets.FCNNDataset,
    validation: network_datasets.FCNNDataset,
    device: torch.device,
) -> tuple[network.MultiHeadNetwork, float]:
    """Trains one network.

    Args:
        settings: Settings of the run.
        training: Training set.
        validation: Validation set, which decides when to stop.
        device: Where to train.

    Returns:
        The network from its best epoch, and its validation error.
    """
    model = network.MultiHeadNetwork(
        input_dim=training.inputs.shape[1],
        num_shared_layers=settings.num_shared_layers,
        shared_width=settings.shared_width,
        num_head_layers=settings.num_head_layers,
        head_width=settings.head_width,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.learning_rate)
    batches = data.DataLoader(training, batch_size=BATCH_SIZE, shuffle=True)
    best_error, best_weights, waited = float("inf"), None, 0
    for _ in range(settings.epochs):
        network.train_loop(batches, model, nn.MSELoss(), optimizer)
        error = mean_absolute_error(model, validation)
        if error < best_error - MIN_IMPROVEMENT:
            best_error, waited = error, 0
            best_weights = copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= PATIENCE:
                break
    model.load_state_dict(best_weights)
    return model, best_error


def main() -> None:
    """Trains the networks and keeps the best."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--offline", action="store_true", help="do not use Weights & Biases"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    torch.manual_seed(args.seed)
    generator = random.Random(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    training, validation = load_set("train"), load_set("val")
    job = os.environ.get("SLURM_JOB_ID", "local")

    best_model, best_settings, best_error = None, None, float("inf")
    for number in range(args.runs):
        settings = random_settings(generator)
        model, error = train(settings, training, validation, device)
        logging.info("Run %d: validation MAE %.1f, %s", number, error, settings)
        if not args.offline:
            with wandb.init(
                project=PROJECT, group=job, config=dataclasses.asdict(settings)
            ) as run:
                run.log({"validation_mae": error})
        if error < best_error:
            best_model, best_settings, best_error = model, settings, error

    test_error = mean_absolute_error(best_model, load_set("test"))
    logging.info("Best: validation %.1f, test %.1f", best_error, test_error)
    torch.save(best_model.state_dict(), config.MODELS_DIR / f"sweep_{job}.pth")
    summary = {
        "validation_mae": best_error,
        "test_mae": test_error,
        "settings": dataclasses.asdict(best_settings),
    }
    path = config.MODELS_DIR / f"sweep_{job}.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
