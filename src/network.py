"""The multi-head network that turns Strava trips into cyclists."""

import json
import pathlib

import numpy as np
import torch
from torch import nn

from src import config


class MultiHeadNetwork(nn.Module):
    """Shared layers followed by a separate head for each counter region."""

    def __init__(
        self,
        input_dim: int = 18,
        num_shared_layers: int = 2,
        shared_width: int = 128,
        num_head_layers: int = 2,
        head_width: int = 32,
        num_heads: int = config.COUNTER_COUNT,
        activation: nn.Module | None = None,
    ) -> None:
        """Builds the network.

        Args:
            input_dim: Number of input features.
            num_shared_layers: Number of layers in the shared part.
            shared_width: Neurons per shared layer.
            num_head_layers: Number of layers per head. A single layer maps the
                shared part directly to the output.
            head_width: Neurons per hidden layer of a head.
            num_heads: Number of heads, one per counter region.
            activation: Activation function, SiLU by default.
        """
        super().__init__()
        activation = activation or nn.SiLU()
        shared_widths = [input_dim] + [shared_width] * num_shared_layers
        shared = []
        for width_in, width_out in zip(
            shared_widths[:-1], shared_widths[1:], strict=True
        ):
            shared += [nn.Linear(width_in, width_out), activation]
        self.shared_layers = nn.Sequential(*shared)

        head_widths = [shared_width] + [head_width] * (num_head_layers - 1)
        self.num_heads = num_heads
        self.heads = nn.ModuleList()
        for _ in range(num_heads):
            head = []
            for width_in, width_out in zip(
                head_widths[:-1], head_widths[1:], strict=True
            ):
                head += [nn.Linear(width_in, width_out), activation]
            head.append(nn.Linear(head_widths[-1], 1))
            self.heads.append(nn.Sequential(*head))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Predicts the normalised count for every region.

        Args:
            inputs: Tensor of shape (days, features).

        Returns:
            Tensor of shape (days, heads).
        """
        shared = self.shared_layers(inputs)
        return torch.cat([head(shared) for head in self.heads], dim=1)


def load_model(path: pathlib.Path = config.MODEL_FILE) -> MultiHeadNetwork:
    """Loads a trained network and derives its size from the saved weights."""
    weights = torch.load(path, map_location="cpu", weights_only=True)
    shared = [
        value
        for name, value in weights.items()
        if name.startswith("shared_layers.") and name.endswith(".weight")
    ]
    head = [
        value
        for name, value in weights.items()
        if name.startswith("heads.0.") and name.endswith(".weight")
    ]
    model = MultiHeadNetwork(
        input_dim=shared[0].shape[1],
        num_shared_layers=len(shared),
        shared_width=shared[0].shape[0],
        num_head_layers=len(head),
        head_width=head[0].shape[0],
        num_heads=len(
            {name.split(".")[1] for name in weights if "heads" in name}
        ),
    )
    model.load_state_dict(weights)
    return model.eval()


def load_counter_ranges() -> np.ndarray:
    """Loads the lowest and highest daily count of each counter, in id order."""
    with open(config.COUNTER_RANGES_FILE, encoding="utf-8") as file:
        ranges = json.load(file)
    return np.array(
        [
            (ranges[str(i)]["min"], ranges[str(i)]["max"])
            for i in range(1, len(ranges) + 1)
        ],
        dtype=float,
    )


def to_cyclists(
    normalised: np.ndarray, counter_ids: np.ndarray, ranges: np.ndarray
) -> np.ndarray:
    """Converts normalised counts back to cyclists per day."""
    low, high = ranges[np.asarray(counter_ids) - 1].T
    return normalised * (high - low) + low


def predict(
    model: MultiHeadNetwork,
    inputs: np.ndarray,
    counter_ids: np.ndarray,
    ranges: np.ndarray,
) -> np.ndarray:
    """Predicts the cyclists a counter would register.

    Args:
        model: Trained network.
        inputs: One row of features per prediction.
        counter_ids: Region of each row, starting at 1. It selects the head.
        ranges: Output of `load_counter_ranges`.

    Returns:
        Cyclists per day for each row.
    """
    counter_ids = np.asarray(counter_ids, dtype=np.int64)
    device = next(model.parameters()).device
    model.eval()
    with torch.no_grad():
        outputs = model(
            torch.as_tensor(inputs, dtype=torch.float32, device=device)
        )
    normalised = outputs.cpu().numpy()[np.arange(len(inputs)), counter_ids - 1]
    return to_cyclists(normalised, counter_ids, ranges)


def train_loop(
    batches: torch.utils.data.DataLoader,
    model: MultiHeadNetwork,
    loss_function: nn.Module,
    optimizer: torch.optim.Optimizer,
) -> float:
    """Trains the network on all batches once and returns the summed loss."""
    device = next(model.parameters()).device
    model.train()
    total_loss = 0.0
    for inputs, targets, counter_ids in batches:
        heads = counter_ids.to(device).unsqueeze(1) - 1
        outputs = model(inputs.to(device)).gather(1, heads).squeeze(1)
        loss = loss_function(outputs, targets.to(device))
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()
        total_loss += loss.item()
    return total_loss
