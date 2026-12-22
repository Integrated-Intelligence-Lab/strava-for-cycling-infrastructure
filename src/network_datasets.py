"""Builds model inputs from daily tables."""

import numpy as np
import torch
from torch.utils import data


def build_windows(features: np.ndarray, sequence_length: int) -> np.ndarray:
    """Adds the Strava trips of the previous days to the features of each day.

    Args:
        features: One row per day in chronological order, Strava trips first.
        sequence_length: Number of previous days to add.

    Returns:
        One row per day from day `sequence_length` on: the previous days from
        oldest to most recent, followed by the features of the day itself.
    """
    if len(features) <= sequence_length:
        width = sequence_length + features.shape[1]
        return np.empty((0, width), features.dtype)
    previous = np.lib.stride_tricks.sliding_window_view(
        features[:-1, 0], sequence_length
    )
    return np.hstack([previous, features[sequence_length:]])


class FCNNDataset(data.Dataset):
    """Model inputs with the normalised count and the counter of each day."""

    def __init__(
        self, inputs: np.ndarray, targets: np.ndarray, counter_ids: np.ndarray
    ) -> None:
        """Stores the arrays as tensors.

        Args:
            inputs: One row of features per day.
            targets: Normalised count per day.
            counter_ids: Counter per day, starting at 1.
        """
        self.inputs = torch.as_tensor(inputs, dtype=torch.float32)
        self.targets = torch.as_tensor(targets, dtype=torch.float32)
        self.counter_ids = torch.as_tensor(counter_ids, dtype=torch.int64)

    def __len__(self) -> int:
        """Returns the number of days."""
        return len(self.inputs)

    def __getitem__(
        self, index: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns the inputs, target and counter of a day."""
        return (
            self.inputs[index],
            self.targets[index],
            self.counter_ids[index],
        )
