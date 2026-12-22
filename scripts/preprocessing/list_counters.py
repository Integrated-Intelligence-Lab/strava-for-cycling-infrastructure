"""Lists the names of the automatic counters.

Usage:
    uv run python scripts/preprocessing/list_counters.py
"""

import json

import pandas as pd

from src import config


def main() -> None:
    """Writes the names in the order of the metadata of Brussels Mobility."""
    metadata = pd.read_csv(
        config.COUNTERS_DIR / "raw" / "_counters_metadata.csv",
        usecols=["device_name"],
    )
    names = metadata["device_name"].unique().tolist()
    path = config.COUNTERS_DIR / "_bike_counters_IDs.json"
    with open(path, "w", encoding="utf-8") as file:
        json.dump(names, file)


if __name__ == "__main__":
    main()
