"""Skips tests that need licensed data when it is not available."""

import pytest

from src import config


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Adds a skip marker to the tests marked `data`."""
    if (config.DATA_DIR / "paper_v1").exists():
        return
    skip = pytest.mark.skip(reason="needs the licensed data")
    for item in items:
        if "data" in item.keywords:
            item.add_marker(skip)
