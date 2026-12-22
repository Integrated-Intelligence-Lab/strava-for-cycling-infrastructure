"""Compares the network with a straight line, on the test days of the counters.

Usage:
    uv run python scripts/evaluation/evaluate_model.py

The straight line is fitted per counter and only uses the Strava trips of the
day itself. Also shows how well the network does at a counter when it borrows
the head of the nearest other counter, as an indication for streets that have
no counter of their own.
"""

import logging

from src import evaluation

METHODS = ["network", "line", "borrowed"]


def main() -> None:
    """Prints the errors."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    days = evaluation.test_predictions()
    errors = days[METHODS].sub(days["counted"], axis=0).abs()
    per_counter = errors.groupby(days["counter"]).mean()
    counted = days.groupby("counter")["counted"].mean()
    low, high = evaluation.difference_interval(
        errors["network"], errors["line"], days["counter"]
    )
    logging.info(
        "Mean error per counter:\n%s\n",
        per_counter.assign(counted=counted).round(),
    )
    logging.info("Mean error over all days:\n%s\n", errors.mean().round())
    logging.info(
        "Mean relative error:\n%s\n",
        per_counter.div(counted, axis=0).mean().round(3),
    )
    logging.info(
        "Network minus line: %.0f cyclists (95%% interval %.0f to %.0f). "
        "The line is better at %d of %d counters.",
        (errors["network"] - errors["line"]).mean(),
        low,
        high,
        (per_counter["line"] < per_counter["network"]).sum(),
        len(per_counter),
    )


if __name__ == "__main__":
    main()
