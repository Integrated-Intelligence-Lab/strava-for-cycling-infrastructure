# Code style

Based on the Google style guides for
[Python](https://google.github.io/styleguide/pyguide.html),
[JavaScript](https://google.github.io/styleguide/jsguide.html) and
[HTML/CSS](https://google.github.io/styleguide/htmlcssguide.html).
Where this file is silent, they apply.

## Layout

- 80 characters per line. Indent with 4 spaces in Python, 2 in HTML, CSS and
  JavaScript.
- Imports at the top, one per line, grouped: standard library, third-party,
  this repository.
- Import modules, not single functions: `from src import network`, then
  `network.predict(...)`. No `import *`.

## Names

- `snake_case` for functions, variables and files, `CapWords` for classes,
  `UPPER_CASE` for constants, a leading `_` for internal helpers.
- Descriptive names, with the unit where it matters: `length_m`,
  `trips_per_weekday`. No `temp`, `df2` or `xxxx`.

## Functions

- One job each. Consider splitting above about 40 lines.
- Type hints on every public function. No lists or dictionaries as default
  values.
- Scripts have a `main()` behind `if __name__ == "__main__":`. Importing a file
  never loads data or writes files.

## Docstrings and comments

- Every module and public function has a docstring: one summary line, then
  `Args:`, `Returns:` and `Raises:` where they apply.
- Comments explain why, not what. No commented-out code.
- Open points: `TODO: <link or issue> - <what>`.

```python
def daily_median(trips: pd.DataFrame, value_column: str) -> pd.DataFrame:
    """Summarises a stroke by the median of its segments per day.

    Args:
        trips: One row per segment and day, with `stroke_index` and `date`.
        value_column: Column to summarise.

    Returns:
        One row per stroke and day.
    """
```

## Errors

- Catch specific exceptions, never a bare `except:`.
- Raise clear errors for bad input. Don't rely on `assert` outside tests.
- No `eval` or `exec`.

## Efficiency (our own additions)

- Work on whole columns with pandas, NumPy or GeoPandas instead of looping over
  rows. Use a spatial index or join for geometry.
- Read only the columns you need. Store large tables as Parquet. Write a file
  once, not inside a loop.
- Measure before optimising, and keep the clearer version if the gain is small.

## Data and results (our own additions)

- Shared logic lives in `src/`, and scripts only call it.
- Paths come from `.env`. Settings are named constants.
- Coordinates are in Lambert 72 (EPSG:31370) unless the name says otherwise.
- Published numbers come from `site/data.json`, never typed in by hand.
- No Strava segment data in git.

## Before committing

```bash
uv run ruff format .
uv run ruff check .
uv run pytest
```

Tests marked `data` need the licensed local data and are skipped without it.
Notebooks hold only analysis and figures and run from top to bottom. The full
docstring and type hint rules don't apply there.
