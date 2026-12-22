# Leveraging Strava Metro Data to Enhance Urban Cycling Infrastructure Development in Brussels

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)

This repository contains the code for the paper **"Leveraging Strava Metro Data to enhance urban cycling infrastructure development in Brussels"**. 

> **Note:** The raw Strava Metro data is not publicly available due to licensing restrictions. All other data used in this research can be found at:

## Overview

We look for the busiest cycling streets in Brussels that have no path separated from motor traffic, and estimate how many people ride there. The analysis combines Strava Metro, the 18 automatic counters of Brussels Mobility, the weather and the map of cycling infrastructure.

1. **Matching:** find the Strava segments that run along a separated path, and leave them out. Separated means separated from motor traffic, so painted lanes, bus lanes and cycle streets never count. The data of Brussels Mobility decide, unless photos show that they are wrong. Such places are kept in `scripts/matching/corrections.json`, with the evidence and its date.
2. **Selection:** join the remaining segments into streets and keep the 30 busiest.
3. **Estimate:** a neural network learns at the counters how Strava trips relate to all cyclists, and is then applied to these streets.

The results are on the website that `scripts/export_site_data.py` builds. A version of this analysis was published in the [Journal of Urban Mobility](https://doi.org/10.1016/j.urbmob.2026.100211) (Tori, Tori & Ginis, 2026). `main` contains later corrections, so its results can differ from the paper.

The code behind the paper is available under the tag `paper-v1`. Open it in a separate folder, so that it can't overwrite your local files:

```bash
git worktree add ../strava-paper paper-v1
```

## Project structure

```
src/                       Shared code
  config.py                Paths and settings
  loading_datasets.py      Geographic source data
  matching.py              Strava segments along a separated path
  evaluation.py            Errors at the counters
  aerial_photos.py         Lines on the aerial photos
  street_views.py          Normal views from 360-degree photos
  strokes.py               Selection of streets and estimated volumes
  network.py               The multi-head network
  network_datasets.py      Model inputs
  aux_utilities.py         Calendar, weather and counter tables
  geospatial_utilities.py  Geometry helpers
  plotting_utilities.py    Figure styling
scripts/
  preprocessing/           Source data to tables
  matching/                Segments to paths, and segments to counters
  datasets/                Model inputs and training sets
  training/                Training
  evaluation/              Error of the model, next to a simple line
  figures/                 Figures
  fetch_aerial_photos.py   Aerial photos for the website
  fetch_street_views.py    Street-level photos for the website
  export_site_data.py      Results file and website
notebooks/                 Analysis and figures of the paper
site/                      Source of the website
tests/                     Tests
data/, results/            Local files, mostly not in git
```

## Installation

### Prerequisites

- Python 3.10 or higher
- [uv](https://docs.astral.sh/uv/) - Fast Python package manager
- CUDA-capable GPU (recommended for training)

### Setup

```bash
git clone https://github.com/Integrated-Intelligence-Lab/strava-for-cycling-infrastructure.git
cd strava-for-cycling-infrastructure
uv sync
```

Create a `.env` file in the main folder:

```env
DATA_PATH=/path/to/data
RESULTS_PATH=/path/to/results
FULL_PAGE_WIDTH_CM=17
FULL_PAGE_LENGTH_CM=24
```

## Pipeline

Run the scripts in this order with `uv run python <script>`. Each script explains at the top what it reads and writes.

| Step | Script |
|---|---|
| Strava data | `scripts/preprocessing/prepare_strava_edges.py`, `merge_strava.py` |
| Counters, weather, paths | `scripts/preprocessing/list_counters.py`, `build_counter_regions.py`, `prepare_weather.py`, `select_separated_paths.py` |
| Counter region per segment | `scripts/preprocessing/assign_counter_regions.py` |
| Segments along a path | `scripts/matching/match_strava_infrastructure.py` |
| Segments at the counters | `scripts/matching/match_strava_counters.py`, followed by a check by hand |
| Model inputs | `scripts/datasets/merge_counters_strava.py`, `build_model_inputs.py`, `split_training_data.py` |
| Training | `scripts/training/sweep.py` |
| Evaluation | `scripts/evaluation/evaluate_model.py` |
| Results and website | `scripts/export_site_data.py` |
| Presentation figures | `scripts/figures/plot_presentation_figures.py` |

`site/data.json` holds the final results. The website and the presentation figures both read it.

## Development

The style rules are in [CODE_STYLE.md](CODE_STYLE.md). Before a commit:

```bash
uv run ruff format . && uv run ruff check . && uv run pytest
```

Tests that need the licensed data are skipped when it is not available.

## Citation

If you use this code in your research, please cite:

```bibtex
@article{TORI2026100211,
title = {Leveraging Strava Metro Data to enhance urban cycling infrastructure development in Brussels},
journal = {Journal of Urban Mobility},
volume = {9},
pages = {100211},
year = {2026},
issn = {2667-0917},
doi = {https://doi.org/10.1016/j.urbmob.2026.100211},
url = {https://www.sciencedirect.com/science/article/pii/S2667091726000282},
author = {Sara Tori and Floriano Tori and Vincent Ginis},
}
```

## Acknowledgments

- Strava Metro for providing the cycling data
- Brussels Mobility for bike counter and infrastructure data
