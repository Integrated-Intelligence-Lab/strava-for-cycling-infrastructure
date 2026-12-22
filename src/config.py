"""Paths and settings shared by the whole analysis."""

import os
import pathlib

import dotenv

dotenv.load_dotenv()

DATA_DIR = pathlib.Path(os.environ.get("DATA_PATH", "data"))
RESULTS_DIR = pathlib.Path(os.environ.get("RESULTS_PATH", "results"))
FIGURES_DIR = RESULTS_DIR / "figures"
MODELS_DIR = RESULTS_DIR / "model_checkpoints"
MATCHING_DIR = RESULTS_DIR / "datasets" / "strava_infrastructure_match"

COUNTERS_DIR = DATA_DIR / "bike_counters"
INFRASTRUCTURE_DIR = DATA_DIR / "bike_infrastructure"
STRAVA_DIR = DATA_DIR / "strava_edge_data"
NETWORK_DIR = DATA_DIR / "network"

STRAVA_TOTAL_FILE = STRAVA_DIR / "strava_edge_total.parquet"
EDGE_REGIONS_FILE = STRAVA_DIR / "strava_edge_regions.parquet"
EDGES_FILE = STRAVA_DIR / "strava_edges.shp"
EDGES_WITHOUT_PATH_FILE = STRAVA_DIR / "strava_edges_without_path.parquet"
SEPARATED_PATHS_FILE = INFRASTRUCTURE_DIR / "separated_bike_infra.csv"
WEATHER_FILE = DATA_DIR / "weather" / "weather_data_complete.csv"
MERGED_FILE = DATA_DIR / "total_merged_dataset.csv"
MERGED_PER_COUNTER_FILE = DATA_DIR / "merged_datasets_per_counter.pkl"
EXCLUDED_YEARS_FILE = COUNTERS_DIR / "counter_years_to_exclude.pkl"
WEATHER_SCALER_FILE = NETWORK_DIR / "weather_scaler.json"
COUNTER_RANGES_FILE = COUNTERS_DIR / "_max_min_per_counter.json"
STRAVA_RANGES_FILE = COUNTERS_DIR / "_max_min_matched_strava_edges.json"
EDGE_LABELS_FILE = RESULTS_DIR / "datasets" / "strava_edge_infra_labels.parquet"
MODEL_FILE = MODELS_DIR / "FCNN_best_model_weights_sweep_11031850.pth"
# All trained networks that use the previous days, the published one first.
# Together they show how much an estimate depends on the training run.
COMPARABLE_MODEL_FILES = (
    MODEL_FILE,
    *(
        MODELS_DIR / f"FCNN_best_model_weights_sweep_{job}.pth"
        for job in (11031856, 11031857, 11031858, 50006657, 50006658)
    ),
)

LAMBERT_72 = 31370
WGS_84 = 4326

YEARS = (2019, 2020, 2021, 2022, 2023, 2024)
STUDY_YEAR = 2024
COUNTER_COUNT = 18

# Counter-years whose correlation with Strava is at or below this value are
# left out, because the counter was then defective for a long time.
MAX_EXCLUDED_CORRELATION = 0.0

STROKE_COUNT = 30
MIN_STROKE_LENGTH_M = 250

# Model inputs, in the order in which the network expects them: the previous
# weekdays, the day itself, the calendar and the weather.
SEQUENCE_LENGTH = 7
STRAVA_FEATURE = "strava_trips_normalised"
CALENDAR_FEATURES = (
    "month_sin",
    "month_cos",
    "wd_sin",
    "wd_cos",
    "year_normalised",
    "is_holiday",
    "any_rain",
)
WEATHER_FEATURES = ("temp_avg", "precip_quantity", "wind_speed_10m")

# Two-way paths count double in the length of the network, as Brussels
# Mobility does.
TWO_WAY_TYPES = ("Tweerichtingsfietspad", "Tweerichtings gedeeld voet/fietspad")


def enhanced_strava_file(year: int) -> pathlib.Path:
    """Returns the file with all model inputs per segment and day of a year."""
    return STRAVA_DIR / f"strava_edge_total_enhanced_{year}.parquet"
