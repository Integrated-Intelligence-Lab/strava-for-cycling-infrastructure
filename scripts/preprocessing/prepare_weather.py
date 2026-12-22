"""Prepares the daily weather in Brussels.

Usage:
    uv run python scripts/preprocessing/prepare_weather.py

The station in Uccle does not measure wind. The wind speed is therefore the
mean of the three stations closest to it.
"""

import logging

import geopandas as gpd
import pandas as pd

from src import config
from src import loading_datasets

WIND_STATION_COUNT = 3


def load_stations(observations: pd.DataFrame) -> gpd.GeoSeries:
    """Locates the stations of the Royal Meteorological Institute.

    Args:
        observations: Daily observations with the location in `the_geom`.

    Returns:
        The point of each station in Lambert 72, by its original text.
    """
    texts = pd.Series(observations["the_geom"].unique())
    # The source gives latitude before longitude.
    degrees = texts.str.extract(r"POINT \((\S+) (\S+)\)").astype(float)
    points = gpd.points_from_xy(degrees[1], degrees[0], crs=config.WGS_84)
    return gpd.GeoSeries(points, index=texts).to_crs(config.LAMBERT_72)


def daily_weather(
    observations: pd.DataFrame, region: gpd.GeoDataFrame
) -> pd.DataFrame:
    """Combines the station in Brussels with the wind of its neighbours.

    Args:
        observations: Daily observations of all stations.
        region: Outline of the region.

    Returns:
        One row per day with the weather features of the model.
    """
    stations = load_stations(observations)
    is_in_brussels = stations.within(region.geometry.iloc[0])
    station = stations[is_in_brussels].iloc[0]
    neighbours = (
        stations[~is_in_brussels]
        .distance(station)
        .nsmallest(WIND_STATION_COUNT)
    )
    logging.info("Distance of the wind stations (m):\n%s", neighbours.round())

    observations = observations.assign(
        date=pd.to_datetime(observations["timestamp"])
    )
    in_brussels = observations["the_geom"].isin(stations[is_in_brussels].index)
    is_neighbour = observations["the_geom"].isin(neighbours.index)
    wind = observations[is_neighbour].groupby("date")["wind_speed_10m"].mean()
    weather = observations[in_brussels].set_index("date")
    weather = weather[["temp_avg", "precip_quantity"]].join(wind, how="outer")
    return weather.reset_index()


def main() -> None:
    """Writes the daily weather."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    observations = pd.read_csv(config.DATA_DIR / "weather" / "aws_1day.csv")
    region, _ = loading_datasets.loading_brussels_shape()
    daily_weather(observations, region).to_csv(config.WEATHER_FILE, index=False)


if __name__ == "__main__":
    main()
