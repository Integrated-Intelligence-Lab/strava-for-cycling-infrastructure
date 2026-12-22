"""Places the aerial photos of the website on the map."""

import geopandas as gpd
import shapely

from src import config

# The photo service does not know Lambert 72, only its successor.
LAMBERT_2008 = 3812
WIDTH_PX, HEIGHT_PX = 1050, 700


def photo_width_m(photo: dict) -> float:
    """Returns the width of a photo in metres."""
    return 2 * photo["half_height_m"] * WIDTH_PX / HEIGHT_PX


def photo_bounds(photo: dict) -> tuple[float, float, float, float]:
    """Returns the area of a photo in Lambert 2008.

    Args:
        photo: Entry of site/photos.json, with `center` and `half_height_m`.

    Returns:
        The lowest x and y, and the highest x and y.
    """
    center = gpd.GeoSeries(
        [shapely.Point(photo["center"])], crs=config.LAMBERT_72
    ).to_crs(LAMBERT_2008)[0]
    half_height = photo["half_height_m"]
    half_width = photo_width_m(photo) / 2
    return (
        center.x - half_width,
        center.y - half_height,
        center.x + half_width,
        center.y + half_height,
    )


def lines_in_photo(photo: dict, lines: gpd.GeoSeries) -> list[list[list[int]]]:
    """Converts the visible part of lines to pixels.

    Args:
        photo: Entry of site/photos.json.
        lines: Lines in any known coordinate system.

    Returns:
        A list of [x, y] points for each line, counted from the top left.
    """
    min_x, min_y, max_x, max_y = photo_bounds(photo)
    scale = WIDTH_PX / (max_x - min_x)
    # Cuts a little outside the photo, so that no line ends are visible.
    window = shapely.box(min_x, min_y, max_x, max_y).buffer(10)
    visible = lines.to_crs(LAMBERT_2008).intersection(window)
    parts = shapely.get_parts(visible[~visible.is_empty].to_numpy())
    return [
        [
            [round((x - min_x) * scale), round((max_y - y) * scale)]
            for x, y in shapely.get_coordinates(part)
        ]
        for part in parts
        if part.geom_type == "LineString"
    ]
