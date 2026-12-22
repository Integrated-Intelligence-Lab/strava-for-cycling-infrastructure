"""Turns 360-degree street photos into normal views for the website."""

import numpy as np

WIDTH_PX, HEIGHT_PX = 960, 640
FIELD_OF_VIEW_DEG = 85
# Looks slightly down, so that the road surface is visible.
PITCH_DEG = -12


def view_from_panorama(
    panorama: np.ndarray, center_heading: float, heading: float
) -> np.ndarray:
    """Cuts a normal view out of a 360-degree photo.

    Args:
        panorama: Pixels of the photo, in equirectangular projection.
        center_heading: Compass direction of the middle of the photo.
        heading: Compass direction to look in.

    Returns:
        The pixels of the view.
    """
    height, width = panorama.shape[:2]
    depth = WIDTH_PX / 2 / np.tan(np.radians(FIELD_OF_VIEW_DEG / 2))
    right, up = np.meshgrid(
        np.arange(WIDTH_PX) - WIDTH_PX / 2,
        HEIGHT_PX / 2 - np.arange(HEIGHT_PX),
    )
    pitch = np.radians(PITCH_DEG)
    ahead = depth * np.cos(pitch) - up * np.sin(pitch)
    up = up * np.cos(pitch) + depth * np.sin(pitch)
    longitude = np.arctan2(right, ahead) + np.radians(heading - center_heading)
    latitude = np.arctan2(up, np.hypot(right, ahead))
    columns = (longitude / (2 * np.pi) + 0.5) % 1 * width
    rows = (0.5 - latitude / np.pi) * height
    return panorama[
        rows.astype(int).clip(0, height - 1),
        columns.astype(int).clip(0, width - 1),
    ]
