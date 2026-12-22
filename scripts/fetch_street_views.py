"""Downloads the street-level photos of the website.

Usage:
    uv run python scripts/fetch_street_views.py

Reads the photos from site/street_views.json and writes one WebP per view to
site/street_views. The photos come from Panoramax, where volunteers share them
under CC BY-SA 4.0. Faces and number plates are already blurred there.
"""

from concurrent import futures
import io
import json
import logging
import pathlib

import numpy as np
from PIL import Image
from PIL import ImageOps
import requests

from src import street_views

SITE_DIR = pathlib.Path(__file__).resolve().parents[1] / "site"
SERVICE_URL = "https://api.panoramax.xyz/api/search"
WEBP_QUALITY = 70
PARALLEL_DOWNLOADS = 4


def fetch_view(view: dict) -> Image.Image:
    """Downloads one photo and turns it into a normal view.

    Args:
        view: Entry of site/street_views.json.

    Returns:
        The view.

    Raises:
        ValueError: Panoramax no longer has the photo.
    """
    response = requests.get(SERVICE_URL, params={"ids": view["id"]}, timeout=45)
    response.raise_for_status()
    items = response.json()["features"]
    if not items:
        raise ValueError(f"Photo {view['id']} no longer exists.")
    content = requests.get(items[0]["assets"]["hd"]["href"], timeout=60)
    content.raise_for_status()
    photo = Image.open(io.BytesIO(content.content)).convert("RGB")
    if view["heading"] is None:
        # An ordinary photo is only cut to the right shape.
        return ImageOps.fit(
            photo, (street_views.WIDTH_PX, street_views.HEIGHT_PX)
        )
    pixels = street_views.view_from_panorama(
        np.asarray(photo),
        items[0]["properties"]["view:azimuth"],
        view["heading"],
    )
    return Image.fromarray(pixels)


def main() -> None:
    """Downloads all photos that are not there yet."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    folder = SITE_DIR / "street_views"
    folder.mkdir(exist_ok=True)
    views = json.loads((SITE_DIR / "street_views.json").read_text("utf-8"))
    missing = {
        folder / f"{view['id']}_{view['heading']}.webp": view
        for view in views["views"]
    }
    missing = {p: view for p, view in missing.items() if not p.exists()}
    with futures.ThreadPoolExecutor(PARALLEL_DOWNLOADS) as pool:
        photos = pool.map(fetch_view, missing.values())
        for path, photo in zip(missing, photos, strict=True):
            photo.save(path, quality=WEBP_QUALITY, method=6)
            logging.info("%s: %d kB", path.name, path.stat().st_size // 1000)


if __name__ == "__main__":
    main()
