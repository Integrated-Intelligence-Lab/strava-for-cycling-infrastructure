"""Downloads the aerial photos of the website.

Usage:
    uv run python scripts/fetch_aerial_photos.py

Reads the locations from site/photos.json and writes one JPEG per street to
site/photos. The photos come from the National Geographic Institute (NGI) of
Belgium.
"""

import io
import json
import logging
import pathlib

from PIL import Image
import requests

from src import aerial_photos

SITE_DIR = pathlib.Path(__file__).resolve().parents[1] / "site"
SERVICE_URL = "https://wms.ngi.be/inspire/ortho/service"
JPEG_QUALITY = 72


def fetch_photo(photo: dict) -> Image.Image:
    """Downloads one photo.

    Args:
        photo: Entry of site/photos.json.

    Returns:
        The photo.
    """
    response = requests.get(
        SERVICE_URL,
        params={
            "service": "WMS",
            "version": "1.3.0",
            "request": "GetMap",
            "layers": "orthoimage_coverage",
            "styles": "",
            "crs": f"EPSG:{aerial_photos.LAMBERT_2008}",
            "bbox": ",".join(map(str, aerial_photos.photo_bounds(photo))),
            "width": aerial_photos.WIDTH_PX,
            "height": aerial_photos.HEIGHT_PX,
            "format": "image/jpeg",
        },
        timeout=45,
    )
    response.raise_for_status()
    return Image.open(io.BytesIO(response.content)).convert("RGB")


def main() -> None:
    """Downloads all photos."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    folder = SITE_DIR / "photos"
    folder.mkdir(exist_ok=True)
    photos = json.loads((SITE_DIR / "photos.json").read_text("utf-8"))
    for photo in photos["photos"]:
        path = folder / f"{photo['street']}.jpg"
        fetch_photo(photo).save(path, quality=JPEG_QUALITY, optimize=True)
        logging.info("%s: %d kB", path.name, path.stat().st_size // 1000)


if __name__ == "__main__":
    main()
