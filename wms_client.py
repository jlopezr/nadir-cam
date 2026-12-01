"""Small shared client for retrieving map images from a WMS service."""

from __future__ import annotations

from io import BytesIO
from typing import Tuple

import requests
from PIL import Image


def fetch_wms_image(
    wms_url: str,
    layer: str,
    bbox_3857: Tuple[float, float, float, float],
    width_px: int,
    height_px: int,
    image_format: str,
    version: str,
    timeout_s: float,
) -> Image.Image:
    """Fetch a WMS GetMap image in EPSG:3857."""
    minx, miny, maxx, maxy = bbox_3857
    params = {
        "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": version,
        "LAYERS": layer, "STYLES": "", "FORMAT": image_format,
        "TRANSPARENT": "FALSE", "WIDTH": str(width_px), "HEIGHT": str(height_px),
        "BBOX": f"{minx},{miny},{maxx},{maxy}",
    }
    params["CRS" if version == "1.3.0" else "SRS"] = "EPSG:3857"
    response = requests.get(wms_url, params=params, timeout=timeout_s)
    response.raise_for_status()
    content_type = response.headers.get("Content-Type", "")
    if "image" not in content_type.lower():
        raise RuntimeError(
            f"The WMS server did not return an image. Content-Type={content_type!r}. "
            f"Response={response.text[:300]!r}"
        )
    return Image.open(BytesIO(response.content)).convert("RGB")
