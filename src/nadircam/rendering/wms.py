"""Small shared client for retrieving map images from a WMS service."""

from __future__ import annotations

from io import BytesIO
from email.utils import parsedate_to_datetime
import random
import time
from typing import Tuple

import requests
from PIL import Image


RETRIABLE_STATUS_CODES = frozenset((429, 500, 502, 503, 504))


def _retry_after_seconds(value: str | None) -> float | None:
    """Parse an HTTP Retry-After value expressed as seconds or an HTTP date."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        try:
            return max(0.0, (parsedate_to_datetime(value) - parsedate_to_datetime("Thu, 01 Jan 1970 00:00:00 GMT")).total_seconds() - time.time())
        except (TypeError, ValueError, IndexError):
            return None


def _backoff_seconds(attempt: int, retry_after: str | None) -> float:
    """Return a bounded exponential backoff, with a small amount of jitter."""
    server_delay = _retry_after_seconds(retry_after)
    if server_delay is not None:
        return min(server_delay, 60.0)
    delay = min(16.0, 1.0 * (2 ** attempt))
    return delay + random.uniform(0.0, delay * 0.1)


def fetch_wms_image(
    wms_url: str,
    layer: str,
    bbox_3857: Tuple[float, float, float, float],
    width_px: int,
    height_px: int,
    image_format: str,
    version: str,
    timeout_s: float,
    max_retries: int = 4,
) -> Image.Image:
    """Fetch a WMS GetMap image in EPSG:3857 with transient-error retries."""
    minx, miny, maxx, maxy = bbox_3857
    params = {
        "SERVICE": "WMS", "REQUEST": "GetMap", "VERSION": version,
        "LAYERS": layer, "STYLES": "", "FORMAT": image_format,
        "TRANSPARENT": "FALSE", "WIDTH": str(width_px), "HEIGHT": str(height_px),
        "BBOX": f"{minx},{miny},{maxx},{maxy}",
    }
    params["CRS" if version == "1.3.0" else "SRS"] = "EPSG:3857"
    if max_retries < 0:
        raise ValueError("max_retries must be non-negative")
    last_error: requests.RequestException | None = None
    response: requests.Response | None = None
    for attempt in range(max_retries + 1):
        response = None
        try:
            response = requests.get(wms_url, params=params, timeout=timeout_s)
            if response.status_code not in RETRIABLE_STATUS_CODES:
                response.raise_for_status()
                break
            last_error = requests.HTTPError(f"Transient WMS response {response.status_code}", response=response)
        except requests.RequestException as exc:
            last_error = exc

        if attempt == max_retries:
            assert last_error is not None
            raise last_error
        retry_after = response.headers.get("Retry-After") if response is not None else None
        time.sleep(_backoff_seconds(attempt, retry_after))

    assert response is not None
    content_type = response.headers.get("Content-Type", "")
    if "image" not in content_type.lower():
        raise RuntimeError(
            f"The WMS server did not return an image. Content-Type={content_type!r}. "
            f"Response={response.text[:300]!r}"
        )
    return Image.open(BytesIO(response.content)).convert("RGB")
