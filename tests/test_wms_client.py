from io import BytesIO
from unittest.mock import patch
import unittest

from PIL import Image
from requests import Response

from nadircam.config.sources import DEFAULT_ORTHOPHOTO_SOURCE, OrthophotoSource
from nadircam.rendering.wms import fetch_wms_image


def response(status_code: int, content: bytes, content_type: str) -> Response:
    result = Response()
    result.status_code = status_code
    result._content = content
    result.headers["Content-Type"] = content_type
    result.url = "https://example.test/wms"
    return result


class WmsClientTests(unittest.TestCase):
    def test_default_source_has_the_required_wms_fields(self):
        self.assertIsInstance(DEFAULT_ORTHOPHOTO_SOURCE, OrthophotoSource)
        self.assertTrue(DEFAULT_ORTHOPHOTO_SOURCE.wms_url.startswith("https://"))
        self.assertTrue(DEFAULT_ORTHOPHOTO_SOURCE.layer)

    def test_retries_a_transient_502_then_returns_the_image(self):
        stream = BytesIO()
        Image.new("RGB", (2, 3), "white").save(stream, format="PNG")
        transient = response(502, b"Bad gateway", "text/plain")
        success = response(200, stream.getvalue(), "image/png")
        with patch("nadircam.rendering.wms.requests.get", side_effect=(transient, success)) as get, \
             patch("nadircam.rendering.wms.time.sleep") as sleep, \
             patch("nadircam.rendering.wms.random.uniform", return_value=0.0):
            image = fetch_wms_image("https://example.test/wms", "ortho", (0, 0, 1, 1), 2, 3, "image/png", "1.3.0", 5)

        self.assertEqual(image.size, (2, 3))
        self.assertEqual(get.call_count, 2)
        sleep.assert_called_once_with(1.0)

    def test_rejects_a_negative_retry_count(self):
        with self.assertRaises(ValueError):
            fetch_wms_image("https://example.test/wms", "ortho", (0, 0, 1, 1), 2, 2, "image/png", "1.3.0", 5, max_retries=-1)
