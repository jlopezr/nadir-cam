"""Default map-service configuration shared by every command-line tool.

Edit ``DEFAULT_ORTHOPHOTO_SOURCE`` here to change the project's default
orthophoto provider. Individual commands can still override these values with
their normal ``--wms-url``/``--layer`` or ``--ortho-wms-url``/``--ortho-layer``
options.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OrthophotoSource:
    wms_url: str
    layer: str
    wms_version: str = "1.3.0"
    image_format: str = "image/png"


# Current nationwide Spanish PNOA orthophotography service.
# DEFAULT_ORTHOPHOTO_SOURCE = OrthophotoSource(
#     wms_url="https://www.ign.es/wms-inspire/pnoa-ma",
#     layer="OI.OrthoimageCoverage",
# )
# DEFAULT_ORTHOPHOTO_SOURCE = OrthophotoSource(
#     wms_url="https://geoserveis.icgc.cat/servei/catalunya/mapa-base/wms",
#     layer="orto",
# )
DEFAULT_ORTHOPHOTO_SOURCE = OrthophotoSource(
    wms_url="https://geoserveis.icgc.cat/servei/catalunya/orto-territorial/wms",
    layer="ortofoto_color_vigent",
)
