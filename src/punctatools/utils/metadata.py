from __future__ import annotations

import re
from typing import Dict, Mapping, Sequence


def build_imagej_metadata(tags: Mapping[str, any], stack_shape: Sequence[int]) -> Dict[str, any]:
    spacing_match = re.search(r"spacing=([\d.]+)", tags["ImageDescription"].value)
    spacing = spacing_match.group(1) if spacing_match else "1.0"
    unit_match = re.search(r"unit=(\w+)", tags["ImageDescription"].value)
    unit = unit_match.group(1) if unit_match else "pixel"
    yunit_match = re.search(r"yunit=(\w+)", tags["ImageDescription"].value)
    yunit = yunit_match.group(1) if yunit_match else unit
    zunit_match = re.search(r"zunit=(\w+)", tags["ImageDescription"].value)
    zunit = zunit_match.group(1) if zunit_match else unit

    z_dim, c_dim = stack_shape[0], stack_shape[1]
    images = z_dim * c_dim
    image_description = (
        "ImageJ=1.11a\n"
        f"images={images}\n"
        f"channels={c_dim}\n"
        f"slices={z_dim}\n"
        "hyperstack=True\n"
        "mode=composite\n"
        "finterval=0.0\n"
        f"spacing={spacing}\n"
        f"unit={unit}\n"
        f"yunit={yunit}\n"
        f"zunit={zunit}\n"
        "tunit=sec"
    )
    return {
        "ImageDescription": image_description,
        "XResolution": tags["XResolution"].value,
        "YResolution": tags["YResolution"].value,
    }
