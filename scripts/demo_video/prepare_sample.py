"""Extract a single top-view PCB photograph from the CC BY 4.0 paper."""

import argparse
from pathlib import Path
from PIL import Image

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("figure", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--panel", choices=("left", "right"), default="right")
args = parser.parse_args()
with Image.open(args.figure) as figure:
    if figure.size != (2915, 1174):
        raise ValueError("Expected the publisher's full-resolution Figure 5.")
    box = (1548, 47, 2878, 1138) if args.panel == "right" else (44, 47, 1381, 1138)
    figure.crop(box).convert("RGB").save(args.output, quality=96)
