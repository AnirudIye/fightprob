"""Read the fight clock from the broadcast bar and turn it into rounds.

The bar shows the time left in the round as M:SS in a fixed place. Its digits are
bright on a dark strip, so a threshold isolates them, and nothing needs installing to
read them: the countdown itself says which shape is which digit. Whenever the tens of
seconds change, the units have just gone from 0 to 9 and then fall by one each second,
which labels every units digit seen in the next ten seconds.

With the clock read, each moment of video is either inside a round at a known time, or
it is not live action (a replay, a break, the walkouts).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[Any]  # a colour frame or a one-channel mask, as OpenCV hands them over
Glyph = NDArray[np.float32]

GLYPH_HEIGHT, GLYPH_WIDTH = 16, 12
WHITE = 170  # every colour channel at least this bright


@dataclass(frozen=True)
class Region:
    """A rectangle as fractions of the frame's width and height."""

    left: float
    top: float
    right: float
    bottom: float

    def crop(self, frame: Image) -> Image:
        height, width = frame.shape[:2]
        return frame[
            round(self.top * height) : round(self.bottom * height),
            round(self.left * width) : round(self.right * width),
        ]


# Where the clock sits in the UFC broadcast bar of 2025: bottom centre, with a margin.
UFC_BAR = Region(left=0.461, top=0.854, right=0.539, bottom=0.928)


def _normalise(mask: Image) -> Glyph:
    """Scale a character to the glyph height and centre it, keeping its proportions."""
    height, width = mask.shape
    scaled_width = min(max(1, round(width * GLYPH_HEIGHT / height)), GLYPH_WIDTH)
    scaled = cv2.resize(
        mask.astype(np.float32), (scaled_width, GLYPH_HEIGHT), interpolation=cv2.INTER_AREA
    )
    glyph = np.zeros((GLYPH_HEIGHT, GLYPH_WIDTH), np.float32)
    offset = (GLYPH_WIDTH - scaled_width) // 2
    glyph[:, offset : offset + scaled_width] = scaled
    return glyph


def split_clock(crop: Image) -> tuple[Glyph, Glyph, Glyph] | None:
    """The minutes, tens-of-seconds and units glyphs of a clock crop, or None.

    A colon is two small dots, one above the other. A clock has exactly one tall
    character just left of its colon and two just right of it, each spanning the
    colon's height. Anything else in the crop is ignored, and a crop without that
    arrangement has no clock.
    """
    white = (crop.min(axis=2) >= WHITE).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    boxes = [tuple(int(value) for value in stats[index]) for index in range(1, count)]
    height = crop.shape[0]
    dots = [box for box in boxes if box[2] <= 0.12 * height and box[3] <= 0.12 * height]
    dots = [box for box in dots if box[4] >= 4]
    tall = [
        box for box in boxes if 0.28 * height <= box[3] <= 0.50 * height and box[2] <= 0.45 * height
    ]
    for upper in dots:
        for lower in dots:
            if abs(upper[0] - lower[0]) > 1 or not 0 < lower[1] - upper[1] <= 0.3 * height:
                continue
            colon_x, colon_top, colon_bottom = upper[0], upper[1], lower[1] + lower[3]
            beside = [b for b in tall if b[1] <= colon_top and b[1] + b[3] >= colon_bottom]
            left = [
                b
                for b in beside
                if b[0] + b[2] <= colon_x and colon_x - b[0] - b[2] <= 0.2 * height
            ]
            right = sorted(b for b in beside if b[0] > colon_x and b[0] - colon_x <= 0.9 * height)
            if len(left) == 1 and len(right) == 2:
                minutes, tens, units = (
                    _normalise(white[y : y + h, x : x + w]) for x, y, w, h, _ in (left[0], *right)
                )
                return minutes, tens, units
    return None
