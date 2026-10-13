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

from numpy.typing import NDArray

Image = NDArray[Any]  # a colour frame or a one-channel mask, as OpenCV hands them over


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
