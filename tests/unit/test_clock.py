import cv2
import numpy as np
from numpy.typing import NDArray

from fightprob.video.clock import Region, split_clock

Frame = NDArray[np.uint8]
DIGIT_X = (24, 50, 68)  # where the three digits start, as in the broadcast bar


def _clock(remaining: int, *, clutter: bool = False, drop: int | None = None) -> Frame:
    """A clock crop showing `remaining` seconds as M:SS, white on a dark strip."""
    crop = np.full((53, 100, 3), 30, np.uint8)
    text = f"{remaining // 60}{remaining % 60:02d}"
    for place, (digit, x) in enumerate(zip(text, DIGIT_X, strict=True)):
        if place != drop:
            cv2.putText(crop, digit, (x, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for y in (25, 34):
        crop[y : y + 4, 43:47] = 255
    if clutter:
        crop[0:3, :] = 255  # bright canvas showing above the bar
        crop[19:23, 0:5] = 255  # a logo's edge that looks like a colon: two stacked dots
        crop[30:34, 0:5] = 255
    return crop


def test_region_is_cut_by_fractions_of_the_frame() -> None:
    frame = np.zeros((200, 400, 3), np.uint8)
    assert Region(0.25, 0.5, 0.75, 1.0).crop(frame).shape == (100, 200, 3)


def test_clock_is_split_into_three_glyphs_and_clutter_is_ignored() -> None:
    plain, cluttered = split_clock(_clock(187)), split_clock(_clock(187, clutter=True))
    assert plain is not None and cluttered is not None
    for clean, noisy in zip(plain, cluttered, strict=True):
        assert clean.shape == (16, 12) and np.array_equal(clean, noisy)
    # 3:07 shows three different digits.
    assert not np.array_equal(plain[0], plain[1]) and not np.array_equal(plain[1], plain[2])


def test_a_crop_without_a_whole_clock_has_no_reading() -> None:
    assert split_clock(np.full((53, 100, 3), 30, np.uint8)) is None
    assert split_clock(_clock(187, drop=0)) is None  # no minutes
    assert split_clock(_clock(187, drop=2)) is None  # one seconds digit missing
    no_colon = _clock(187)
    no_colon[25:38, 43:47] = 30
    assert split_clock(no_colon) is None
