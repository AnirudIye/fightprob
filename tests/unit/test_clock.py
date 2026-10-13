import numpy as np

from fightprob.video.clock import Region


def test_region_is_cut_by_fractions_of_the_frame() -> None:
    frame = np.zeros((200, 400, 3), np.uint8)
    assert Region(0.25, 0.5, 0.75, 1.0).crop(frame).shape == (100, 200, 3)
