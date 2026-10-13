"""Standing apart, clinched, or on the ground: the state of a fight from pose.

UFC's own statistics split every round into seconds at distance, in the clinch and on
the ground. The same split is estimated here frame by frame, so that it can be checked
against those official seconds without labelling anything.

What the detector does decides the rules. Two fighters standing apart are found as two
people. Tied up, standing or on the mat, they are nearly always found as one. So:

- two fighter-sized people, apart and upright: distance;
- two that mostly overlap, or one alone that is taller than wide: clinch;
- anyone whose trunk is far from upright, or one alone that is wider than tall: ground.

The referee is set aside by dress (dark above and below, where fighters show skin), and
spectators by size. The thresholds were chosen on the first two rounds of the one
fight processed so far and scored on its other three. They have not seen another fight.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fightprob.video.poses import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, VISIBLE, Poses

Array = NDArray[np.float64]


@dataclass(frozen=True)
class Thresholds:
    referee_dark: float = 50.0  # clothing with a mean colour value under this is black
    min_area: float = 0.03  # of the frame; anyone smaller is in the crowd
    relative_area: float = 0.4  # of the largest fighter-sized person in the frame
    lean_deg: float = 70.0  # a trunk tilted further than this from vertical is down
    overlap: float = 0.7  # share of the smaller box inside the larger: tied up
    wide: float = 1.1  # a lone box wider than this many times its height is on the mat
    smooth_s: float = 2.0  # a state has to hold about this long to count


def trunk_lean(poses: Poses) -> Array:
    """Per frame and person, how far the trunk is from upright, in degrees.

    The trunk runs from the middle of the hips to the middle of the shoulders: 0 is
    upright and 90 horizontal. A person whose shoulders or hips are not seen gets NaN.
    """
    points, scores = poses.keypoints.astype(float), poses.scores
    seen = (scores[:, :, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]] >= VISIBLE).all(axis=2)
    shoulders = (points[:, :, L_SHOULDER] + points[:, :, R_SHOULDER]) / 2
    hips = (points[:, :, L_HIP] + points[:, :, R_HIP]) / 2
    spine = shoulders - hips
    # Image y grows downwards, so an upright trunk points to negative y.
    lean: Array = np.degrees(np.arctan2(np.abs(spine[..., 0]), -spine[..., 1]))
    lean[~seen] = np.nan
    return lean


def fighter_sized(poses: Poses, thresholds: Thresholds) -> NDArray[np.bool_]:
    """Per frame and person: big enough to be a fighter and not dressed like the referee.

    A referee is dark above and below. Fighters show skin, so a person is set aside
    only when every colour seen on them is dark.
    """
    boxes = poses.boxes.astype(float)
    area = (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])
    share = area / (poses.width * poses.height)
    upper, lower = poses.upper.mean(axis=2), poses.shorts.mean(axis=2)
    with np.errstate(invalid="ignore"):
        referee = (np.nan_to_num(upper, nan=255.0) < thresholds.referee_dark) & (
            np.nan_to_num(lower, nan=0.0) < thresholds.referee_dark
        )
        candidate = ~np.isnan(share) & ~referee & (share >= thresholds.min_area)
    sizes = np.where(candidate, share, 0.0)
    largest = sizes.max(axis=1, keepdims=True)
    result: NDArray[np.bool_] = candidate & (sizes >= thresholds.relative_area * largest)
    return result
