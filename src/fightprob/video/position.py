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

import numpy as np
from numpy.typing import NDArray

from fightprob.video.poses import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, VISIBLE, Poses

Array = NDArray[np.float64]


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
