"""Who walks forward: each fighter's own movement towards the other, camera taken out.

Between two looks a fighter's hips move on screen. Part of that is the camera's pan and
zoom (`camera`); where the hips would be had they moved only with the camera is known, so
the rest is the fighter's own step. Its component along the line to the other fighter,
in heights of the fighter's own box, says how far they came forward (or gave ground).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.video.camera import CameraMotion, apply
from fightprob.video.identity import Identity
from fightprob.video.poses import L_HIP, R_HIP, VISIBLE, Poses

CORNERS = ("red", "blue")


def hips(poses: Poses) -> NDArray[np.float64]:
    """(looks, people, 2): the middle of the hips that are seen; NaN if neither is."""
    points = poses.keypoints[:, :, [L_HIP, R_HIP]].astype(float)
    seen = poses.scores[:, :, [L_HIP, R_HIP]] > VISIBLE
    points[~seen] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        middle: NDArray[np.float64] = np.nanmean(points, axis=2)
    return middle


def steps(poses: Poses, who: Identity, camera: CameraMotion | None = None) -> NDArray[np.float64]:
    """(looks, 2): how far red (column 0) and blue (1) came towards the other since the
    look before, in heights of their own box. NaN where either fighter was not named in
    both looks or the camera's motion is not known. Without `camera`, the movement on
    screen is used as it is (for comparison)."""
    centre = hips(poses)
    out = np.full((len(poses.video_s), 2), np.nan)
    people = (who.red, who.blue)
    for look in range(1, len(poses.video_s)):
        if min(who.red[look], who.blue[look], who.red[look - 1], who.blue[look - 1]) < 0:
            continue
        if camera is not None and not camera.known[look]:
            continue
        if camera is None and poses.video_s[look] - poses.video_s[look - 1] > 0.15:
            continue
        for column, (me, them) in enumerate((people, people[::-1])):
            before = centre[look - 1, me[look - 1]]
            now, other = centre[look, me[look]], centre[look, them[look]]
            if np.isnan(before).any() or np.isnan(now).any() or np.isnan(other).any():
                continue
            expected = apply(camera.matrix[look], before[None])[0] if camera else before
            towards = other - now
            apart = float(np.linalg.norm(towards))
            box = poses.boxes[look, me[look]]
            height = float(box[3] - box[1])
            if apart > 0 and height > 0:
                out[look, column] = float((now - expected) @ towards) / apart / height
    return out


def by_round(poses: Poses, moved: NDArray[np.float64]) -> pl.DataFrame:
    """Per round and corner: seconds measured, and net forward movement in box heights
    per minute of them (negative: gave ground)."""
    rows = []
    for number in np.unique(poses.round):
        inside = poses.round == number
        for column, corner in enumerate(CORNERS):
            known = inside & ~np.isnan(moved[:, column])
            seconds = 0.1 * float(known.sum())
            rows.append(
                {
                    "round": int(number),
                    "corner": corner,
                    "measured_s": seconds,
                    "forward_per_min": float(moved[known, column].sum() / seconds * 60)
                    if seconds
                    else float("nan"),
                }
            )
    return pl.DataFrame(rows)


def around(
    poses: Poses,
    moved: NDArray[np.float64],
    moments: Sequence[float],
    *,
    before_s: float = 4.0,
    after_s: float = 1.0,
) -> NDArray[np.float64]:
    """(moments, 2): each corner's summed forward movement in a window around each moment
    of video; NaN where neither corner was measured in it."""
    out = np.full((len(moments), 2), np.nan)
    for row, moment in enumerate(moments):
        window = (poses.video_s >= moment - before_s) & (poses.video_s <= moment + after_s)
        known = window[:, None] & ~np.isnan(moved)
        if known.any():
            out[row] = np.where(known, moved, 0.0).sum(axis=0)
    return out
