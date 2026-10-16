"""How the broadcast camera moved between one look and the next, read off the background.

The camera pans and zooms to keep the fighters in frame, so a fighter's movement on screen
is partly their own and partly the camera's. The arena behind them (the canvas, the cage,
the crowd) moves only with the camera. Corners followed on the background from one look to
the next, with the people and the broadcast bar left out, give a similarity transform
(shift, zoom and turn); a fighter's own movement is what remains once it is taken away.

Only the transforms are kept, never pixels.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fightprob.video.poses import Poses

Matrix = NDArray[np.float64]

MIN_TRACKED = 30  # corners that must agree before a transform is trusted
WIDTH = 640  # looks are shrunk to this width before corners are followed
GAP_S = 0.15  # two looks further apart than this are not compared


@dataclass(frozen=True)
class CameraMotion:
    """For each look in the poses, how the background moved since the look before.

    `matrix[i]` maps a point of the background in look i - 1 to where it is in look i, in
    full-size pixels. It is NaN where it is not known: the first look, after a gap, at a
    cut to another camera, or when too few corners agreed.
    """

    video_s: NDArray[np.float64]  # (looks,)
    matrix: Matrix  # (looks, 2, 3)
    tracked: NDArray[np.int32]  # (looks,) corners that agreed with the transform

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, video_s=self.video_s, matrix=self.matrix, tracked=self.tracked)

    @classmethod
    def load(cls, path: Path) -> CameraMotion:
        with np.load(path) as stored:
            return cls(stored["video_s"], stored["matrix"], stored["tracked"])

    @property
    def known(self) -> NDArray[np.bool_]:
        return ~np.isnan(self.matrix[:, 0, 0])


def background_mask(
    shape: tuple[int, int], boxes: NDArray[np.float32], bar_top: float | None, scale: float
) -> NDArray[np.uint8]:
    """Where corners may be taken: everywhere but the people (boxes padded by a tenth of
    their size) and the band from the broadcast bar down, which stays put on screen."""
    height, width = shape
    mask = np.full((height, width), 255, np.uint8)
    for x1, y1, x2, y2 in boxes.reshape(-1, 4):
        if np.isnan(x1):
            continue
        pad_x, pad_y = 0.1 * (x2 - x1), 0.1 * (y2 - y1)
        left, top = int(max((x1 - pad_x) * scale, 0)), int(max((y1 - pad_y) * scale, 0))
        right, bottom = int((x2 + pad_x) * scale) + 1, int((y2 + pad_y) * scale) + 1
        mask[top:bottom, left:right] = 0
    if bar_top is not None:
        mask[int(bar_top * height) :, :] = 0
    return mask


def background_motion(
    previous: NDArray[np.uint8], current: NDArray[np.uint8], mask: NDArray[np.uint8]
) -> tuple[Matrix | None, int]:
    """The similarity transform from `previous` to `current` and how many corners agree.

    Corners are found on the masked background of `previous`, followed into `current` by
    optical flow, and fitted with RANSAC, so the odd corner on a moving spectator is
    outvoted. None when fewer than `MIN_TRACKED` agree, as at a cut.
    """
    corners = cv2.goodFeaturesToTrack(
        previous, maxCorners=400, qualityLevel=0.01, minDistance=8, mask=mask
    )
    if corners is None or len(corners) < MIN_TRACKED:
        return None, 0
    moved, status, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, corners, np.empty(0), winSize=(21, 21), maxLevel=3
    )
    found = status.ravel() == 1
    if found.sum() < MIN_TRACKED:
        return None, int(found.sum())
    matrix, inliers = cv2.estimateAffinePartial2D(
        corners[found], moved[found], method=cv2.RANSAC, ransacReprojThreshold=2.0
    )
    agreed = int(inliers.sum()) if inliers is not None else 0
    if matrix is None or agreed < MIN_TRACKED:
        return None, agreed
    return np.asarray(matrix, np.float64), agreed


def to_full_size(matrix: Matrix, scale: float) -> Matrix:
    """A transform fitted on looks shrunk by `scale`, for full-size pixels."""
    full = matrix.copy()
    full[:, 2] /= scale
    return full


def track(
    video: Path,
    poses: Poses,
    bar_top: float | None = None,
    *,
    log: Callable[[str], None] | None = None,
    on_look: Callable[[int, NDArray[Any]], None] | None = None,
) -> CameraMotion:
    """The camera's motion at every look stored in `poses`, from the video they came from.

    `on_look`, if given, is called with each look's index and its full-size frame, so a
    second job can share the one pass through the video.
    """
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    wanted = np.round(poses.video_s * fps).astype(np.int64)
    matrix = np.full((len(wanted), 2, 3), np.nan)
    tracked = np.zeros(len(wanted), np.int32)
    scale = WIDTH / poses.width
    size = (WIDTH, round(poses.height * scale))
    previous: NDArray[np.uint8] | None = None
    look, index = 0, 0
    while look < len(wanted) and capture.grab():
        if index >= wanted[look]:
            ok, frame = capture.retrieve()
            if not ok:
                break
            grey = np.asarray(cv2.cvtColor(cv2.resize(frame, size), cv2.COLOR_BGR2GRAY), np.uint8)
            close = look > 0 and poses.video_s[look] - poses.video_s[look - 1] <= GAP_S
            if previous is not None and close:
                mask = background_mask(grey.shape, poses.boxes[look - 1], bar_top, scale)
                fitted, tracked[look] = background_motion(previous, grey, mask)
                if fitted is not None:
                    matrix[look] = to_full_size(fitted, scale)
            if on_look is not None:
                on_look(look, frame)
            previous = grey
            look += 1
            if log is not None and look % 5000 == 0:
                log(f"{look} of {len(wanted)} looks")
            while look < len(wanted) and wanted[look] == index:  # two looks on one frame
                look += 1
        index += 1
    capture.release()
    return CameraMotion(poses.video_s, matrix, tracked)


def apply(matrix: Matrix, points: NDArray[np.float64]) -> NDArray[np.float64]:
    """Where points of the previous look would be now if they had moved with the camera."""
    moved: NDArray[np.float64] = points @ matrix[:, :2].T + matrix[:, 2]
    return moved


def zoom(matrix: Matrix) -> float:
    """How much bigger things look than in the previous look."""
    return float(np.hypot(matrix[0, 0], matrix[1, 0]))
