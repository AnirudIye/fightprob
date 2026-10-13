"""Find the people in live frames and estimate their poses.

Only numbers leave this module: boxes, 17 body keypoints per person with a confidence
each, and two colours per person (shorts and upper body) for telling the fighters and
the referee apart later. No pixels are kept.

Needs the optional `video` dependency group and the pinned weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float32]

# COCO keypoint order, as RTMPose returns it.
NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = (
    0, 5, 6, 11, 12, 13, 14, 15, 16,
)  # fmt: skip
KEYPOINTS = 17
VISIBLE = 0.3  # a keypoint scored below this is treated as not seen


@dataclass(frozen=True)
class Poses:
    """Per kept frame, up to `people` persons, largest box first. Missing ones are NaN."""

    video_s: NDArray[np.float64]  # (frames,)
    round: NDArray[np.int32]  # (frames,)
    elapsed_s: NDArray[np.float64]  # (frames,) seconds into the round
    boxes: Array  # (frames, people, 4) as x1, y1, x2, y2 in pixels
    keypoints: Array  # (frames, people, 17, 2) in pixels
    scores: Array  # (frames, people, 17)
    shorts: Array  # (frames, people, 3) median colour between hips and knees, BGR
    upper: Array  # (frames, people, 3) median colour between shoulders and hips, BGR
    width: int
    height: int

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{name: getattr(self, name) for name in self.__annotations__})

    @classmethod
    def load(cls, path: Path) -> Poses:
        with np.load(path) as stored:
            fields = {name: stored[name] for name in cls.__annotations__}
        return cls(**{**fields, "width": int(fields["width"]), "height": int(fields["height"])})
