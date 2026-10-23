"""Find the people in live frames and estimate their poses.

Only numbers leave this module: boxes, 17 body keypoints per person with a confidence
each, and a few colours per person (two large patches and nine small spots) for telling
the fighters and the referee apart later. No pixels are kept.

Needs the optional `video` dependency group and the pinned weights.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fightprob.video.clock import RoundSpan, locate
from fightprob.video.models import MODELS

Array = NDArray[np.float32]

# COCO keypoint order, as RTMPose returns it.
NOSE, L_SHOULDER, R_SHOULDER, L_HIP, R_HIP, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE = (
    0, 5, 6, 11, 12, 13, 14, 15, 16,
)  # fmt: skip
L_ELBOW, R_ELBOW, L_WRIST, R_WRIST = 7, 8, 9, 10
KEYPOINTS = 17
VISIBLE = 0.3  # a keypoint scored below this is treated as not seen

# Small spots whose colour may tell one fighter from the other: where the shorts always
# are, the wrists and hands (the tape and the gloves), the chest and the head. Each is a
# point some share of the way from the middle of one group of keypoints to another's.
SPOTS: dict[str, tuple[tuple[int, ...], tuple[int, ...], float]] = {
    "pelvis": ((L_HIP, R_HIP), (L_KNEE, R_KNEE), 0.1),
    "left_thigh": ((L_HIP,), (L_KNEE,), 0.25),
    "right_thigh": ((R_HIP,), (R_KNEE,), 0.25),
    "left_wrist": ((L_ELBOW,), (L_WRIST,), 1.0),
    "right_wrist": ((R_ELBOW,), (R_WRIST,), 1.0),
    "left_hand": ((L_ELBOW,), (L_WRIST,), 1.3),
    "right_hand": ((R_ELBOW,), (R_WRIST,), 1.3),
    "chest": ((L_SHOULDER, R_SHOULDER), (L_HIP, R_HIP), 0.3),
    "head": ((NOSE,), (NOSE,), 0.0),
}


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
    spots: Array  # (frames, people, spots, 3) median colour of each of SPOTS, BGR
    width: int
    height: int

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{name: getattr(self, name) for name in self.__annotations__})

    @classmethod
    def load(cls, path: Path) -> Poses:
        with np.load(path) as stored:
            missing = sorted(set(cls.__annotations__) - set(stored.files))
            if missing:
                raise ValueError(f"{path} was stored before {missing} were kept; extract it again")
            fields = {name: stored[name] for name in cls.__annotations__}
        return cls(**{**fields, "width": int(fields["width"]), "height": int(fields["height"])})


def patch_colour(
    frame: NDArray[Any], points: Array, scores: Array, between: Sequence[int]
) -> Array:
    """Median colour of the box spanned by the given keypoints, NaN if they are not seen.

    The box is shrunk towards its centre so that it holds the body, not the background.
    """
    if (scores[list(between)] < VISIBLE).any():
        return np.full(3, np.nan, np.float32)
    chosen = points[list(between)]
    (x1, y1), (x2, y2) = chosen.min(axis=0), chosen.max(axis=0)
    pad_x, pad_y = 0.15 * (x2 - x1), 0.15 * (y2 - y1)
    height, width = frame.shape[:2]
    left, right = int(max(x1 + pad_x, 0)), int(min(x2 - pad_x, width - 1)) + 1
    top, bottom = int(max(y1 + pad_y, 0)), int(min(y2 - pad_y, height - 1)) + 1
    if right - left < 2 or bottom - top < 2:
        return np.full(3, np.nan, np.float32)
    colour: Array = np.median(frame[top:bottom, left:right].reshape(-1, 3), axis=0).astype(
        np.float32
    )
    return colour


def spot_colours(frame: NDArray[Any], points: Array, scores: Array, box: Array) -> Array:
    """Median colour of a small square at each of SPOTS, NaN where its keypoints are not seen.

    The square's size follows the person's: a fortieth of the box's mean side each way.
    """
    x1, y1, x2, y2 = (float(value) for value in box)
    reach = max(2, round(0.025 * max((x2 - x1) * (y2 - y1), 0.0) ** 0.5))
    height, width = frame.shape[:2]
    colours = np.full((len(SPOTS), 3), np.nan, np.float32)
    for index, (start, end, share) in enumerate(SPOTS.values()):
        if (scores[[*start, *end]] < VISIBLE).any():
            continue
        origin = points[list(start)].mean(axis=0)
        x, y = origin + share * (points[list(end)].mean(axis=0) - origin)
        left, right = int(max(x - reach, 0)), int(min(x + reach, width - 1)) + 1
        top, bottom = int(max(y - reach, 0)), int(min(y + reach, height - 1)) + 1
        if right - left >= 2 and bottom - top >= 2:
            colours[index] = np.median(frame[top:bottom, left:right].reshape(-1, 3), axis=0)
    return colours


def load_tools(
    models_dir: Path,
    *,
    detector: str = "yolox_tiny_person",
    pose: str = "rtmpose_m_body",
    device: str = "mps",
) -> tuple[Callable[[NDArray[Any]], Any], Callable[..., Any]]:
    """The person detector and the pose model, each on the fastest device it runs on."""
    import onnxruntime as ort
    from rtmlib import YOLOX, RTMPose

    ort.set_default_logger_severity(3)  # errors only
    probe = np.zeros((480, 640, 3), np.uint8)

    def load(tool: Any, name: str, warm_up: Callable[[Any], Any]) -> Any:
        model = MODELS[name]
        for candidate in dict.fromkeys((device, "cpu")):
            try:
                loaded = tool(
                    str(model.local(models_dir)),
                    model_input_size=model.input_size,
                    backend="onnxruntime",
                    device=candidate,
                )
                warm_up(loaded)  # the first call compiles the model for the device
                return loaded
            except Exception:  # noqa: BLE001 - any failure here means "try the next device"
                if candidate == "cpu":
                    raise
        raise AssertionError("unreachable")

    detect = load(YOLOX, detector, lambda m: m(probe))
    estimate = load(RTMPose, pose, lambda m: m(probe, bboxes=[[0, 0, 640, 480]]))
    return detect, estimate


def pose_frame(
    frame: NDArray[Any],
    detect: Callable[[NDArray[Any]], Any],
    estimate: Callable[..., Any],
    *,
    people: int = 3,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """One frame's boxes, keypoints, scores, shorts, upper-body and spot colours for the
    largest `people` persons; NaN where fewer were found."""
    boxes = np.full((people, 4), np.nan, np.float32)
    keypoints = np.full((people, KEYPOINTS, 2), np.nan, np.float32)
    scores = np.full((people, KEYPOINTS), np.nan, np.float32)
    shorts = np.full((people, 3), np.nan, np.float32)
    upper = np.full((people, 3), np.nan, np.float32)
    spots = np.full((people, len(SPOTS), 3), np.nan, np.float32)
    found = np.asarray(detect(frame), np.float32).reshape(-1, 4)
    if len(found):
        areas = (found[:, 2] - found[:, 0]) * (found[:, 3] - found[:, 1])
        found = found[np.argsort(-areas)[:people]]
        points, confidence = estimate(frame, bboxes=found)
        count = len(found)
        boxes[:count], keypoints[:count], scores[:count] = found, points, confidence
        for person in range(count):
            lower_body = (L_HIP, R_HIP, L_KNEE, R_KNEE)
            trunk = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
            shorts[person] = patch_colour(frame, points[person], confidence[person], lower_body)
            upper[person] = patch_colour(frame, points[person], confidence[person], trunk)
            spots[person] = spot_colours(frame, points[person], confidence[person], found[person])
    return boxes, keypoints, scores, shorts, upper, spots


def extract(
    video: Path,
    spans: Sequence[RoundSpan],
    detect: Callable[[NDArray[Any]], Any],
    estimate: Callable[..., Any],
    *,
    stride: int = 3,
    people: int = 3,
    log: Callable[[str], None] | None = None,
) -> Poses:
    """Poses of the largest `people` persons on every `stride`-th frame inside a round."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    rows: list[tuple[float, int, float, Array, Array, Array, Array, Array, Array]] = []
    index = 0
    while capture.grab():
        video_s = index / fps
        where = locate(spans, video_s) if index % stride == 0 else None
        index += 1
        if where is None:
            continue
        ok, frame = capture.retrieve()
        if not ok:
            break
        boxes, keypoints, scores, shorts, upper, spots = pose_frame(
            frame, detect, estimate, people=people
        )
        rows.append((video_s, where[0], where[1], boxes, keypoints, scores, shorts, upper, spots))
        if log is not None and len(rows) % 2000 == 0:
            log(f"{len(rows)} frames, round {where[0]} at {where[1]:.0f} s")
    capture.release()
    if not rows:
        raise ValueError("no frame of the video falls inside a round")
    return Poses(
        video_s=np.array([row[0] for row in rows]),
        round=np.array([row[1] for row in rows], np.int32),
        elapsed_s=np.array([row[2] for row in rows]),
        boxes=np.stack([row[3] for row in rows]),
        keypoints=np.stack([row[4] for row in rows]),
        scores=np.stack([row[5] for row in rows]),
        shorts=np.stack([row[6] for row in rows]),
        upper=np.stack([row[7] for row in rows]),
        spots=np.stack([row[8] for row in rows]),
        width=width,
        height=height,
    )
