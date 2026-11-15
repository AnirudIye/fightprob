"""Frozen image features per fighter and look, from the DINOv2-small encoder.

Each identified fighter's box is cropped from the stored video at a look and passed through the
encoder, and its class token (384 numbers) is kept. A scene crop is one box around every stored
person instead, which needs no identified fighter. Only numbers leave this module: no pixels
are stored.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fightprob.video.identity import Identity, identify
from fightprob.video.poses import Poses

Floats = NDArray[np.float32]
Encode = Callable[[Floats], Floats]

MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # RGB, as the encoder was trained
DEVIATION = np.array([0.229, 0.224, 0.225], np.float32)
PAD = 0.10  # each side of a box grows by this share of its size
WIDTH = 384  # the class token's length


def crops(frame: NDArray[np.uint8], boxes: NDArray[Any], size: int = 224) -> Floats:
    """One (3, size, size) crop per box (x1, y1, x2, y2): padded by 10% on each side, clamped to
    the frame, turned from OpenCV's BGR to RGB, scaled to 0..1 and normalised as the encoder
    expects."""
    height, width = frame.shape[:2]
    out = np.empty((len(boxes), 3, size, size), np.float32)
    for row, (x1, y1, x2, y2) in enumerate(np.asarray(boxes, dtype=np.float64)):
        pad_x, pad_y = PAD * (x2 - x1), PAD * (y2 - y1)
        left = int(np.clip(np.floor(x1 - pad_x), 0, width - 1))
        top = int(np.clip(np.floor(y1 - pad_y), 0, height - 1))
        right = int(np.clip(np.ceil(x2 + pad_x), left + 1, width))
        bottom = int(np.clip(np.ceil(y2 + pad_y), top + 1, height))
        patch = cv2.resize(
            frame[top:bottom, left:right], (size, size), interpolation=cv2.INTER_AREA
        )
        rgb = patch[..., ::-1].astype(np.float32) / 255
        out[row] = ((rgb - MEAN) / DEVIATION).transpose(2, 0, 1)
    return out


def union(boxes: NDArray[Any]) -> NDArray[np.float64] | None:
    """The smallest box around every stored person at a look, or None when there is none."""
    seen = boxes[
        np.isfinite(boxes).all(axis=1) & (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    ]
    if not len(seen):
        return None
    return np.concatenate([seen[:, :2].min(axis=0), seen[:, 2:].max(axis=0)]).astype(np.float64)


def encoder(session: Any) -> Encode:
    """The class token (token 0 of the last hidden state) of each crop in a batch, from an
    onnxruntime session of the encoder."""
    name = session.get_inputs()[0].name

    def encode(batch: Floats) -> Floats:
        hidden = session.run(None, {name: batch})[0]
        return np.asarray(hidden[:, 0, :], dtype=np.float32)

    return encode


def frames_at(video: Path, video_s: NDArray[np.float64]) -> Iterator[NDArray[np.uint8]]:
    """The video's frames at the given times (in order), read in one pass."""
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open {video}")
    wanted = np.round(np.asarray(video_s) * capture.get(cv2.CAP_PROP_FPS)).astype(np.int64)
    look, index = 0, 0
    try:
        while look < len(wanted) and capture.grab():
            if index >= wanted[look]:
                ok, frame = capture.retrieve()
                if not ok:
                    return
                yield np.asarray(frame, dtype=np.uint8)
                look += 1
            index += 1
    finally:
        capture.release()


def embed_fight(
    folder: Path,
    frames: Callable[[NDArray[np.float64]], Iterator[NDArray[np.uint8]]],
    encode: Encode,
    *,
    every: int = 2,
    who: Identity | None = None,
    batch: int = 64,
    scene: bool = False,
) -> Path | None:
    """Write `embed.npz` beside a fight's `poses.npz` and return its path.

    For every `every`-th stored look: `video_s`, `round`, `elapsed_s`, and `cls` (looks, 2, 384)
    as float16, index 0 the red corner, NaN where that fighter is not identified. With `scene`
    the file is `scene.npz` and `cls` is (looks, 384): one crop around every stored person, NaN
    where nobody is stored, and nobody is identified. Nothing is written, and None returned, when
    the fight's clock disagrees with the record or the file is already there.
    """
    target = folder / ("scene.npz" if scene else "embed.npz")
    clock = folder / "clock.json"
    notes = json.loads(clock.read_text()) if clock.exists() else {}
    if target.exists() or not notes.get("agrees"):
        return None
    poses = Poses.load(folder / "poses.npz")
    who = None if scene else who or identify(poses)
    chosen = np.arange(0, len(poses.video_s), every)
    cls = np.full((len(chosen), 1 if scene else 2, WIDTH), np.nan, np.float32)
    waiting: list[Floats] = []
    slots: list[tuple[int, int]] = []

    def flush() -> None:
        if waiting:
            cls[tuple(np.array(slots).T)] = encode(np.concatenate(waiting))
            waiting.clear()
            slots.clear()

    seen = 0
    for row, frame in enumerate(frames(poses.video_s[chosen])):
        seen += 1
        look = chosen[row]
        found: list[NDArray[Any] | None] = (
            [union(poses.boxes[look])]
            if who is None
            else [
                poses.boxes[look, person] if person >= 0 else None
                for person in (who.red[look], who.blue[look])
            ]
        )
        for column, box in enumerate(found):
            if box is not None and np.isfinite(box).all() and box[2] > box[0] and box[3] > box[1]:
                waiting.append(crops(frame, box[None]))
                slots.append((row, column))
        if len(slots) >= batch:
            flush()
    flush()
    if seen != len(chosen):
        raise ValueError(f"{folder.name}: the video gave {seen} of {len(chosen)} looks")
    partial = target.with_suffix(".partial.npz")
    np.savez_compressed(
        partial,
        video_s=poses.video_s[chosen],
        round=poses.round[chosen],
        elapsed_s=poses.elapsed_s[chosen],
        cls=(cls[:, 0] if scene else cls).astype(np.float16),
    )
    partial.replace(target)
    return target
