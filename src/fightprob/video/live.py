"""Vision while a card is on: the screen read about ten times a second, the state of the fight
in each look written down as it happens.

Each look goes through the same person detector, pose model and position rule (step 2) as
the stored videos, one frame at a time, and adds a line to a log: the wall-clock time, the
state (distance, clinch, ground, or unseen) and how many fighter-sized people were in view.
Only those numbers are kept; no frame is stored. Which round a look belongs to is worked
out by the reader (`paper.vision.watched`), from the feed's round times and the stream's
delay.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

from fightprob.video import position
from fightprob.video.poses import Poses, pose_frame

Frame = NDArray[np.uint8]
WIDTH = 1280  # looks are scaled to the width of the stored 720p videos
DARK = 16  # a pixel this dark or darker is unlit
LIT_SHARE = 0.02  # a row or column with no more than this share lit is a letterbox bar


def video_area(frame: Frame) -> Frame:
    """The frame without the black bars a player puts around a picture of another shape: a
    row or column is a bar when almost none of it is lit, which a dark arena never is."""
    lit = frame.max(axis=2) > DARK
    rows = np.flatnonzero(lit.mean(axis=1) > LIT_SHARE)
    cols = np.flatnonzero(lit.mean(axis=0) > LIT_SHARE)
    if len(rows) == 0 or len(cols) == 0:
        return frame
    height, width = rows[-1] + 1 - rows[0], cols[-1] + 1 - cols[0]
    if height < frame.shape[0] / 2 or width < frame.shape[1] / 2:
        return frame  # a dark frame with a lit strip (a fade, a caption), not a letterbox
    return frame[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]


def scaled(frame: Frame, width: int = WIDTH) -> Frame:
    if frame.shape[1] == width:
        return frame
    height = round(frame.shape[0] * width / frame.shape[1])
    return np.asarray(cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA))


def look(
    frame: Frame,
    detect: Callable[[NDArray[Any]], Any],
    estimate: Callable[..., Any],
    thresholds: position.Thresholds | None = None,
) -> tuple[int, int]:
    """The state of one frame by the step-2 rule, and the number of fighter-sized people."""
    boxes, keypoints, scores, shorts, upper, spots = pose_frame(frame, detect, estimate)
    poses = Poses(
        video_s=np.zeros(1),
        round=np.ones(1, np.int32),
        elapsed_s=np.zeros(1),
        boxes=boxes[None],
        keypoints=keypoints[None],
        scores=scores[None],
        shorts=shorts[None],
        upper=upper[None],
        spots=spots[None],
        width=frame.shape[1],
        height=frame.shape[0],
    )
    thresholds = thresholds or position.Thresholds()
    fighters = int(position.fighter_sized(poses, thresholds)[0].sum())
    return int(position.frame_states(poses, thresholds)[0]), fighters


def screen(monitor: int = 1) -> Callable[[], Frame | None]:
    """Grab the whole of one display (1 is the main one) as a BGR frame."""
    import mss

    grabber = mss.mss()
    area = grabber.monitors[monitor]

    def grab() -> Frame | None:
        shot = np.asarray(grabber.grab(area), np.uint8)
        return np.ascontiguousarray(shot[:, :, :3])  # BGRA to BGR

    return grab


def from_file(path: Path, rate: float) -> Callable[[], Frame | None]:
    """A stored video read `rate` frames to a second of video, as a stand-in for the screen."""
    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise ValueError(f"cannot open {path}")
    every = max(round(capture.get(cv2.CAP_PROP_FPS) / rate), 1)

    def frames() -> Iterator[Frame]:
        index = 0
        while capture.grab():
            if index % every == 0:
                ok, frame = capture.retrieve()
                if not ok:
                    break
                yield np.asarray(frame, np.uint8)
            index += 1
        capture.release()

    stream = frames()
    return lambda: next(stream, None)


def watch(
    grab: Callable[[], Frame | None],
    out: Path,
    detect: Callable[[NDArray[Any]], Any],
    estimate: Callable[..., Any],
    *,
    rate: float = 10.0,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    pace: bool = True,
    seconds: float | None = None,
    log: Callable[[str], None] | None = None,
) -> int:
    """Look `rate` times a second until the frames run out (or `seconds` have passed),
    adding one line per look to `out`. Returns the number of looks."""
    out.parent.mkdir(parents=True, exist_ok=True)
    started, looks = time.monotonic(), 0
    with out.open("a", encoding="utf-8") as handle:
        while seconds is None or time.monotonic() - started < seconds:
            tick = time.monotonic()
            frame = grab()
            if frame is None:
                break
            try:
                state, fighters = look(scaled(video_area(frame)), detect, estimate)
            except (cv2.error, ValueError) as error:  # one bad frame must not stop the night
                state, fighters = position.UNSEEN, 0
                if log is not None:
                    log(f"a look failed and was logged as unseen: {error!r}"[:200])
            row = {"ts": now().isoformat(), "state": state, "fighters": fighters}
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
            handle.flush()  # the trader reads the log while it grows
            looks += 1
            if log is not None and looks % 600 == 0:
                log(f"{looks} looks, {looks / (time.monotonic() - started):.1f} a second")
            if pace:
                time.sleep(max(0.0, 1 / rate - (time.monotonic() - tick)))
    return looks
