import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np

from fightprob.video import live, position
from fightprob.video.poses import KEYPOINTS, L_HIP, L_SHOULDER, R_HIP, R_SHOULDER

SKIN = (90, 140, 200)  # BGR: warm, so nobody is taken for the referee


def test_letterbox_bars_are_cut_and_the_picture_scaled_to_the_stored_width() -> None:
    frame = np.zeros((1000, 1600, 3), np.uint8)
    frame[50:950, 100:1500] = 128  # the picture inside black bars
    area = live.video_area(frame)
    assert area.shape == (900, 1400, 3)
    assert live.scaled(area).shape == (823, 1280, 3)
    assert live.video_area(np.zeros((10, 10, 3), np.uint8)).shape == (10, 10, 3)


def _upright(box: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = box
    points = np.zeros((KEYPOINTS, 2), np.float32)
    middle, hip_y, shoulder_y = (x1 + x2) / 2, y1 + 0.55 * (y2 - y1), y1 + 0.2 * (y2 - y1)
    points[:] = (middle, (y1 + y2) / 2)
    points[L_HIP], points[R_HIP] = (middle - 20, hip_y), (middle + 20, hip_y)
    points[L_SHOULDER], points[R_SHOULDER] = (middle - 25, shoulder_y), (middle + 25, shoulder_y)
    return points


def test_each_look_is_logged_with_its_state_and_nothing_else(tmp_path: Path) -> None:
    boxes = np.array([[200, 150, 400, 650], [800, 150, 1000, 650]], np.float32)
    frames = [np.full((720, 1280, 3), SKIN, np.uint8)] * 3

    def detect(frame: Any) -> np.ndarray:
        return boxes

    def estimate(frame: Any, bboxes: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.stack([_upright(tuple(b)) for b in bboxes]), np.full(
            (len(bboxes), KEYPOINTS), 0.9
        )

    clock = iter(
        datetime(2026, 10, 24, 2, 0, tzinfo=UTC) + timedelta(seconds=n / 10) for n in range(10)
    )
    out = tmp_path / "looks.jsonl"
    count = live.watch(
        lambda: frames.pop() if frames else None, out, detect, estimate,
        now=lambda: next(clock), pace=False,
    )  # fmt: skip
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert count == 3 and [row["state"] for row in rows] == [position.DISTANCE] * 3
    assert rows[0] == {"ts": "2026-10-24T02:00:00+00:00", "state": 0, "fighters": 2}


def test_a_dark_arena_is_not_taken_for_a_letterbox_bar() -> None:
    # A dim, grainy crowd above and below a lit cage: dark on average, never black.
    frame = np.random.default_rng(0).integers(0, 40, (720, 1280, 3)).astype(np.uint8)
    frame[200:520] = 120
    assert live.video_area(frame).shape == (720, 1280, 3)
    boxed = np.zeros((800, 1280, 3), np.uint8)  # the same picture inside real bars
    boxed[40:760] = frame
    assert live.video_area(boxed).shape == (720, 1280, 3)


def test_a_dark_frame_with_one_lit_strip_is_looked_at_whole() -> None:
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[700] = 255  # a caption line on a fade to black: a one-pixel crop would break detection
    assert live.video_area(frame).shape == (720, 1280, 3)


def test_a_look_that_fails_is_logged_as_unseen_and_the_watch_goes_on(tmp_path: Path) -> None:
    import cv2

    frames = [np.full((720, 1280, 3), SKIN, np.uint8)] * 2

    def detect(frame: Any) -> np.ndarray:
        raise cv2.error("the frame cannot be read")

    out = tmp_path / "looks.jsonl"
    count = live.watch(
        lambda: frames.pop() if frames else None, out, detect, lambda f, bboxes: None, pace=False
    )
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert count == 2 and all(
        row["state"] == position.UNSEEN and row["fighters"] == 0 for row in rows
    )
