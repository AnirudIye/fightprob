from typing import Any

import numpy as np
import polars as pl
import pytest

from fightprob.video import signals
from fightprob.video.identity import Identity
from fightprob.video.poses import (
    KEYPOINTS,
    L_ANKLE,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    R_ANKLE,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    SPOTS,
    Poses,
)
from fightprob.video.position import DISTANCE

LOOKS = 60


def _poses(looks: int = LOOKS) -> Poses:
    """Two upright fighters who stand still, each with a torso of 100 pixels, ten looks a second."""
    keypoints = np.full((looks, 2, KEYPOINTS, 2), np.nan, np.float32)
    boxes = np.zeros((looks, 2, 4), np.float32)
    for person, x in ((0, 300.0), (1, 700.0)):
        keypoints[:, person, [L_SHOULDER, R_SHOULDER]] = [[x - 20, 200], [x + 20, 200]]
        keypoints[:, person, [L_HIP, R_HIP]] = [[x - 20, 300], [x + 20, 300]]
        keypoints[:, person, [L_WRIST, R_WRIST]] = [[x - 20, 150], [x + 20, 150]]
        keypoints[:, person, [L_ANKLE, R_ANKLE]] = [[x - 25, 500], [x + 25, 500]]
        boxes[:, person] = (x - 100, 100, x + 100, 600)
    return Poses(
        video_s=np.arange(looks) / 10,
        round=np.ones(looks, np.int32),
        elapsed_s=np.arange(looks) / 10,
        boxes=boxes,
        keypoints=keypoints,
        scores=np.full((looks, 2, KEYPOINTS), 0.9, np.float32),
        shorts=np.full((looks, 2, 3), np.nan, np.float32),
        upper=np.full((looks, 2, 3), np.nan, np.float32),
        spots=np.full((looks, 2, len(SPOTS), 3), np.nan, np.float32),
        width=1280,
        height=720,
    )


def _who(looks: int = LOOKS) -> Identity:
    return Identity(
        red=np.zeros(looks, np.intp),
        blue=np.ones(looks, np.intp),
        followed=1.0,
        agreement=1.0,
        apart=1.0,
    )


@pytest.fixture(autouse=True)
def _every_look_at_distance(monkeypatch: pytest.MonkeyPatch) -> None:
    # The state of a look has its own tests (test_position); here every look is at distance.
    monkeypatch.setattr(
        signals, "frame_states", lambda poses: np.full(len(poses.video_s), DISTANCE)
    )


def _row(frame: pl.DataFrame, corner: str) -> dict[str, Any]:
    return frame.filter(pl.col("corner") == corner).row(0, named=True)


def test_wrists_above_the_shoulders_are_a_full_guard() -> None:
    red = _row(signals.round_signals(_poses(), _who()), "red")
    assert red["guard"] == 1.0 and red["looks"] == LOOKS and red["round"] == 1
    assert red["stance"] == pytest.approx(0.5) and red["lean"] == pytest.approx(0.0)
    assert red["forward"] == pytest.approx(0.0)


def test_a_wrist_that_moves_half_a_torso_in_a_tenth_of_a_second() -> None:
    poses = _poses()
    poses.keypoints[1::2, 0, L_WRIST, 0] += 50  # red's left wrist, to and fro
    frame = signals.round_signals(poses, _who())
    assert _row(frame, "red")["hand_speed"] == pytest.approx(5.0, rel=0.05)
    assert _row(frame, "blue")["hand_speed"] == pytest.approx(0.0)


def test_a_look_where_the_fighter_is_not_identified_is_not_counted() -> None:
    who = _who()
    who.red[:5] = -1
    frame = signals.round_signals(_poses(), who)
    assert _row(frame, "red")["looks"] == LOOKS - 5 and _row(frame, "blue")["looks"] == LOOKS


def test_too_few_counted_looks_give_nulls() -> None:
    red = _row(signals.round_signals(_poses(40), _who(40)), "red")
    assert red["looks"] == 40
    assert all(red[name] is None for name in signals.SIGNALS)
