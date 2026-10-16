import numpy as np
import pytest

from fightprob.video.camera import CameraMotion
from fightprob.video.identity import Identity
from fightprob.video.movement import around, by_round, steps
from fightprob.video.poses import KEYPOINTS, L_HIP, R_HIP, SPOTS, Poses

LOOKS = 21


def _poses(red_x: list[float], blue_x: list[float]) -> Poses:
    keypoints = np.full((LOOKS, 2, KEYPOINTS, 2), np.nan, np.float32)
    boxes = np.zeros((LOOKS, 2, 4), np.float32)
    for look in range(LOOKS):
        for person, x in ((0, red_x[look]), (1, blue_x[look])):
            keypoints[look, person, [L_HIP, R_HIP]] = [[x - 10, 350], [x + 10, 350]]
            boxes[look, person] = (x - 100, 100, x + 100, 600)  # 500 pixels tall
    return Poses(
        video_s=np.arange(LOOKS) / 10,
        round=np.ones(LOOKS, np.int32),
        elapsed_s=np.arange(LOOKS) / 10,
        boxes=boxes,
        keypoints=keypoints,
        scores=np.full((LOOKS, 2, KEYPOINTS), 0.9, np.float32),
        shorts=np.full((LOOKS, 2, 3), np.nan, np.float32),
        upper=np.full((LOOKS, 2, 3), np.nan, np.float32),
        spots=np.full((LOOKS, 2, len(SPOTS), 3), np.nan, np.float32),
        width=1280,
        height=720,
    )


WHO = Identity(
    red=np.zeros(LOOKS, np.intp),
    blue=np.ones(LOOKS, np.intp),
    followed=1.0,
    agreement=1.0,
    apart=1.0,
)


def _panning(dx: float) -> CameraMotion:
    matrix = np.tile(np.array([[1.0, 0.0, dx], [0.0, 1.0, 0.0]]), (LOOKS, 1, 1))
    matrix[0] = np.nan
    return CameraMotion(np.arange(LOOKS) / 10, matrix, np.full(LOOKS, 100, np.int32))


def test_a_fighter_who_stays_put_on_screen_while_the_camera_pans_has_moved() -> None:
    # Both stand still on screen; the background slides 10 px right each look, so the
    # camera turned left: both fighters really moved 10 px left. Red is on the left.
    poses = _poses([300.0] * LOOKS, [700.0] * LOOKS)
    moved = steps(poses, WHO, _panning(10.0))
    assert np.isnan(moved[0]).all()
    assert moved[1:, 0] == pytest.approx(-10 / 500)  # red backed away from blue
    assert moved[1:, 1] == pytest.approx(10 / 500)  # blue came after red
    assert steps(poses, WHO, None)[1:] == pytest.approx(0.0)  # on screen, nothing moved


def test_forward_movement_is_summed_by_round_and_around_moments() -> None:
    red = [300.0 + 5 * look for look in range(LOOKS)]  # red walks at blue, 5 px a look
    poses = _poses(red, [700.0] * LOOKS)
    moved = steps(poses, WHO, _panning(0.0))
    table = by_round(poses, moved)
    red_row = table.filter(table["corner"] == "red").row(0, named=True)
    assert red_row["measured_s"] == pytest.approx(2.0)
    assert red_row["forward_per_min"] == pytest.approx(20 * 5 / 500 / 2.0 * 60)
    window = around(poses, moved, [1.0], before_s=0.5, after_s=0.0)
    assert window[0] == pytest.approx([6 * 5 / 500, 0.0])  # looks 0.5 s to 1.0 s, both ends in
