import numpy as np
import pytest

from fightprob.video.identity import SHORTS, WRISTS
from fightprob.video.poses import KEYPOINTS, L_HIP, R_HIP, SPOTS
from fightprob.video.tangle import PEOPLE, Corners, Tangles, distinct, name, on_top

Colour = tuple[float, float, float]
RED_SHORTS, BLUE_SHORTS = (30.0, 30.0, 160.0), (160.0, 60.0, 20.0)  # BGR
RED_TAPE, BLUE_TAPE = (40.0, 30.0, 150.0), (150.0, 40.0, 30.0)
CORNERS = Corners(
    red_shorts=np.tile(RED_SHORTS, 3),
    blue_shorts=np.tile(BLUE_SHORTS, 3),
    red_tape=110.0,
    blue_tape=-120.0,
)


def _skeleton(x: float, hips_y: float) -> np.ndarray:
    points = np.stack([np.full(KEYPOINTS, x), np.linspace(100, 600, KEYPOINTS)], axis=1)
    points[[L_HIP, R_HIP], 1] = hips_y
    return points.astype(np.float32)


def _tangles(people: list[list[tuple[float, float, Colour, Colour]]]) -> Tangles:
    """One row per look; each person is (x, hips y, shorts colour, tape colour)."""
    count = len(people)
    tangles = Tangles(
        look=np.arange(count),
        boxes=np.full((count, PEOPLE, 4), np.nan, np.float32),
        keypoints=np.full((count, PEOPLE, KEYPOINTS, 2), np.nan, np.float32),
        scores=np.full((count, PEOPLE, KEYPOINTS), np.nan, np.float32),
        spots=np.full((count, PEOPLE, len(SPOTS), 3), np.nan, np.float32),
    )
    for row, found in enumerate(people):
        for slot, (x, hips_y, shorts, tape) in enumerate(found):
            tangles.boxes[row, slot] = (x - 100, 100, x + 100, 600)
            tangles.keypoints[row, slot] = _skeleton(x, hips_y)
            tangles.scores[row, slot] = 0.9
            tangles.spots[row, slot, list(SHORTS)] = shorts
            tangles.spots[row, slot, list(WRISTS)] = tape
    return tangles


def test_near_copies_of_a_skeleton_are_dropped() -> None:
    points = np.stack([_skeleton(300, 350), _skeleton(303, 352), _skeleton(500, 350)])
    scores = np.full((3, KEYPOINTS), 0.9, np.float32)
    assert distinct(points, scores) == [0, 2]


def test_tangled_fighters_are_named_by_their_shorts_and_checked_by_their_tape() -> None:
    tangles = _tangles(
        [
            [(300, 350, BLUE_SHORTS, BLUE_TAPE), (500, 400, RED_SHORTS, RED_TAPE)],
            [(300, 350, RED_SHORTS, BLUE_TAPE), (500, 400, BLUE_SHORTS, RED_TAPE)],  # tape says no
            [(300, 350, RED_SHORTS, RED_TAPE)],  # alone, and clearly red
            [],
        ]
    )
    named = name(tangles, CORNERS, by="shorts")
    assert named.red.tolist() == [1, 0, 0, -1]
    assert named.blue.tolist() == [0, 1, -1, -1]
    assert named.cues_agree[:2].tolist() == [1.0, 0.0]
    assert np.isnan(named.cues_agree[2:]).all()


def test_on_the_ground_the_fighter_with_higher_hips_is_on_top() -> None:
    tangles = _tangles(
        [
            [(300, 300, RED_SHORTS, RED_TAPE), (320, 450, BLUE_SHORTS, BLUE_TAPE)],  # red higher
            [(300, 460, RED_SHORTS, RED_TAPE), (320, 300, BLUE_SHORTS, BLUE_TAPE)],  # blue higher
            [(300, 400, RED_SHORTS, RED_TAPE), (320, 410, BLUE_SHORTS, BLUE_TAPE)],  # too close
            [(300, 300, RED_SHORTS, RED_TAPE), (320, 450, BLUE_SHORTS, BLUE_TAPE)],  # standing
        ]
    )
    named = name(tangles, CORNERS)
    ground = np.array([True, True, True, False])
    top = on_top(tangles, named, ground, height=720)
    assert top[:2].tolist() == [1.0, 0.0]
    assert np.isnan(top[2:]).all()
    assert named.red.tolist() == [0, 0, 0, 0] and named.blue.tolist() == [1, 1, 1, 1]


def test_stored_tangles_round_trip(tmp_path) -> None:  # type: ignore[no-untyped-def]
    tangles = _tangles([[(300, 350, RED_SHORTS, RED_TAPE)]])
    tangles.save(tmp_path / "tangles.npz")
    again = Tangles.load(tmp_path / "tangles.npz")
    assert again.keypoints == pytest.approx(tangles.keypoints, nan_ok=True)


def test_tangled_fighters_can_be_named_by_the_tape_instead() -> None:
    tangles = _tangles(
        [
            [(300, 350, RED_SHORTS, BLUE_TAPE), (500, 400, BLUE_SHORTS, RED_TAPE)],
            [(300, 350, RED_SHORTS, RED_TAPE), (500, 400, BLUE_SHORTS, (100.0, 40.0, 110.0))],
        ]
    )
    by_tape = name(tangles, CORNERS, by="tape")
    assert by_tape.red.tolist() == [1, 0] and by_tape.blue.tolist() == [0, 1]
    both = name(tangles, CORNERS, by="both")
    assert both.red.tolist() == [-1, 0]  # the cues disagree on the first look
    with pytest.raises(ValueError):
        name(tangles, CORNERS, by="height")
