import numpy as np
import pytest

from fightprob.video.identity import (
    SHORTS,
    WRISTS,
    identify,
    left_foot_forward,
    orient,
    redness,
    stance_check,
    tracklets,
)
from fightprob.video.poses import KEYPOINTS, L_ANKLE, L_HIP, R_ANKLE, R_HIP, SPOTS, Poses
from fightprob.video.position import Thresholds, fighter_sized

Colour = tuple[float, float, float]  # blue, green, red
RED_TAPE, BLUE_TAPE = (40.0, 30.0, 150.0), (150.0, 40.0, 30.0)
GREEN, BLACK = (40.0, 120.0, 40.0), (25.0, 25.0, 25.0)
Frame = tuple[float, float, float, int]  # time, where each fighter stands, the red corner's slot


def _poses(frames: list[Frame], shorts: tuple[Colour, Colour] = (GREEN, BLACK)) -> Poses:
    """Two fighters side by side. The red corner's fighter wears the first shorts and red tape."""
    count = len(frames)
    boxes = np.zeros((count, 2, 4), np.float32)
    spots = np.full((count, 2, len(SPOTS), 3), np.nan, np.float32)
    for index, (_, red_x, blue_x, red_slot) in enumerate(frames):
        for slot, x, cloth, tape in (
            (red_slot, red_x, shorts[0], RED_TAPE),
            (1 - red_slot, blue_x, shorts[1], BLUE_TAPE),
        ):
            boxes[index, slot] = (x - 100, 100, x + 100, 600)
            spots[index, slot, list(SHORTS)] = cloth
            spots[index, slot, list(WRISTS)] = tape
    return Poses(
        video_s=np.array([frame[0] for frame in frames]),
        round=np.ones(count, np.int32),
        elapsed_s=np.array([frame[0] for frame in frames]),
        boxes=boxes,
        keypoints=np.zeros((count, 2, KEYPOINTS, 2), np.float32),
        scores=np.full((count, 2, KEYPOINTS), 0.9, np.float32),
        shorts=np.full((count, 2, 3), 120.0, np.float32),
        upper=np.full((count, 2, 3), 120.0, np.float32),
        spots=spots,
        width=1280,
        height=720,
    )


def _three_runs() -> tuple[list[Frame], list[int]]:
    """Twenty frames, a cut to the fighters on the other sides for fifteen, then five alone."""
    slots = [0, 1, 1, 0, 1, 0, 0, 1, 0, 1] * 4
    first = [(tick / 10, 300.0 + tick, 900.0, slots[tick]) for tick in range(20)]
    second = [(4.0 + tick / 10, 900.0, 300.0 - tick, slots[20 + tick]) for tick in range(15)]
    third = [(9.0 + tick / 10, 400.0, 800.0, slots[35 + tick]) for tick in range(5)]
    return [*first, *second, *third], slots


def test_two_fighters_are_followed_by_where_they_stand() -> None:
    frames, slots = _three_runs()
    poses = _poses(frames)
    found = tracklets(poses, fighter_sized(poses, Thresholds()))
    assert [len(track.frames) for track in found] == [20, 15]  # five frames are too few
    for track in found:
        # Whatever slot the detector gave it, the first fighter is the same one throughout.
        first_is_red = track.people[:, 0] == np.array(slots)[track.frames]
        assert first_is_red.all() or not first_is_red.any()
        assert (track.people.sum(axis=1) == 1).all()


def test_a_jump_or_two_boxes_too_close_to_tell_apart_ends_a_tracklet() -> None:
    steady = [(tick / 10, 300.0, 900.0, 0) for tick in range(12)]
    jumped = [(1.2 + tick / 10, 700.0, 1200.0, 0) for tick in range(12)]  # a change of camera
    poses = _poses([*steady, *jumped])
    assert [len(t.frames) for t in tracklets(poses, fighter_sized(poses, Thresholds()))] == [12, 12]
    crossing = [(tick / 10, 600.0, 600.0 + (0 if tick == 6 else 300), 0) for tick in range(12)]
    poses = _poses(crossing)
    found = tracklets(poses, fighter_sized(poses, Thresholds()), min_frames=5)
    assert [len(track.frames) for track in found] == [6, 5]


def test_tracklets_are_put_in_one_order_by_colour() -> None:
    green, black = np.array(GREEN * 3), np.array(BLACK * 3)
    swapped = np.array([False, True, True, False, True])
    pairs = np.array([[black, green] if swap else [green, black] for swap in swapped])
    pairs += np.random.default_rng(0).normal(0, 3, pairs.shape)
    flip, margin = orient(pairs, np.ones(5))
    assert (flip == swapped).all() or (flip != swapped).all()
    assert (margin > 0.5).all()
    alike = np.array([[black, black]] * 3)
    assert orient(alike, np.ones(3))[1].tolist() == [0, 0, 0]  # nothing to choose between
    unseen = pairs.copy()
    unseen[2, 0, 0] = np.nan
    flip, margin = orient(unseen, np.ones(5))
    assert not flip[2] and margin[2] == 0


def test_the_redder_wrists_are_read_off_the_spots() -> None:
    wrists = np.array([[RED_TAPE * 2, BLUE_TAPE * 2], [BLUE_TAPE + (np.nan,) * 3, (np.nan,) * 6]])
    red = redness(wrists)
    assert red[0].tolist() == [110.0, -120.0]
    assert red[1, 0] == -120.0 and np.isnan(red[1, 1])  # one wrist is enough; none is not


def test_each_fighter_is_named_in_every_followed_frame() -> None:
    frames, slots = _three_runs()
    who = identify(_poses(frames))
    followed = np.arange(35)
    assert who.red[followed].tolist() == slots[:35]
    assert who.blue[followed].tolist() == [1 - slot for slot in slots[:35]]
    assert (who.red[35:] == -1).all() and (who.blue[35:] == -1).all()
    assert who.followed == pytest.approx(35 / 40)
    assert who.agreement == 1.0 and who.apart > 0.5


def test_fighters_in_the_same_shorts_are_told_apart_by_the_tape_alone() -> None:
    frames, slots = _three_runs()
    who = identify(_poses(frames, shorts=(BLACK, BLACK)))
    assert who.red[:35].tolist() == slots[:35]
    assert who.apart == 0.0 and np.isnan(who.agreement)  # the shorts say nothing to check against


def _stand(poses: Poses, frame: int, slot: int, left_forward: bool) -> None:
    """Put a fighter's hips and feet in its box, one foot forward towards the other fighter."""
    x1, _, x2, _ = poses.boxes[frame, slot]
    middle = (x1 + x2) / 2
    other = poses.boxes[frame, 1 - slot]
    towards = 1.0 if (other[0] + other[2]) / 2 > middle else -1.0
    step = 60.0 * towards * (1 if left_forward else -1)
    poses.keypoints[frame, slot, [L_HIP, R_HIP]] = [[middle + 10, 350], [middle - 10, 350]]
    poses.keypoints[frame, slot, L_ANKLE] = [middle + step / 2, 590]
    poses.keypoints[frame, slot, R_ANKLE] = [middle - step / 2, 590]


def test_the_feet_say_which_fighter_stands_orthodox() -> None:
    frames, slots = _three_runs()
    poses = _poses(frames)
    for frame, red_slot in enumerate(slots[:35]):
        _stand(poses, frame, red_slot, left_forward=True)  # the red corner stands orthodox
        _stand(poses, frame, 1 - red_slot, left_forward=frame % 5 == 0)  # blue mostly not
    poses.scores[0, :, L_ANKLE] = 0.1  # a foot not seen: the frame does not count
    red_left, blue_left = left_foot_forward(poses, identify(poses))
    assert red_left == 1.0
    assert blue_left == pytest.approx(6 / 34)


def test_the_stances_on_record_say_whether_the_red_corner_is_right() -> None:
    assert stance_check(1.0, 0.18, "Orthodox", "Southpaw") == "agrees"
    assert stance_check(1.0, 0.18, "Southpaw", "Orthodox") == "DISAGREES"
    # Nothing to say without one of each stance on record, or without a clear gap.
    assert stance_check(0.9, 0.1, "Orthodox", "Orthodox") == "n/a"
    assert stance_check(0.9, 0.1, "Switch", "Southpaw") == "n/a"
    assert stance_check(0.1, 0.09, "Southpaw", "Orthodox") == "unclear"
    assert stance_check(float("nan"), 0.9, "Southpaw", "Orthodox") == "unclear"
