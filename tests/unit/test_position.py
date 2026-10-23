from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from fightprob.video.poses import (
    KEYPOINTS,
    L_ELBOW,
    L_HIP,
    L_KNEE,
    L_SHOULDER,
    L_WRIST,
    NOSE,
    R_HIP,
    R_KNEE,
    R_SHOULDER,
    SPOTS,
    Poses,
    patch_colour,
    spot_colours,
)
from fightprob.video.position import (
    CLINCH,
    DISTANCE,
    GROUND,
    UNSEEN,
    Thresholds,
    Watched,
    at_average_round,
    choose,
    compare,
    errors,
    estimate,
    fighter_sized,
    frame_states,
    gate,
    grid,
    mean_absolute_error,
    official_seconds,
    round_summary,
    seconds_by_round,
    smooth,
    trunk_lean,
    typical_error,
    typical_shares,
)

Box = tuple[float, float, float, float]
Tone = float | tuple[float, float, float]  # one grey level, or blue, green and red
SKIN, BLACK = 120.0, 20.0


@dataclass(frozen=True)
class Someone:
    """A person in a box, with a trunk tilted `lean` degrees from upright and two tones."""

    box: Box
    lean: float = 0.0
    upper: Tone = SKIN
    lower: Tone = SKIN
    seen: bool = True


def _someone(
    box: Box, *, lean_deg: float = 0.0, upper: Tone = SKIN, lower: Tone = SKIN, seen: bool = True
) -> Someone:
    return Someone(box, lean_deg, upper, lower, seen)


def _poses(frames: list[list[Someone]], rounds: list[int] | None = None) -> Poses:
    count, people = len(frames), max(max(len(frame) for frame in frames), 1)
    boxes = np.full((count, people, 4), np.nan, np.float32)
    keypoints = np.full((count, people, KEYPOINTS, 2), np.nan, np.float32)
    scores = np.full((count, people, KEYPOINTS), np.nan, np.float32)
    upper = np.full((count, people, 3), np.nan, np.float32)
    shorts = np.full((count, people, 3), np.nan, np.float32)
    for index, frame in enumerate(frames):
        for person, spec in enumerate(frame):
            x1, y1, x2, y2 = spec.box
            boxes[index, person] = (x1, y1, x2, y2)
            angle = np.radians(spec.lean)
            hip = ((x1 + x2) / 2, (y1 + y2) / 2)
            shoulder = (hip[0] + 100 * np.sin(angle), hip[1] - 100 * np.cos(angle))
            points = np.zeros((KEYPOINTS, 2), np.float32)
            for left, right, (x, y) in ((L_HIP, R_HIP, hip), (L_SHOULDER, R_SHOULDER, shoulder)):
                points[left], points[right] = (x - 20, y), (x + 20, y)
            keypoints[index, person] = points
            scores[index, person] = 0.9 if spec.seen else 0.1
            upper[index, person], shorts[index, person] = spec.upper, spec.lower
    return Poses(
        video_s=np.arange(count) / 10,
        round=np.array(rounds or [1] * count, np.int32),
        elapsed_s=np.arange(count) / 10,
        boxes=boxes,
        keypoints=keypoints,
        scores=scores,
        shorts=shorts,
        upper=upper,
        spots=np.full((count, people, len(SPOTS), 3), np.nan, np.float32),
        width=1280,
        height=720,
    )


LEFT: Box = (200, 150, 400, 650)
RIGHT: Box = (800, 150, 1000, 650)
FAN: Box = (1100, 300, 1160, 380)


def test_trunk_lean_is_measured_from_upright() -> None:
    poses = _poses(
        [[_someone(LEFT), _someone(RIGHT, lean_deg=90), _someone(FAN, lean_deg=30, seen=False)]]
    )
    lean = trunk_lean(poses)
    assert lean[0, 0] == pytest.approx(0, abs=1e-4) and lean[0, 1] == pytest.approx(90, abs=1e-4)
    assert np.isnan(lean[0, 2])


def test_the_referee_and_the_crowd_are_not_fighter_sized() -> None:
    referee = _someone((500, 100, 700, 700), upper=BLACK, lower=BLACK)
    black_top = _someone(RIGHT, upper=BLACK, lower=SKIN)  # a fighter in a dark top shows skin
    poses = _poses([[_someone(LEFT), referee, _someone(FAN)], [black_top, referee, _someone(FAN)]])
    assert fighter_sized(poses, Thresholds()).tolist() == [[True, False, False]] * 2
    # Dark skin under the lights is as dark as the referee's shirt, but redder than it is blue.
    dark_skin = _someone(RIGHT, upper=(28.0, 38.0, 55.0), lower=BLACK)
    assert fighter_sized(_poses([[dark_skin, referee]]), Thresholds()).tolist() == [[True, False]]
    cold = Thresholds(referee_warm=40.0)  # with no test of warmth, that fighter is lost
    assert fighter_sized(_poses([[dark_skin, referee]]), cold).tolist() == [[False, False]]
    # A dark upper body with the legs out of view is still taken for the referee.
    cropped = _poses([[_someone(LEFT), _someone((500, 100, 700, 700), upper=BLACK, lower=np.nan)]])
    assert fighter_sized(cropped, Thresholds()).tolist() == [[True, False]]
    # Someone much smaller than the largest fighter is set aside even when not tiny.
    small = _poses([[_someone((100, 100, 700, 700)), _someone((800, 300, 950, 600))]])
    assert fighter_sized(small, Thresholds()).tolist() == [[True, False]]
    assert fighter_sized(small, Thresholds(relative_area=0.1)).tolist() == [[True, True]]


def test_frames_are_sorted_into_distance_clinch_and_ground() -> None:
    referee = _someone((550, 100, 700, 700), upper=BLACK, lower=BLACK)
    merged_standing = _someone((350, 100, 750, 700))  # one tall box holding both fighters
    merged_down = _someone((300, 400, 900, 700))  # one wide box
    frames = [
        [_someone(LEFT), _someone(RIGHT), referee],  # two apart
        [_someone(LEFT), _someone((230, 180, 400, 640))],  # one box wholly inside the other
        [merged_standing, referee, _someone(FAN)],  # tied up on the feet
        [merged_down, referee],  # tied up on the mat
        [_someone(LEFT), _someone(RIGHT, lean_deg=80)],  # one of two is down
        [_someone(LEFT, lean_deg=75), referee],  # a lone tall box whose trunk is flat
        [referee, _someone(FAN)],  # no fighter in view
        [],
    ]
    states = frame_states(_poses(frames))
    assert states.tolist() == [DISTANCE, CLINCH, CLINCH, GROUND, GROUND, GROUND, UNSEEN, UNSEEN]


def test_thresholds_move_the_lines() -> None:
    bent = _poses([[_someone(LEFT), _someone(RIGHT, lean_deg=40)]])
    assert frame_states(bent).tolist() == [DISTANCE]
    assert frame_states(bent, Thresholds(lean_deg=30)).tolist() == [GROUND]
    touching = _poses([[_someone(LEFT), _someone((320, 150, 520, 650))]])  # 40% shared
    assert frame_states(touching).tolist() == [DISTANCE]
    assert frame_states(touching, Thresholds(overlap=0.3)).tolist() == [CLINCH]
    squat = _poses([[_someone((300, 300, 720, 700))]])  # 1.05 times wider than tall
    assert frame_states(squat, Thresholds(wide=1.1)).tolist() == [CLINCH]
    assert frame_states(squat, Thresholds(wide=1.0)).tolist() == [GROUND]
    # One fighter alone in a box no wider than a person: the other is out of view, not tied up.
    lone = _poses([[_someone(LEFT)]])  # 0.4 times as wide as tall
    assert frame_states(lone, Thresholds(narrow=0.0)).tolist() == [CLINCH]
    assert frame_states(lone, Thresholds(narrow=0.5)).tolist() == [DISTANCE]
    assert frame_states(
        _poses([[_someone(LEFT, lean_deg=80)]]), Thresholds(narrow=0.5)
    ).tolist() == [GROUND]


def test_smoothing_drops_flickers_and_fills_short_gaps() -> None:
    states = np.array([DISTANCE] * 10 + [GROUND] + [DISTANCE] * 4 + [UNSEEN] * 2 + [CLINCH] * 10)
    smoothed = smooth(states, 5)
    assert smoothed[10] == DISTANCE  # a one-frame flicker
    assert (smoothed != UNSEEN).all()  # the gap takes its neighbours' state
    assert smoothed[:13].tolist() == [DISTANCE] * 13 and smoothed[-8:].tolist() == [CLINCH] * 8
    nothing = smooth(np.array([UNSEEN] * 9), 5)
    assert (nothing == UNSEEN).all()
    assert smooth(states, 1).tolist() == states.tolist()


def test_smoothing_a_stretch_shorter_than_its_window_keeps_its_length() -> None:
    short = np.array([DISTANCE, DISTANCE, GROUND, GROUND, GROUND])
    assert len(smooth(short, 21)) == 5 and (smooth(short, 21) == GROUND).sum() >= 3
    assert len(smooth(np.array([], int), 21)) == 0


def test_seconds_per_round_fill_the_round_from_the_frames_that_were_seen() -> None:
    rounds = [1] * 3000 + [2] * 1000
    poses = _poses([[_someone(LEFT)]] * 4000, rounds)
    states = np.array(
        [DISTANCE] * 1500 + [CLINCH] * 750 + [GROUND] * 450 + [UNSEEN] * 300 + [GROUND] * 1000
    )
    table = seconds_by_round(poses, states, {2: 100.0})
    first, second = table.rows(named=True)
    assert first["seen_share"] == pytest.approx(0.9)
    # 2,700 seen frames stand for the whole 300 seconds.
    assert first["distance_s"] == pytest.approx(300 * 1500 / 2700)
    assert first["clinch_s"] + first["ground_s"] + first["distance_s"] == pytest.approx(300)
    # The clock says the second round ended after 100 seconds, all of it on the ground.
    assert second["ground_s"] == pytest.approx(100.0) and second["distance_s"] == 0


def test_a_round_summary_says_how_the_round_ended() -> None:
    # Two minutes: the first apart, the last with one fighter down on the mat.
    apart = [[_someone(LEFT), _someone(RIGHT)]] * 600
    down = [[_someone(LEFT, lean_deg=85.0)]] * 600
    summary = round_summary(_poses(apart + down), {1: 120.0}).row(0, named=True)
    assert summary["distance_s"] == pytest.approx(60.0, abs=1.0)
    assert summary["ground_s"] == pytest.approx(60.0, abs=1.0)
    assert summary["late_ground_s"] == pytest.approx(60.0, abs=1.0)
    # The other way round, the last minute is spent standing apart.
    summary = round_summary(_poses(down + apart), {1: 120.0}).row(0, named=True)
    assert summary["late_ground_s"] == pytest.approx(0.0, abs=1.0)


def test_estimates_are_compared_with_the_official_seconds() -> None:
    official_rows = pl.DataFrame(
        [
            {"fight_id": "f1", "side": side, "round": number, "distance_s": distance,
             "clinch_s": clinch, "ground_s": ground}
            for number, (distance, clinch, ground) in enumerate([(200, 60, 40), (300, 0, 0)], 1)
            for side in ("a", "b")
        ]
        + [{"fight_id": "other", "side": "a", "round": 1, "distance_s": 1, "clinch_s": 1,
            "ground_s": 298}]
    )  # fmt: skip
    official = official_seconds(official_rows, "f1")
    assert official["round"].to_list() == [1, 2]  # one row a round, not one per fighter
    estimated = pl.DataFrame(
        {"round": [1, 2], "seen_share": [1.0, 1.0], "distance_s": [190.0, 280.0],
         "clinch_s": [80.0, 20.0], "ground_s": [30.0, 0.0]}
    )  # fmt: skip
    compared = compare(estimated, official)
    assert compared["distance_error_s"].to_list() == [-10.0, -20.0]
    assert compared["clinch_error_s"].to_list() == [20.0, 20.0]
    assert mean_absolute_error(compared) == pytest.approx((10 + 20 + 20 + 20 + 10 + 0) / 6)


def test_thresholds_are_chosen_by_their_error_against_the_official_seconds() -> None:
    apart = [_someone(LEFT), _someone(RIGHT)]
    touching = [_someone(LEFT), _someone((320, 150, 520, 650))]  # 40% shared
    poses = _poses([apart] * 100 + [touching] * 100)
    assert estimate(poses)["distance_s"].to_list() == [300.0]  # apart, at the default overlap
    official = pl.DataFrame(
        {"round": [1], "official_distance_s": [150.0], "official_clinch_s": [150.0],
         "official_ground_s": [0.0]}
    )  # fmt: skip
    fight = Watched("one", poses, {1: 300.0}, official)
    loose = Thresholds(overlap=0.3)
    table = errors([fight, fight], loose)
    assert table["fight"].to_list() == ["one", "one"]
    assert mean_absolute_error(table) == pytest.approx(0.0, abs=1e-9)
    assert mean_absolute_error(errors([fight])) == pytest.approx(100.0)
    chosen, error = choose([fight], [Thresholds(), loose])
    assert chosen == loose and error == pytest.approx(0.0, abs=1e-9)
    assert len(grid()) == 768 and Thresholds() in grid()


def test_the_average_round_is_the_yardstick_for_an_error() -> None:
    rows = pl.DataFrame(
        [
            {"fight_id": "f1", "side": side, "round": number, "distance_s": distance,
             "clinch_s": clinch, "ground_s": ground}
            for number, (distance, clinch, ground) in enumerate([(200, 60, 40), (300, 0, 0)], 1)
            for side in ("a", "b")
        ]
    )  # fmt: skip
    shares = typical_shares(rows)
    assert shares == pytest.approx({"distance": 500 / 600, "clinch": 0.1, "ground": 40 / 600})
    # Guessing 250 / 30 / 20 for both rounds misses by 50, 30 and 20 seconds each time.
    assert typical_error(official_seconds(rows, "f1"), shares) == pytest.approx(100 / 3)


def _compared(
    fight: str,
    errors_s: tuple[float, float, float],
    official_s: tuple[float, float, float] = (180.0, 60.0, 60.0),
) -> dict[str, object]:
    """One round with UFC's split as given (180 / 60 / 60 unless said), the rule off by these
    seconds."""
    return {"fight": fight, "official_distance_s": official_s[0],
            "official_clinch_s": official_s[1], "official_ground_s": official_s[2],
            "distance_error_s": errors_s[0], "clinch_error_s": errors_s[1],
            "ground_error_s": errors_s[2]}  # fmt: skip


SHARES = {"distance": 0.5, "clinch": 0.25, "ground": 0.25}  # 150 / 75 / 75 of a 300 s round
NEAR = ((0.0, 0.0, 0.0), (180.0, 60.0, 60.0))  # the average round misses by 20 s, the rule by 0
OFF = ((12.0, -6.0, -6.0), (150.0, 75.0, 75.0))  # the average round is exact, the rule off by 8


def test_the_gate_needs_a_small_error_and_a_gain_over_the_average_round() -> None:
    good = pl.DataFrame([_compared(f"f{n}", (6.0, -3.0, -3.0)) for n in range(12)])
    result = gate(good, SHARES)
    assert result["fights"] == 12 and result["error_s"] == pytest.approx(4.0)
    assert result["typical_s"] == pytest.approx(20.0)  # misses by 30, 15 and 15
    assert result["gain_s"] == pytest.approx(16.0) and result["gain_low_s"] > 0
    assert result["passes"]


def test_the_gate_fails_on_either_of_its_two_parts_alone() -> None:
    # Far better than the average round (which misses 300 / 0 / 0 by 100 s), but 16 s off.
    wide = pl.DataFrame(
        [_compared(f"f{n}", (24.0, -12.0, -12.0), (300.0, 0.0, 0.0)) for n in range(12)]
    )
    result = gate(wide, SHARES)
    assert result["error_s"] == pytest.approx(16.0) and not result["small_error"]
    assert result["beats_average"] and not result["passes"]
    # Within the bar and better on average, but the gain rests on four fights of twelve.
    mixed = pl.DataFrame(
        [_compared(f"a{n}", *NEAR) for n in range(4)] + [_compared(f"b{n}", *OFF) for n in range(8)]
    )
    result = gate(mixed, SHARES)
    assert result["small_error"] and result["gain_s"] == pytest.approx(16 / 12)
    assert result["gain_low_s"] < 0 < result["gain_high_s"] and not result["passes"]


def test_the_interval_resamples_whole_fights_not_rounds() -> None:
    # Twenty rounds would make the gain look sure; two fights are two pieces of evidence, and
    # a quarter of the resamples draw the worse fight twice.
    two = pl.DataFrame([_compared("a", *NEAR)] * 12 + [_compared("b", *OFF)] * 8)
    result = gate(two, SHARES)
    assert result["fights"] == 2 and result["gain_s"] == pytest.approx(8.8)
    assert result["gain_low_s"] == pytest.approx(-8.0) and not result["passes"]


def test_the_gate_is_the_reports_error_and_yardstick_whatever_the_order_of_rounds() -> None:
    rounds = pl.DataFrame(
        [_compared(f"a{n}", *NEAR) for n in range(4)]
        + [_compared(f"b{n}", *OFF) for n in range(8)]
        + [_compared("a0", (3.0, -2.0, -1.0), (60.0, 30.0, 30.0))]  # a short last round
    )
    result = gate(rounds, SHARES)
    assert result["error_s"] == pytest.approx(mean_absolute_error(rounds))
    assert result["typical_s"] == pytest.approx(typical_error(rounds, SHARES))
    assert gate(rounds.sample(fraction=1.0, shuffle=True, seed=1), SHARES) == result
    # Seed 0 drawing fights in name order; drawn in the order of a hash, it would differ.
    assert (result["gain_low_s"], result["gain_high_s"]) == pytest.approx((-17 / 3, 122 / 15))
    assert (result["error_low_s"], result["error_high_s"]) == pytest.approx((3.0, 22 / 3))


def test_the_bar_is_at_most_fifteen_seconds_and_the_gain_must_be_above_zero() -> None:
    at_bar = pl.DataFrame(
        [_compared(f"f{n}", (22.5, -11.25, -11.25), (300.0, 0.0, 0.0)) for n in range(12)]
    )
    assert gate(at_bar, SHARES)["error_s"] == 15.0 and gate(at_bar, SHARES)["passes"]
    # The rule exactly as far off as the average round, on every fight: no gain at all.
    level = pl.DataFrame([_compared(f"f{n}", (30.0, -15.0, -15.0)) for n in range(12)])
    assert gate(level, SHARES)["gain_low_s"] == 0.0 and not gate(level, SHARES)["beats_average"]


def test_a_fight_left_out_counts_as_the_average_round() -> None:
    official = pl.DataFrame([_compared("f1", (0.0, 0.0, 0.0))]).drop(
        "distance_error_s", "clinch_error_s", "ground_error_s"
    )
    filled = at_average_round(official, SHARES)
    assert filled.row(0, named=True) == {
        **_compared("f1", (-30.0, 15.0, 15.0)),  # guesses 150 / 75 / 75 against 180 / 60 / 60
    }
    result = gate(filled, SHARES)
    assert result["error_s"] == pytest.approx(result["typical_s"]) and result["gain_s"] == 0.0


def test_the_gate_refuses_a_round_with_a_missing_second() -> None:
    whole = _compared("f1", (6.0, -3.0, -3.0))
    for gap in ({"clinch_error_s": None}, {"official_ground_s": float("nan")}):
        with pytest.raises(ValueError, match="missing second"):
            gate(pl.DataFrame([whole, {**whole, "fight": "f2", **gap}]), SHARES)


def test_patch_colour_is_the_median_inside_the_keypoints() -> None:
    frame = np.zeros((200, 200, 3), np.uint8)
    frame[100:160, 50:110] = (200, 40, 10)  # a blue pair of shorts
    points = np.zeros((KEYPOINTS, 2), np.float32)
    scores: NDArray[np.float32] = np.full(KEYPOINTS, 0.9, np.float32)
    points[L_HIP], points[R_HIP] = (60, 100), (100, 100)
    points[L_KNEE], points[R_KNEE] = (60, 160), (100, 160)
    lower = (L_HIP, R_HIP, L_KNEE, R_KNEE)
    assert patch_colour(frame, points, scores, lower).tolist() == [200, 40, 10]
    hidden = scores.copy()
    hidden[L_KNEE] = 0.1
    assert np.isnan(patch_colour(frame, points, hidden, lower)).all()
    points[L_KNEE], points[R_KNEE] = (60, 101), (61, 101)  # a sliver: too small to trust
    points[L_HIP], points[R_HIP] = (60, 100), (61, 100)
    assert np.isnan(patch_colour(frame, points, scores, lower)).all()


def test_spot_colours_are_read_at_points_along_the_body() -> None:
    frame = np.zeros((400, 400, 3), np.uint8)
    frame[195:230, 180:220] = (10, 10, 200)  # red shorts just below the hips
    frame[150:170, 290:330] = (200, 30, 30)  # a blue glove beyond the left wrist
    points = np.zeros((KEYPOINTS, 2), np.float32)
    scores: NDArray[np.float32] = np.full(KEYPOINTS, 0.9, np.float32)
    points[L_HIP], points[R_HIP] = (190, 200), (210, 200)
    points[L_KNEE], points[R_KNEE] = (190, 300), (210, 300)
    points[L_ELBOW], points[L_WRIST] = (200, 160), (280, 160)
    scores[NOSE] = 0.1
    box = np.array([150, 50, 250, 350], np.float32)
    colours = spot_colours(frame, points, scores, box)
    named = dict(zip(SPOTS, colours.tolist(), strict=True))
    assert named["pelvis"] == [10, 10, 200]  # a tenth of the way from the hips to the knees
    assert named["left_hand"] == [200, 30, 30]  # 1.3 times the forearm from the elbow
    assert named["left_wrist"] == [0, 0, 0]  # the wrist itself is short of the glove
    assert np.isnan(named["head"]).all()  # the nose was not seen
    assert colours.shape == (len(SPOTS), 3)


def test_poses_survive_a_round_trip_to_disk(tmp_path: Path) -> None:
    poses = _poses([[_someone(LEFT), _someone(RIGHT)]] * 3, [1, 1, 2])
    poses.save(tmp_path / "derived" / "poses.npz")
    again = Poses.load(tmp_path / "derived" / "poses.npz")
    assert (again.width, again.height) == (1280, 720)
    assert again.round.tolist() == [1, 1, 2]
    assert np.array_equal(again.keypoints, poses.keypoints, equal_nan=True)
    # A file from before a field was kept says so, instead of failing on the missing name.
    np.savez_compressed(tmp_path / "old.npz", boxes=poses.boxes, width=1280, height=720)
    with pytest.raises(ValueError, match="extract it again"):
        Poses.load(tmp_path / "old.npz")
