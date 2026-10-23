"""Standing apart, clinched, or on the ground: the state of a fight from pose.

UFC's own statistics split every round into seconds at distance, in the clinch and on
the ground. The same split is estimated here frame by frame, so that it can be checked
against those official seconds without labelling anything.

What the detector does decides the rules. Two fighters standing apart are found as two
people. Tied up, standing or on the mat, they are nearly always found as one. So:

- two fighter-sized people, apart and upright: distance;
- two that mostly overlap, or one alone in a box too wide for one person: clinch;
- one alone in a narrow upright box: distance, with the other fighter out of view;
- anyone whose trunk is far from upright, or one alone that is wider than tall: ground.

The referee is set aside by dress (black cloth above and dark below, where a fighter's
skin, however dark, is redder than it is blue), and spectators by size. The thresholds
were first chosen on two rounds of one fight. `choose` picks them again on any set of
fights, so that they can be scored on fights they have not seen.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.video.poses import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, VISIBLE, Poses

Array = NDArray[np.float64]

DISTANCE, CLINCH, GROUND, UNSEEN = 0, 1, 2, -1
STATES = {DISTANCE: "distance", CLINCH: "clinch", GROUND: "ground"}


@dataclass(frozen=True)
class Thresholds:
    """Where the rule draws its lines. Chosen on fifteen fights, scored on fifteen others."""

    referee_dark: float = 50.0  # clothing with a mean colour value under this is black
    referee_warm: float = 10.0  # and has less than this much more red than blue; skin has more
    min_area: float = 0.03  # of the frame; anyone smaller is in the crowd
    relative_area: float = 0.4  # of the largest fighter-sized person in the frame
    lean_deg: float = 70.0  # a trunk tilted further than this from vertical is down
    overlap: float = 0.9  # share of the smaller box inside the larger: tied up
    wide: float = 0.9  # a lone box wider than this many times its height is on the mat
    narrow: float = 0.5  # and one narrower than this is a single fighter, the other unseen
    smooth_s: float = 2.0  # a state has to hold about this long to count


def trunk_lean(poses: Poses) -> Array:
    """Per frame and person, how far the trunk is from upright, in degrees.

    The trunk runs from the middle of the hips to the middle of the shoulders: 0 is
    upright and 90 horizontal. A person whose shoulders or hips are not seen gets NaN.
    """
    points, scores = poses.keypoints.astype(float), poses.scores
    seen = (scores[:, :, [L_SHOULDER, R_SHOULDER, L_HIP, R_HIP]] >= VISIBLE).all(axis=2)
    shoulders = (points[:, :, L_SHOULDER] + points[:, :, R_SHOULDER]) / 2
    hips = (points[:, :, L_HIP] + points[:, :, R_HIP]) / 2
    spine = shoulders - hips
    # Image y grows downwards, so an upright trunk points to negative y.
    lean: Array = np.degrees(np.arctan2(np.abs(spine[..., 0]), -spine[..., 1]))
    lean[~seen] = np.nan
    return lean


def fighter_sized(poses: Poses, thresholds: Thresholds) -> NDArray[np.bool_]:
    """Per frame and person: big enough to be a fighter and not dressed like the referee.

    A referee is dark above and below. Fighters show skin, so a person is set aside
    only when every colour seen on them is dark, and the upper body is not skin: dark
    skin under arena lights is as dark as a black shirt, but it is warm where cloth is
    neutral.
    """
    boxes = poses.boxes.astype(float)
    area = (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])
    share = area / (poses.width * poses.height)
    upper, lower = poses.upper.mean(axis=2), poses.shorts.mean(axis=2)
    warmth = poses.upper[..., 2] - poses.upper[..., 0]  # red minus blue; stored blue first
    with np.errstate(invalid="ignore"):
        referee = (
            (np.nan_to_num(upper, nan=255.0) < thresholds.referee_dark)
            & (np.nan_to_num(warmth, nan=255.0) < thresholds.referee_warm)
            & (np.nan_to_num(lower, nan=0.0) < thresholds.referee_dark)
        )
        candidate = ~np.isnan(share) & ~referee & (share >= thresholds.min_area)
    sizes = np.where(candidate, share, 0.0)
    largest = sizes.max(axis=1, keepdims=True)
    result: NDArray[np.bool_] = candidate & (sizes >= thresholds.relative_area * largest)
    return result


def frame_states(poses: Poses, thresholds: Thresholds | None = None) -> NDArray[np.int_]:
    """The state of each frame; UNSEEN where no fighter-sized person was found."""
    thresholds = thresholds or Thresholds()
    boxes = poses.boxes.astype(float)
    area = (boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1])
    sizes = np.where(fighter_sized(poses, thresholds), area, 0.0)
    count = (sizes > 0).sum(axis=1)
    order = np.argsort(-sizes, axis=1)
    rows = np.arange(len(sizes))
    first, second = order[:, 0], order[:, 1] if sizes.shape[1] > 1 else order[:, 0]
    lean = np.nan_to_num(trunk_lean(poses), nan=0.0)
    box_a, box_b = boxes[rows, first], boxes[rows, second]
    with np.errstate(invalid="ignore", divide="ignore"):
        aspect = (box_a[:, 2] - box_a[:, 0]) / (box_a[:, 3] - box_a[:, 1])
        wide, narrow = aspect > thresholds.wide, aspect < thresholds.narrow
        shared = np.clip(
            np.minimum(box_a[:, 2], box_b[:, 2]) - np.maximum(box_a[:, 0], box_b[:, 0]), 0, None
        ) * np.clip(
            np.minimum(box_a[:, 3], box_b[:, 3]) - np.maximum(box_a[:, 1], box_b[:, 1]), 0, None
        )
        tied = shared / np.minimum(sizes[rows, first], sizes[rows, second]) >= thresholds.overlap
    down_a, down_b = (
        lean[rows, first] > thresholds.lean_deg,
        lean[rows, second] > thresholds.lean_deg,
    )

    states = np.full(len(sizes), UNSEEN)
    alone, pair = count == 1, count >= 2
    states[alone] = np.where(wide | down_a, GROUND, np.where(narrow, DISTANCE, CLINCH))[alone]
    states[pair] = np.where(down_a | down_b, GROUND, np.where(tied, CLINCH, DISTANCE))[pair]
    return states


def smooth(states: NDArray[np.int_], window: int) -> NDArray[np.int_]:
    """Replace each frame's state by the commonest seen state in a window around it.

    Frames where nothing could be told take their neighbours' state, so a fighter
    hidden for a moment does not end a clinch. A stretch with no seen frame in reach
    stays unseen.
    """
    if len(states) == 0:
        return states.copy()
    half = max(min(window // 2, (len(states) - 1) // 2), 0)  # never wider than the frames
    counts = np.stack(
        [np.convolve(states == state, np.ones(2 * half + 1), "same") for state in STATES]
    )
    best = np.array(list(STATES))[np.argmax(counts, axis=0)]
    return np.where(counts.sum(axis=0) > 0, best, UNSEEN)


def seconds_by_round(
    poses: Poses, states: NDArray[np.int_], lengths: dict[int, float] | None = None
) -> pl.DataFrame:
    """Seconds in each state per round, scaled so a round's seen frames fill its length.

    `lengths` gives each round's length in seconds, from the clock; a round not listed
    is taken to be a full five minutes. `seen_share` is the part of the round's frames
    with a state at all; the rest are spread over the states in proportion.
    """
    rows = []
    for number in np.unique(poses.round):
        inside = poses.round == number
        length = (lengths or {}).get(int(number), 300.0)
        seen = states[inside] != UNSEEN
        row: dict[str, float | int] = {"round": int(number), "seen_share": float(seen.mean())}
        for state, name in STATES.items():
            share = float((states[inside] == state).sum() / max(seen.sum(), 1))
            row[f"{name}_s"] = share * length
        rows.append(row)
    return pl.DataFrame(rows)


def official_seconds(position_rounds: pl.DataFrame, fight_id: str) -> pl.DataFrame:
    """UFC's own seconds at distance, in the clinch and on the ground, per round.

    The live feed reports the same split for both fighters, so one side is read.
    """
    return (
        position_rounds.filter((pl.col("fight_id") == fight_id) & (pl.col("side") == "a"))
        .select(
            pl.col("round").cast(pl.Int64),
            official_distance_s=pl.col("distance_s").cast(pl.Float64),
            official_clinch_s=pl.col("clinch_s").cast(pl.Float64),
            official_ground_s=pl.col("ground_s").cast(pl.Float64),
        )
        .sort("round")
    )


def compare(estimated: pl.DataFrame, official: pl.DataFrame) -> pl.DataFrame:
    """Estimated beside official seconds per round, with the error in each state."""
    joined = estimated.with_columns(pl.col("round").cast(pl.Int64)).join(official, on="round")
    return joined.with_columns(
        **{
            f"{name}_error_s": pl.col(f"{name}_s") - pl.col(f"official_{name}_s")
            for name in STATES.values()
        }
    )


def mean_absolute_error(compared: pl.DataFrame) -> float:
    """Average size of the error in seconds over every round and state."""
    errors = compared.select([pl.col(f"{name}_error_s").abs() for name in STATES.values()])
    return float(errors.to_numpy().mean())


def smoothed_states(poses: Poses, thresholds: Thresholds | None = None) -> NDArray[np.int_]:
    """The state of each frame, smoothed over about `smooth_s` seconds."""
    thresholds = thresholds or Thresholds()
    step = float(np.median(np.diff(poses.video_s))) if len(poses.video_s) > 1 else 1.0
    window = max(round(thresholds.smooth_s / step), 1) | 1
    return smooth(frame_states(poses, thresholds), window)


def estimate(
    poses: Poses, lengths: dict[int, float] | None = None, thresholds: Thresholds | None = None
) -> pl.DataFrame:
    """Seconds in each state per round from poses alone: frame states, smoothed and summed."""
    return seconds_by_round(poses, smoothed_states(poses, thresholds), lengths)


# The closing stretch of a round that `round_summary` looks at on its own.
LATE_S = 60.0


def round_summary(
    poses: Poses, lengths: dict[int, float] | None = None, thresholds: Thresholds | None = None
) -> pl.DataFrame:
    """What the video saw in each round: the seconds in each state, as `estimate` gives them,
    and `late_ground_s`, the seconds on the ground in the round's last `LATE_S` (scaled from
    the frames seen there; null when none was)."""
    states = smoothed_states(poses, thresholds)
    seconds = seconds_by_round(poses, states, lengths)
    late = []
    for number in seconds["round"].to_list():
        length = (lengths or {}).get(number, 300.0)
        window = min(LATE_S, length)
        inside = (poses.round == number) & (poses.elapsed_s >= length - window)
        inside &= states != UNSEEN
        late.append(float((states[inside] == GROUND).mean() * window) if inside.any() else None)
    return seconds.with_columns(late_ground_s=pl.Series(late, dtype=pl.Float64))


@dataclass(frozen=True)
class Watched:
    """One fight as the rule meets it: its poses, its round lengths and UFC's seconds."""

    name: str
    poses: Poses
    lengths: dict[int, float]
    official: pl.DataFrame


def errors(fights: Sequence[Watched], thresholds: Thresholds | None = None) -> pl.DataFrame:
    """Every round of these fights: estimated beside official seconds, with the errors."""
    return pl.concat(
        compare(estimate(fight.poses, fight.lengths, thresholds), fight.official).select(
            pl.lit(fight.name).alias("fight"), pl.all()
        )
        for fight in fights
    )


def grid() -> list[Thresholds]:
    """The settings tried when thresholds are chosen: a few values of each of five."""
    return [
        Thresholds(lean_deg=lean, overlap=overlap, wide=wide, narrow=narrow, relative_area=relative)
        for lean in (55.0, 62.5, 70.0, 77.5)
        for overlap in (0.6, 0.7, 0.8, 0.9)
        for wide in (0.7, 0.9, 1.1, 1.3)
        for narrow in (0.0, 0.4, 0.5, 0.6)
        for relative in (0.25, 0.4, 0.55)
    ]


def choose(
    fights: Sequence[Watched], candidates: Sequence[Thresholds] | None = None
) -> tuple[Thresholds, float]:
    """The setting with the smallest mean error over these fights' rounds, and that error."""
    candidates = grid() if candidates is None else candidates
    scored = [mean_absolute_error(errors(fights, candidate)) for candidate in candidates]
    best = int(np.argmin(scored))
    return candidates[best], scored[best]


def typical_shares(position_rounds: pl.DataFrame) -> dict[str, float]:
    """The share of an average UFC round spent in each state, from UFC's own seconds."""
    totals = position_rounds.filter(pl.col("side") == "a").select(
        [pl.col(f"{name}_s").cast(pl.Float64).sum() for name in STATES.values()]
    )
    whole = sum(totals.row(0))
    return {name: totals[f"{name}_s"][0] / whole for name in STATES.values()}


# The test a rule faces on fights it has never seen, written at 11:09 on 22 October 2026 before
# any of them was processed: its mean error at most this many seconds a round and state ...
GATE_ERROR_S = 15.0
# ... and its gain over guessing the average round above zero across the fights' resampling.
GATE_DRAWS = 2000
# Added at about 14:10 the same day, after 25 of them had poses and before any was scored:
# more fights than this left out (for any reason `video positions` gives) and no verdict.
GATE_MAX_LEFT_OUT = 5


def gate(
    compared: pl.DataFrame, shares: dict[str, float], *, seed: int = 0
) -> dict[str, float | bool]:
    """Whether the rule passes on these rounds: mean error at most `GATE_ERROR_S`, and its
    gain over the average round's split (in seconds a round and state) with a 95% interval
    above zero, resampling fights. Returns the error and its interval, the yardstick, the
    gain and its interval, and the verdict with which of its two parts held. A missing or NaN
    second raises."""
    columns = list(STATES.values())
    seconds = compared.select(
        [pl.col(f"{name}_error_s").cast(pl.Float64) for name in columns]
        + [pl.col(f"official_{name}_s").cast(pl.Float64) for name in columns]
    ).to_numpy()
    if not np.isfinite(seconds).all():
        raise ValueError("a round compared has a missing second; the gate needs every state")
    length = pl.sum_horizontal([pl.col(f"official_{name}_s") for name in columns])
    per_round = compared.select(
        "fight",
        rule=pl.mean_horizontal([pl.col(f"{name}_error_s").abs() for name in columns]),
        typical=pl.mean_horizontal(
            [(length * shares[name] - pl.col(f"official_{name}_s")).abs() for name in columns]
        ),
    )
    # Sorted, so that the same seed resamples the same fights whatever the rows' order.
    per_fight = (
        per_round.group_by("fight")
        .agg(rule=pl.col("rule").sum(), typical=pl.col("typical").sum(), rounds=pl.len())
        .sort("fight")
    )
    rule, typical = per_fight["rule"].to_numpy(), per_fight["typical"].to_numpy()
    rounds = per_fight["rounds"].to_numpy()
    picks = np.random.default_rng(seed).integers(0, len(rule), size=(GATE_DRAWS, len(rule)))
    drawn = rounds[picks].sum(axis=1)
    gains = (typical[picks].sum(axis=1) - rule[picks].sum(axis=1)) / drawn
    low, high = (float(q) for q in np.quantile(gains, [0.025, 0.975]))
    # Not part of the verdict: how far the error itself could move with other fights.
    error_low, error_high = (
        float(q) for q in np.quantile(rule[picks].sum(axis=1) / drawn, [0.025, 0.975])
    )
    error = float(rule.sum() / rounds.sum())
    gain = float((typical.sum() - rule.sum()) / rounds.sum())
    small, better = error <= GATE_ERROR_S, low > 0
    return {
        "fights": len(rule),
        "error_s": error,
        "error_low_s": error_low,
        "error_high_s": error_high,
        "typical_s": float(typical.sum() / rounds.sum()),
        "gain_s": gain,
        "gain_low_s": low,
        "gain_high_s": high,
        "small_error": small,
        "beats_average": better,
        "passes": small and better,
    }


def at_average_round(official: pl.DataFrame, shares: dict[str, float]) -> pl.DataFrame:
    """UFC's rounds with the average round's split for an estimate: a fight the rule could not
    read, counted as if the rule knew nothing of it, so that leaving it out cannot flatter."""
    length = pl.sum_horizontal([pl.col(f"official_{name}_s") for name in STATES.values()])
    return official.with_columns(
        **{
            f"{name}_error_s": length * shares[name] - pl.col(f"official_{name}_s")
            for name in STATES.values()
        }
    )


def typical_error(official: pl.DataFrame, shares: dict[str, float]) -> float:
    """The mean error of guessing every round splits like the average round: a yardstick."""
    columns = [pl.col(f"official_{name}_s") for name in STATES.values()]
    length = pl.sum_horizontal(columns)
    gaps = official.select(
        [
            (length * shares[name] - pl.col(f"official_{name}_s")).abs().alias(name)
            for name in STATES.values()
        ]
    )
    return float(gaps.to_numpy().mean())
