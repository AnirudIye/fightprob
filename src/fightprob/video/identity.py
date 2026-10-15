"""Which fighter is which, from the stored poses.

The colour of one spot in one frame cannot say: the spot lands on skin as often as on
cloth, and both fighters may wear dark shorts. Two things can.

While both fighters are in view, each can be followed from frame to frame by where its
box is. Over the few seconds such a tracklet lasts, the median colour of the shorts is
steady, and two fighters whose kits differ at all fall into two groups. And the tape on
the gloves is red on one corner's fighter and blue on the other's, so the redder wrists
belong to the red corner.

The cues are independent: one looks at the hips and thighs, the other at the wrists. So
the share of frames in which they put the two fighters in the same order measures them
both, with nothing labelled by hand.

Whether the redder wrists really are the red corner is checked against the stances on
record: an orthodox fighter stands with the left foot forward and a southpaw with the
right, so where one of each is on record, the feet say which named fighter is which.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from fightprob.video.poses import L_ANKLE, L_HIP, R_ANKLE, R_HIP, SPOTS, VISIBLE, Poses
from fightprob.video.position import Thresholds, fighter_sized

_NAMES = list(SPOTS)
SHORTS = tuple(_NAMES.index(name) for name in ("pelvis", "left_thigh", "right_thigh"))
WRISTS = tuple(_NAMES.index(name) for name in ("left_wrist", "right_wrist"))


@dataclass(frozen=True)
class Tracklet:
    """A run of frames through which the same two fighters were followed."""

    frames: NDArray[np.intp]  # indices into the poses
    people: NDArray[np.intp]  # (frames, 2): the stored person that is each of the two fighters


def tracklets(
    poses: Poses, sized: NDArray[np.bool_], *, max_gap_s: float = 0.35, min_frames: int = 10
) -> list[Tracklet]:
    """Follow the two fighters through every run of frames that shows exactly two.

    From one frame to the next each fighter is the box nearest to where it was. The run
    ends at a gap in time, at a new round, when the boxes jump (a change of camera), or
    when the two ways of pairing the boxes are too alike to choose between.
    """
    boxes = poses.boxes.astype(float)
    centres = np.stack(
        [(boxes[..., 0] + boxes[..., 2]) / 2, (boxes[..., 1] + boxes[..., 3]) / 2], axis=-1
    )
    sizes = np.sqrt((boxes[..., 2] - boxes[..., 0]) * (boxes[..., 3] - boxes[..., 1]))
    found: list[Tracklet] = []
    run: list[tuple[int, int, int]] = []

    def close() -> None:
        if len(run) >= min_frames:
            rows = np.array(run)
            found.append(Tracklet(rows[:, 0], rows[:, 1:]))
        run.clear()

    for frame in np.flatnonzero(sized.sum(axis=1) == 2):
        pair = np.flatnonzero(sized[frame])[:2]
        if run:
            before, earlier = run[-1][0], np.array(run[-1][1:])
            keep = np.linalg.norm(centres[frame, pair] - centres[before, earlier], axis=1).sum()
            swap = np.linalg.norm(
                centres[frame, pair[::-1]] - centres[before, earlier], axis=1
            ).sum()
            scale = sizes[frame, pair].mean()
            follows = (
                poses.video_s[frame] - poses.video_s[before] <= max_gap_s
                and poses.round[frame] == poses.round[before]
                and min(keep, swap) < 0.5 * scale
                and abs(keep - swap) > 0.25 * scale
            )
            if follows:
                pair = pair if keep <= swap else pair[::-1]
            else:
                close()
        run.append((int(frame), int(pair[0]), int(pair[1])))
    close()
    return found


def colours(poses: Poses, track: Tracklet, spots: Sequence[int]) -> NDArray[np.float64]:
    """Median colour of some spots on each of a tracklet's two fighters: (2, 3 x spots)."""
    seen = poses.spots[track.frames[:, None], track.people][:, :, list(spots)]
    with warnings.catch_warnings():  # a spot never seen in the tracklet stays NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        median: NDArray[np.float64] = np.nanmedian(
            seen.reshape(len(track.frames), 2, -1).astype(float), axis=0
        )
    return median


def orient(
    pairs: NDArray[np.float64], weights: NDArray[np.float64], rounds: int = 20
) -> tuple[NDArray[np.bool_], NDArray[np.float64]]:
    """Put the two fighters of every tracklet in the same order, by colour.

    `pairs` holds one colour signature for each of the two fighters of each tracklet,
    in the order the tracklet met them: shape (tracklets, 2, values). Two centres are
    fitted, with the two fighters of a tracklet always on different ones. Returns which
    tracklets to swap, and how clear each choice is: 0 when both orders fit alike and
    near 1 when only one fits. A tracklet with a signature missing is left as it is.
    """
    usable = ~np.isnan(pairs).any(axis=(1, 2))
    flip = np.zeros(len(pairs), bool)
    margin = np.zeros(len(pairs))
    if not usable.any():
        return flip, margin
    seen, heavy = pairs[usable], weights[usable]
    centres = seen[int(np.argmax(heavy))].copy()
    for _ in range(rounds):
        keep = np.linalg.norm(seen - centres, axis=2).sum(axis=1)
        swap = np.linalg.norm(seen[:, ::-1] - centres, axis=2).sum(axis=1)
        arranged = np.where((swap < keep)[:, None, None], seen[:, ::-1], seen)
        centres = np.average(arranged, axis=0, weights=heavy)
    flip[usable] = swap < keep
    margin[usable] = np.abs(keep - swap) / np.maximum(keep + swap, 1e-9)
    return flip, margin


def redness(wrists: NDArray[np.float64]) -> NDArray[np.float64]:
    """Red minus blue over the wrist spots of each fighter of each tracklet: (tracklets, 2).

    `wrists` are the colours of the wrist spots, stored blue first.
    """
    by_spot = wrists.reshape(*wrists.shape[:2], -1, 3)
    with warnings.catch_warnings():  # neither wrist seen: NaN
        warnings.simplefilter("ignore", RuntimeWarning)
        red: NDArray[np.float64] = np.nanmean(by_spot[..., 2] - by_spot[..., 0], axis=2)
    return red


@dataclass(frozen=True)
class Identity:
    """Who is who in each frame, and how far the two cues bear each other out."""

    red: NDArray[np.intp]  # per frame, the stored person in the red corner; -1 if not known
    blue: NDArray[np.intp]
    followed: float  # share of the frames with two fighters that lie in a tracklet
    agreement: float  # share of followed frames where shorts and tape give the same order
    apart: float  # how clear the order by shorts is on average: 0 alike, near 1 distinct


def identify(poses: Poses, thresholds: Thresholds | None = None) -> Identity:
    """Tell the two fighters apart in every frame where both could be followed.

    The order within each tracklet comes from the shorts, or from the tape where the
    shorts were not seen. Which group is the red corner comes from the tape, over the
    whole fight.
    """
    sized = fighter_sized(poses, thresholds or Thresholds())
    tracks = tracklets(poses, sized)
    red = np.full(len(poses.video_s), -1, np.intp)
    blue = red.copy()
    pairs = int((sized.sum(axis=1) == 2).sum())
    if not tracks:
        return Identity(red, blue, 0.0, float("nan"), 0.0)
    weights = np.array([len(track.frames) for track in tracks], float)
    flip, margin = orient(np.array([colours(poses, track, SHORTS) for track in tracks]), weights)
    tape = redness(np.array([colours(poses, track, WRISTS) for track in tracks]))
    lead = tape[:, 0] - tape[:, 1]  # above zero: the first fighter met has the redder wrists
    taped = ~np.isnan(lead)
    by_shorts = margin > 0
    flip = np.where(by_shorts, flip, False)
    # With the shorts' order applied, is the first group the red corner? Every taped
    # tracklet votes with its frames.
    ordered = np.where(flip, -lead, lead)
    judged = taped & by_shorts
    first_is_red = bool((weights[judged] * np.sign(ordered[judged])).sum() >= 0)
    agrees = (ordered > 0) == first_is_red
    agreement = (
        float(weights[judged & agrees].sum() / weights[judged].sum())
        if judged.any()
        else float("nan")
    )
    for track, swapped, shorts_seen, wrists_seen, ahead in zip(
        tracks, flip, by_shorts, taped, lead, strict=True
    ):
        if shorts_seen:
            first = track.people[:, 1] if swapped else track.people[:, 0]
            first_red = first_is_red
        elif wrists_seen:
            first, first_red = track.people[:, 0], bool(ahead > 0)
        else:
            continue
        other = np.where(first == track.people[:, 0], track.people[:, 1], track.people[:, 0])
        red[track.frames] = first if first_red else other
        blue[track.frames] = other if first_red else first
    return Identity(
        red=red,
        blue=blue,
        followed=float(weights.sum() / max(pairs, 1)),
        agreement=agreement,
        apart=float(np.average(margin[by_shorts], weights=weights[by_shorts]))
        if by_shorts.any()
        else 0.0,
    )


def left_foot_forward(
    poses: Poses, who: Identity, *, min_step: float = 0.15
) -> tuple[float, float]:
    """Share of frames in which each corner's fighter has the left foot forward: (red, blue).

    Forward is towards the other fighter. Only frames where both fighters are named and
    this one's hips and ankles are seen count, and only when the ankles are further apart
    along that line than `min_step` of the height from hip to ankle. NaN if none count.
    """
    both = np.flatnonzero((who.red >= 0) & (who.blue >= 0))
    shares = []
    for me, them in ((who.red, who.blue), (who.blue, who.red)):
        points = poses.keypoints[both, me[both]].astype(float)
        seen = (poses.scores[both, me[both]][:, [L_HIP, R_HIP, L_ANKLE, R_ANKLE]] > VISIBLE).all(1)
        other = poses.boxes[both, them[both]].astype(float)
        hips_x = (points[:, L_HIP, 0] + points[:, R_HIP, 0]) / 2
        towards = np.sign((other[:, 0] + other[:, 2]) / 2 - hips_x)
        left_ahead = (points[:, L_ANKLE, 0] - points[:, R_ANKLE, 0]) * towards
        leg = np.abs(points[:, L_ANKLE, 1] - points[:, L_HIP, 1]) + 1.0
        clear = seen & (np.abs(left_ahead) > min_step * leg)
        shares.append(float((left_ahead[clear] > 0).mean()) if clear.any() else float("nan"))
    return shares[0], shares[1]


ORTHODOX, SOUTHPAW = "Orthodox", "Southpaw"


def stance_check(
    red_left: float,
    blue_left: float,
    red_stance: str | None,
    blue_stance: str | None,
    *,
    margin: float = 0.3,
) -> str:
    """Do the feet put the red corner where the stances on record say it is?

    Only a fight with one orthodox and one southpaw on record can say. "unclear" when the
    two fighters' shares of left-foot-forward frames are within `margin` of each other,
    as when one of them fought in the other stance that night.
    """
    if {red_stance, blue_stance} != {ORTHODOX, SOUTHPAW}:
        return "n/a"
    if not abs(red_left - blue_left) >= margin:  # also when either is NaN
        return "unclear"
    return "agrees" if (red_left > blue_left) == (red_stance == ORTHODOX) else "DISAGREES"
