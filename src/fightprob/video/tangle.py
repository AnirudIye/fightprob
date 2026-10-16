"""Two fighters tangled together, told apart, and which of them is on top.

In the clinch and on the ground the person detector of the first pass sees one box for
both fighters, so nothing could say who was where. A one-stage pose model (RTMO) finds
people from their keypoints without boxing them first, and where two bodies overlap it
often finds both. It is slower, so it runs only on the looks where the first pass saw one
fighter-sized person in the clinch or on the ground.

Each skeleton it finds is named by the colours that tell the fighters apart elsewhere in
the fight (`identity`): the shorts, and the tape on the gloves. On the ground, the named
fighter whose hips are higher in the picture is taken to be on top.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fightprob.video.identity import SHORTS, WRISTS, Identity
from fightprob.video.models import MODELS
from fightprob.video.poses import KEYPOINTS, L_HIP, R_HIP, SPOTS, VISIBLE, Poses, spot_colours
from fightprob.video.position import CLINCH, GROUND, Thresholds, fighter_sized, frame_states

PEOPLE = 4  # skeletons kept per look
MIN_SCORE = 0.2  # a skeleton the model scores lower is not kept
SAME_PERSON = 0.15  # two skeletons whose joints lie this close (in box sizes) are one person
CLEAR_TOP = 0.05  # hips must differ by this share of the frame's height to say who is on top


@dataclass(frozen=True)
class Tangles:
    """The skeletons found on the tangled looks, best first. Missing ones are NaN."""

    look: NDArray[np.intp]  # (k,) indices into the poses
    boxes: NDArray[np.float32]  # (k, people, 4)
    keypoints: NDArray[np.float32]  # (k, people, 17, 2)
    scores: NDArray[np.float32]  # (k, people, 17)
    spots: NDArray[np.float32]  # (k, people, spots, 3), BGR

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **{name: getattr(self, name) for name in self.__annotations__})

    @classmethod
    def load(cls, path: Path) -> Tangles:
        with np.load(path) as stored:
            return cls(**{name: stored[name] for name in cls.__annotations__})


def tangled_looks(poses: Poses, thresholds: Thresholds | None = None) -> NDArray[np.intp]:
    """Looks with one fighter-sized person, read as clinch or ground by the first pass."""
    chosen = thresholds or Thresholds()
    alone = fighter_sized(poses, chosen).sum(axis=1) == 1
    states = frame_states(poses, chosen)
    return np.flatnonzero(alone & np.isin(states, (CLINCH, GROUND)))


def distinct(keypoints: NDArray[np.float32], scores: NDArray[np.float32]) -> list[int]:
    """Indices of skeletons that are not near copies of a better one (the input is best first)."""
    kept: list[int] = []
    for index in range(len(keypoints)):
        seen = scores[index] > VISIBLE
        size = np.ptp(keypoints[index][seen], axis=0).max() if seen.sum() >= 2 else 0.0
        copy = False
        for other in kept:
            both = seen & (scores[other] > VISIBLE)
            if both.sum() < 4 or size <= 0:
                continue
            gap = np.linalg.norm(keypoints[index][both] - keypoints[other][both], axis=1)
            copy = copy or bool(np.median(gap) < SAME_PERSON * size)
        if not copy:
            kept.append(index)
    return kept


def load_rtmo(models_dir: Path, device: str = "mps") -> Callable[[NDArray[Any]], Any]:
    """RTMO on the fastest device it runs on: frame -> (boxes, keypoints, scores), best first."""
    import onnxruntime as ort
    from rtmlib import RTMO

    ort.set_default_logger_severity(3)
    model = MODELS["rtmo_m_body"]
    for candidate in dict.fromkeys((device, "cpu")):
        try:
            rtmo = RTMO(
                str(model.local(models_dir)),
                model_input_size=model.input_size,
                backend="onnxruntime",
                device=candidate,
            )
            rtmo.inference(rtmo.preprocess(np.zeros((480, 640, 3), np.uint8))[0])
            break
        except Exception:  # noqa: BLE001 - any failure here means "try the next device"
            if candidate == "cpu":
                raise

    def find(frame: NDArray[Any]) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
        image, ratio = rtmo.preprocess(frame)
        dets, poses = (output[0] for output in rtmo.inference(image))
        order = np.argsort(-dets[:, 4])
        order = order[dets[order, 4] >= MIN_SCORE]
        return dets[order, :4] / ratio, poses[order, :, :2] / ratio, poses[order, :, 2]

    return find


class Separator:
    """Collects RTMO's people on the tangled looks as the video goes past (see `camera.track`)."""

    def __init__(self, find: Callable[[NDArray[Any]], Any], looks: NDArray[np.intp]) -> None:
        self.find = find
        self.wanted = {int(look): row for row, look in enumerate(looks)}
        count = len(looks)
        self.tangles = Tangles(
            look=np.asarray(looks, np.intp),
            boxes=np.full((count, PEOPLE, 4), np.nan, np.float32),
            keypoints=np.full((count, PEOPLE, KEYPOINTS, 2), np.nan, np.float32),
            scores=np.full((count, PEOPLE, KEYPOINTS), np.nan, np.float32),
            spots=np.full((count, PEOPLE, len(SPOTS), 3), np.nan, np.float32),
        )

    def __call__(self, look: int, frame: NDArray[Any]) -> None:
        row = self.wanted.get(look)
        if row is None:
            return
        boxes, points, confidence = self.find(frame)
        for slot, person in enumerate(distinct(points, confidence)[:PEOPLE]):
            self.tangles.boxes[row, slot] = boxes[person]
            self.tangles.keypoints[row, slot] = points[person]
            self.tangles.scores[row, slot] = confidence[person]
            self.tangles.spots[row, slot] = spot_colours(
                frame, points[person], confidence[person], boxes[person]
            )


@dataclass(frozen=True)
class Corners:
    """What each corner's fighter looks like over the fight, from the looks where both were
    apart and named: the median shorts colour (BGR at the pelvis and thighs) and how red the
    wrists are."""

    red_shorts: NDArray[np.float64]  # (9,)
    blue_shorts: NDArray[np.float64]
    red_tape: float
    blue_tape: float


def _quiet_nanmedian(values: NDArray[Any], axis: int) -> NDArray[np.float64]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        median: NDArray[np.float64] = np.nanmedian(values.astype(float), axis=axis)
    return median


def corners(poses: Poses, who: Identity) -> Corners | None:
    named = np.flatnonzero((who.red >= 0) & (who.blue >= 0))
    if len(named) == 0:
        return None
    looks = {}
    for corner, people in (("red", who.red), ("blue", who.blue)):
        spots = poses.spots[named, people[named]]
        wrists = spots[:, list(WRISTS)]
        looks[corner] = (
            _quiet_nanmedian(spots[:, list(SHORTS)].reshape(len(named), -1), axis=0),
            float(_quiet_nanmedian((wrists[..., 2] - wrists[..., 0]).reshape(-1), axis=0)),
        )
    return Corners(looks["red"][0], looks["blue"][0], looks["red"][1], looks["blue"][1])


def _shorts_gap(spots: NDArray[np.float32], shorts: NDArray[np.float64]) -> float:
    """Mean distance between a skeleton's shorts spots and a corner's, over spots both have."""
    mine = spots[list(SHORTS)].reshape(-1).astype(float)
    both = ~np.isnan(mine) & ~np.isnan(shorts)
    if both.sum() < 3:
        return float("nan")
    return float(np.abs(mine[both] - shorts[both]).mean())


def _tape(spots: NDArray[np.float32]) -> float:
    wrists = spots[list(WRISTS)].astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return float(np.nanmean(wrists[:, 2] - wrists[:, 0]))


@dataclass(frozen=True)
class Named:
    """Per tangled look, which kept skeleton is each corner's fighter (-1 if not found), and
    whether the shorts and the tape put the two the same way round (NaN where either is
    silent)."""

    red: NDArray[np.intp]
    blue: NDArray[np.intp]
    cues_agree: NDArray[np.float64]


TAPE_MARGIN = 20.0  # red minus blue at the wrists must differ by this much to name by tape
NAMINGS = ("shorts", "tape", "both")


def name(tangles: Tangles, looks: Corners, by: str = "tape") -> Named:
    """Name the two best distinct skeletons of each tangled look.

    By shorts: the way round with the smaller total shorts distance; a lone skeleton is
    named only if its shorts are clearly nearer one corner (half the distance to the other
    or less). By tape: the skeleton with the redder wrists is the corner whose tape is
    redder over the fight, if the two differ by `TAPE_MARGIN`. By both: only where the two
    cues agree. Tape is the default: on the 15 fights that chose the position thresholds
    (27 rounds with 20 s or more of ground control), the fighter it put on top was UFC's
    controller in 89% of rounds, against 74% by shorts.
    """
    if by not in NAMINGS:
        raise ValueError(f"by must be one of {NAMINGS}")
    count = len(tangles.look)
    red, blue = np.full(count, -1, np.intp), np.full(count, -1, np.intp)
    agrees = np.full(count, np.nan)
    for row in range(count):
        present = [slot for slot in range(PEOPLE) if not np.isnan(tangles.boxes[row, slot, 0])]
        pair = present[:2]
        gaps = {
            slot: (
                _shorts_gap(tangles.spots[row, slot], looks.red_shorts),
                _shorts_gap(tangles.spots[row, slot], looks.blue_shorts),
            )
            for slot in pair
        }
        usable = [
            slot for slot, (to_red, to_blue) in gaps.items() if not np.isnan(to_red + to_blue)
        ]
        by_shorts: tuple[int, int] | None = None
        if len(usable) == 2:
            first, second = usable
            straight = gaps[first][0] + gaps[second][1]
            crossed = gaps[first][1] + gaps[second][0]
            by_shorts = (first, second) if straight <= crossed else (second, first)
        by_tape: tuple[int, int] | None = None
        if len(pair) == 2:
            first, second = pair
            difference = _tape(tangles.spots[row, first]) - _tape(tangles.spots[row, second])
            if abs(difference) >= TAPE_MARGIN:  # False for NaN
                first_red = (difference > 0) == (looks.red_tape > looks.blue_tape)
                by_tape = (first, second) if first_red else (second, first)
        if by_shorts is not None and by_tape is not None:
            agrees[row] = float(by_shorts == by_tape)
        chosen = {
            "shorts": by_shorts,
            "tape": by_tape,
            "both": by_shorts if by_shorts == by_tape else None,
        }[by]
        if chosen is not None:
            red[row], blue[row] = chosen
        elif by == "shorts" and len(usable) == 1:
            (slot,) = usable
            to_red, to_blue = gaps[slot]
            if to_red <= 0.5 * to_blue:
                red[row] = slot
            elif to_blue <= 0.5 * to_red:
                blue[row] = slot
    return Named(red, blue, agrees)


def on_top(
    tangles: Tangles, named: Named, ground: NDArray[np.bool_], height: int
) -> NDArray[np.float64]:
    """Per tangled look: 1 if red is on top, 0 if blue, NaN if it cannot be said.

    Only looks on the `ground` with both fighters named count. The one whose hips are
    higher in the picture is on top, if the difference is at least `CLEAR_TOP` of the
    frame's `height`.
    """
    top = np.full(len(tangles.look), np.nan)
    for row in np.flatnonzero(ground & (named.red >= 0) & (named.blue >= 0)):
        heights = []
        for slot in (named.red[row], named.blue[row]):
            hips = tangles.keypoints[row, slot, [L_HIP, R_HIP]]
            seen = tangles.scores[row, slot, [L_HIP, R_HIP]] > VISIBLE
            heights.append(float(hips[seen, 1].mean()) if seen.any() else float("nan"))
        red_y, blue_y = heights
        if not np.isnan(red_y - blue_y) and abs(red_y - blue_y) >= CLEAR_TOP * height:
            top[row] = float(red_y < blue_y)
    return top
