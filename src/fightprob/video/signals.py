"""Guard, hand speed, forward movement, stance and lean per fighter and round, from stored poses.

How a fighter stands and moves may show fatigue and pressure that the round statistics do not.
These signals are tested and not used by the model: 79 stored fights can show whether they carry
anything, not fit and test a model that uses them.

A look counts for a fighter when the fighter is identified in it, the look's state is "distance"
and every keypoint the signal uses is seen. The torso is the distance from the middle of the
shoulders to the middle of the hips in that look.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.video.identity import Identity
from fightprob.video.movement import CORNERS, by_round, steps
from fightprob.video.poses import (
    L_ANKLE,
    L_HIP,
    L_SHOULDER,
    L_WRIST,
    R_ANKLE,
    R_HIP,
    R_SHOULDER,
    R_WRIST,
    VISIBLE,
    Poses,
)
from fightprob.video.position import DISTANCE, frame_states, trunk_lean

SIGNALS = ("guard", "hand_speed", "forward", "stance", "lean")
MIN_LOOKS = 50  # a round with fewer counted looks for a fighter gives nulls for that fighter
PAIR_S = 0.15  # looks further apart than this are not compared for hand speed


def round_signals(poses: Poses, who: Identity) -> pl.DataFrame:
    """One row per round and corner: the five `SIGNALS` and `looks` (identified, at distance).

    - guard: share of counted looks with each wrist above its shoulder;
    - hand_speed: 90th percentile, over pairs of counted looks at most 0.15 s apart, of the
      faster wrist's displacement in torsos a second;
    - forward: net movement towards the other fighter on screen, in box heights a minute
      (`movement.by_round`, no camera correction);
    - stance: median distance between the ankles, in torsos;
    - lean: median of `position.trunk_lean`, in degrees.
    """
    at_distance = frame_states(poses) == DISTANCE
    lean_all = trunk_lean(poses)
    forward = by_round(poses, steps(poses, who))
    looks = np.arange(len(poses.video_s))
    step_s = np.diff(poses.video_s)
    rows = []
    for corner, person in zip(CORNERS, (who.red, who.blue), strict=True):
        base = (person >= 0) & at_distance
        me = np.clip(person, 0, None)
        xy = poses.keypoints[looks, me].astype(float)
        seen = poses.scores[looks, me] >= VISIBLE

        def all_seen(*points: int, base: NDArray[np.bool_] = base, seen: Any = seen) -> Any:
            return base & seen[:, list(points)].all(axis=1)

        with np.errstate(invalid="ignore", divide="ignore"):
            spine = (xy[:, L_SHOULDER] + xy[:, R_SHOULDER] - xy[:, L_HIP] - xy[:, R_HIP]) / 2
            torso = np.linalg.norm(spine, axis=1)
            trunk = all_seen(L_SHOULDER, R_SHOULDER, L_HIP, R_HIP) & (torso > 0)
            arms = all_seen(L_WRIST, R_WRIST, L_SHOULDER, R_SHOULDER)
            up = (xy[:, L_WRIST, 1] < xy[:, L_SHOULDER, 1]) & (
                xy[:, R_WRIST, 1] < xy[:, R_SHOULDER, 1]
            )
            hands = trunk & all_seen(L_WRIST, R_WRIST)
            feet = trunk & all_seen(L_ANKLE, R_ANKLE)
            width = np.linalg.norm(xy[:, L_ANKLE] - xy[:, R_ANKLE], axis=1) / torso
            moved = np.linalg.norm(np.diff(xy[:, [L_WRIST, R_WRIST]], axis=0), axis=2).max(axis=1)
            speed = moved / torso[1:] / step_s
        paired = hands[1:] & hands[:-1] & (step_s > 0) & (step_s <= PAIR_S)
        lean = lean_all[looks, me]
        upright = base & ~np.isnan(lean)
        for number in np.unique(poses.round):
            if number < 1:
                continue
            inside = poses.round == number

            def value(
                mask: Any,
                values: Any,
                reduce: Callable[[Any], Any],
                inside: NDArray[np.bool_] = inside,
            ) -> float | None:
                chosen = mask & inside
                return float(reduce(values[chosen])) if chosen.sum() >= MIN_LOOKS else None

            counted = int((base & inside).sum())
            pair = paired & inside[1:] & inside[:-1]
            pace = forward.filter((pl.col("round") == int(number)) & (pl.col("corner") == corner))
            net = float(pace["forward_per_min"][0]) if pace.height else float("nan")
            enough_hands = (hands & inside).sum() >= MIN_LOOKS and pair.any()
            rows.append(
                {
                    "round": int(number),
                    "corner": corner,
                    "guard": value(arms, up, np.mean),
                    "hand_speed": float(np.percentile(speed[pair], 90)) if enough_hands else None,
                    "forward": net if counted >= MIN_LOOKS and not np.isnan(net) else None,
                    "stance": value(feet, width, np.median),
                    "lean": value(upright, lean, np.median),
                    "looks": counted,
                }
            )
    schema = {"round": pl.Int32, "corner": pl.String, **dict.fromkeys(SIGNALS, pl.Float64)}
    return pl.DataFrame(rows, schema={**schema, "looks": pl.Int32})
