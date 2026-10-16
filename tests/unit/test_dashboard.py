import json
from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from fightprob.eval.dashboard import calibration, price_paths, render, scores, video_rounds

BELL = datetime(2026, 10, 11, 2, 0, tzinfo=UTC)


def test_prices_are_volume_weighted_in_steps_from_the_first_bell() -> None:
    prints = pl.DataFrame(
        {
            "fight_id": ["f1"] * 4,
            "ts": [BELL - timedelta(hours=2), BELL + timedelta(seconds=3),
                   BELL + timedelta(seconds=10), BELL + timedelta(seconds=20)],
            "price_a_e4": [9000, 6000, 7000, 8000],
            "size_e2": [100, 100, 300, 100],
        }
    )  # fmt: skip
    windows = pl.DataFrame(
        {
            "fight_id": ["f1"],
            "bell_ts": [BELL],
            "from_ts": [BELL - timedelta(minutes=30)],
            "to_ts": [BELL + timedelta(minutes=20)],
        }
    )
    path = price_paths(prints, windows)
    assert path["offset_s"].to_list() == [0, 15]  # the trade two hours before is outside
    assert path["price"].to_list() == pytest.approx([(0.6 + 3 * 0.7) / 4, 0.8])


def _timed() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "fight_id": ["f1", "f1", "f2", "f3"],
            "after_round": [1, 2, 1, 1],
            "a_won": [True, True, True, False],
            "p_model": [0.8, 0.2, 0.5, 0.35],
            "p_venue": [0.7, None, 0.6, 0.4],
        }
    )


def test_calibration_turns_each_probability_towards_its_favourite() -> None:
    rows = calibration(_timed(), "p_model", [0.5, 0.75, 1.0])
    low, high = rows
    assert (low["count"], low["observed"]) == (1, 1.0)  # 0.35 on A is 0.65 on B, who won
    assert (high["count"], high["observed"]) == (2, 0.5)  # 0.8 won; 0.2 on A (0.8 on B) lost
    assert high["predicted"] == pytest.approx(0.8)  # the coin flip at 0.5 is left out


def test_scores_use_only_checkpoints_priced_by_every_source() -> None:
    model, venue = scores(_timed(), {"Model": "p_model", "Venue": "p_venue"})
    assert model["checkpoints"] == venue["checkpoints"] == 3
    assert model["fights"] == 3


def test_the_payload_is_written_into_the_page_safely(tmp_path) -> None:  # type: ignore[no-untyped-def]
    template = tmp_path / "page.html"
    template.write_text("<script>const DATA = /*__DATA__*/null;</script>")
    page = render({"note": "</script><b>", "missing": float("nan")}, template)
    assert "</script><b>" not in page
    data = json.loads(page.split("= ", 1)[1].rsplit(";", 1)[0].replace("<\\/", "</"))
    assert data == {"note": "</script><b>", "missing": None}


def test_video_figures_are_turned_from_corners_to_fighters() -> None:
    moves = pl.DataFrame(
        {
            "fight": ["vid1"], "part": ["score"], "round": [1],
            "red_top_s": [12.0], "blue_top_s": [3.0], "red_control_s": [40.0],
            "blue_control_s": [0.0], "red_forward": [1.5], "blue_forward": [-0.5],
        }
    )  # fmt: skip
    split = pl.DataFrame({"video_id": ["vid1"], "fight_id": ["f1"], "part": ["score"]})
    live = pl.DataFrame({"fight_id": ["f1"], "a_is_red": [False]})  # fighter A was in blue
    (row,) = video_rounds(moves, split, live)["f1"]
    assert (row["top_s_a"], row["top_s_b"]) == (3.0, 12.0)
    assert (row["forward_a"], row["control_s_b"]) == (-0.5, 40.0)
