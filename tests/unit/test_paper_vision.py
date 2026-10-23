from fightprob.paper.vision import (
    LATE_GROUND_S,
    TOLERANCE_S,
    check,
    feed_seconds,
)


def test_the_feeds_seconds_in_each_state_are_read_for_one_round() -> None:
    page = {
        "RoundStats": [
            {"FighterId": 1, "Rounds": [
                {"RoundNumber": 1, "DistanceTime": "3:10", "ClinchTime": "0:50",
                 "GroundTime": "1:00"},
                {"RoundNumber": 2, "DistanceTime": "2:00"},
            ]},
        ]
    }  # fmt: skip
    assert feed_seconds(page, 1) == {"distance_s": 190.0, "clinch_s": 50.0, "ground_s": 60.0}
    assert feed_seconds(page, 2) is None  # the round's other times are not posted yet
    assert feed_seconds(page, 3) is None and feed_seconds({}, 1) is None


def test_the_check_needs_the_video_to_agree_and_the_round_not_to_end_on_the_ground() -> None:
    feed = {"distance_s": 180.0, "clinch_s": 60.0, "ground_s": 60.0}

    def seen(clinch: float, ground: float, late: float | None = 0.0) -> dict[str, float | None]:
        return {"clinch_s": clinch, "ground_s": ground, "late_ground_s": late}

    edge = check(feed, seen(60.0 + TOLERANCE_S, 60.0 - TOLERANCE_S))
    assert edge["allows"] and edge["why"] == "video agrees"  # the tolerance is inclusive
    over = check(feed, seen(60.0, 60.0 + TOLERANCE_S + 1))
    assert not over["allows"] and over["ground_gap_s"] == TOLERANCE_S + 1
    down = check(feed, seen(60.0, 60.0, LATE_GROUND_S))
    assert not down["allows"] and down["why"] == "round ended on the ground"
    unseen = check(feed, seen(60.0, 60.0, None))  # nothing seen in the last minute
    assert unseen["allows"]
    assert check(None, seen(60.0, 60.0))["why"] == "no feed seconds"
    assert check(feed, None)["why"] == "no video"


def test_feed_times_still_at_zero_are_not_posted_yet() -> None:
    zero = {"DistanceTime": "0:00", "ClinchTime": "0:00", "GroundTime": "0:00"}
    page = {"RoundStats": [{"Rounds": [{"RoundNumber": 1, **zero}]}]}
    assert feed_seconds(page, 1) is None
