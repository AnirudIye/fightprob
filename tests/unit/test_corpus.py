from collections.abc import Iterator
from datetime import date
from pathlib import Path
from typing import Any

import polars as pl

from fightprob.corpus.listing import save_listings
from fightprob.corpus.manifest import (
    ParsedTitle,
    match_listings,
    parse_title,
    read_listings,
    select_corpus,
)
from fightprob.data.names import last_name, pair_key

Json = dict[str, Any]


def test_parse_title_handles_the_upload_styles_in_use() -> None:
    assert parse_title("Justin Gaethje vs Rafael Fiziev 2 | FULL FIGHT | UFC 324") == ParsedTitle(
        "Justin Gaethje", "Rafael Fiziev", 2
    )
    assert parse_title("Free Fight: Khabib Nurmagomedov vs Conor McGregor | UFC 229, 2018") == (
        ParsedTitle("Khabib Nurmagomedov", "Conor McGregor", None)
    )
    assert parse_title("#UFC289 Pelea Gratis: Oliveira vs. Chandler") == ParsedTitle(
        "Oliveira", "Chandler", None
    )


def test_parse_title_rejects_compilations_and_clips() -> None:
    assert parse_title("Petr Yan vs Merab Dvalishvili 3 | Full Fight Marathon") is None
    assert parse_title("Brendan Allen Octagon Interview | UFC Vegas 122") is None
    assert parse_title("Chuck Liddell vs Horn 2 #shorts") is None


def test_last_name_ignores_suffixes_and_accents() -> None:
    assert last_name("José Aldo Jr.") == "aldo"
    assert last_name("Raul Rosas Jr.") == "rosas"


def _fight(
    fight_id: str, a: str, b: str, day: date, method: str, end_round: int, end_s: int
) -> Json:
    return {
        "fight_id": fight_id,
        "event": "UFC Test",
        "event_date": day,
        "fighter_a": a,
        "fighter_b": b,
        "pair_key": pair_key(a, b),
        "outcome": "a",
        "modern_format": True,
        "method_class": method,
        "end_round": end_round,
        "end_time_s": end_s,
        "scheduled_rounds": 3,
    }


FIGHTS = pl.DataFrame(
    [
        _fight("first", "Justin Gaethje", "Rafael Fiziev", date(2023, 3, 18), "decision", 3, 300),
        _fight("second", "Justin Gaethje", "Rafael Fiziev", date(2025, 3, 8), "decision", 3, 300),
        _fight("ko", "Charles Oliveira", "Michael Chandler", date(2021, 5, 15), "ko_tko", 2, 19),
        _fight("market", "Brendan Allen", "Chris Duncan", date(2026, 10, 10), "submission", 2, 166),
    ]
)


def _video(video_id: str, title: str, duration: int, language: str = "en") -> Json:
    return {"id": video_id, "title": title, "duration": duration, "language": language}


def test_rematch_number_picks_the_right_meeting_and_ignores_the_event_tag() -> None:
    matched = match_listings(
        [_video("v1", "Justin Gaethje vs Rafael Fiziev 2 | FULL FIGHT | UFC 324", 1045)], FIGHTS
    )
    assert matched["fight_id"].to_list() == ["second"]
    assert matched["match"].to_list() == ["full_name"]


def test_ambiguous_rematch_without_a_number_is_dropped() -> None:
    matched = match_listings([_video("v1", "Gaethje vs Fiziev | FULL FIGHT", 1100)], FIGHTS)
    assert matched.height == 0


def test_last_name_match_prefers_the_english_upload() -> None:
    listings = [
        _video("es1", "#UFC289 Pelea Gratis: Oliveira vs Chandler", 501, "es"),
        _video("en1", "Charles Oliveira vs Michael Chandler | FULL FIGHT", 480),
    ]
    matched = match_listings(listings, FIGHTS)
    assert matched.select("fight_id", "video_id", "match").to_dicts() == [
        {"fight_id": "ko", "video_id": "en1", "match": "full_name"}
    ]
    spanish_only = match_listings(listings[:1], FIGHTS)
    assert spanish_only.select("video_id", "match").to_dicts() == [
        {"video_id": "es1", "match": "last_name"}
    ]


def test_clip_shorter_than_the_fight_is_not_a_full_fight() -> None:
    # The first Gaethje-Fiziev fight lasted 15 minutes; a 5-minute upload cannot be it.
    listings = [_video("v1", "Justin Gaethje vs Rafael Fiziev 1 | FULL FIGHT", 300)]
    assert match_listings(listings, FIGHTS).height == 0


def test_selection_keeps_market_era_fights_and_takes_decisions_first() -> None:
    listings = [
        _video("a", "Justin Gaethje vs Rafael Fiziev 1 | FULL FIGHT", 1100),
        _video("b", "Justin Gaethje vs Rafael Fiziev 2 | FULL FIGHT", 1100),
        _video("c", "Charles Oliveira vs Michael Chandler | FULL FIGHT", 480),
        _video("d", "Brendan Allen vs Chris Duncan | FULL FIGHT", 700),
    ]
    matched = match_listings(listings, FIGHTS)
    chosen = select_corpus(matched, FIGHTS, target=3)
    assert dict(zip(chosen["fight_id"], chosen["tier"], strict=True)) == {
        "market": "backtest",
        "second": "train",  # the more recent of the two older decisions
        "ko": "train",
    }


def test_listings_are_merged_and_round_trip(tmp_path: Path) -> None:
    def lister(url: str) -> Iterator[Json]:
        yield {"id": "v1", "title": "A vs B | FULL FIGHT", "duration": 600}
        if "second" in url:
            yield {"id": "v2", "title": "C vs D | FULL FIGHT", "duration": 700}

    path = tmp_path / "listings.jsonl"
    searches = (("en", "https://example.test/first"), ("es", "https://example.test/second"))
    assert save_listings(path, searches, lister, log=lambda _: None) == 2
    rows = read_listings(path)
    assert [(r["id"], r["language"]) for r in rows] == [("v1", "en"), ("v2", "es")]
