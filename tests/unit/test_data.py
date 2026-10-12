import hashlib
from datetime import date
from pathlib import Path

import httpx
import polars as pl
import pytest

from fightprob.data.build import build_tables
from fightprob.data.names import normalise_name, pair_key
from fightprob.data.odds import attach_prior, load_odds
from fightprob.data.sources import RawFile, fetch_raw, sha256_of
from fightprob.data.ufc_stats import load_fights, load_rounds

EVENTS = """EVENT,URL,DATE,LOCATION
UFC Test Night: Allen vs. Duncan,http://ufcstats.com/event-details/e1,"October 10, 2026","Las Vegas, Nevada, USA"
Noche UFC: Lopes vs. Silva,http://ufcstats.com/event-details/e2,"September 13, 2025","San Antonio, Texas, USA"
"""

# Trailing spaces, a renamed event listed under both names, and a no contest, as upstream.
RESULTS = """EVENT,BOUT,OUTCOME,WEIGHTCLASS,METHOD,ROUND,TIME,TIME FORMAT,REFEREE,DETAILS,URL
UFC Test Night: Allen vs. Duncan ,Brendan Allen vs. Chris Duncan,W/L,Middleweight Bout,Submission ,2,2:46,5 Rnd (5-5-5-5-5),Marc Goddard,Rear Naked Choke ,http://ufcstats.com/fight-details/aaa111
UFC Test Night: Allen vs. Duncan,José Aldo vs.  Rob Font,L/W,UFC Bantamweight Title Bout,Decision - Split,3,5:00,3 Rnd (5-5-5),Herb Dean,,http://ufcstats.com/fight-details/bbb222
UFC Test Night: Allen vs. Duncan,Old Timer vs. Other Guy,NC/NC,Open Weight Bout,Overturned,1,0:40,No Time Limit,John McCarthy,,http://ufcstats.com/fight-details/ccc333
Noche UFC: Lopes vs. Silva,Diego Lopes vs. Jean Silva,W/L,Featherweight Bout,KO/TKO,2,4:48,5 Rnd (5-5-5-5-5),Mike Beltran,,http://ufcstats.com/fight-details/ddd444
UFC Fight Night: Lopes vs. Silva,Diego Lopes vs. Jean Silva,W/L,Featherweight Bout,KO/TKO,2,4:48,5 Rnd (5-5-5-5-5),Mike Beltran,,http://ufcstats.com/fight-details/ddd444
"""

STATS_HEADER = (
    "EVENT,BOUT,ROUND,FIGHTER,KD,SIG.STR.,SIG.STR. %,TOTAL STR.,TD,TD %,SUB.ATT,REV.,CTRL,"
    "HEAD,BODY,LEG,DISTANCE,CLINCH,GROUND\n"
)
ALLEN = "UFC Test Night: Allen vs. Duncan,Brendan Allen vs. Chris Duncan"
STATS = (
    STATS_HEADER + f"{ALLEN},Round 1,Brendan Allen,0,15 of 22,68%,16 of 25,1 of 4,25%,0.0,0,1:31,"
    "11 of 18,3 of 3,1 of 1,5 of 12,10 of 10,0 of 0\n"
    # The stats page spells this name differently, so the side comes from row order.
     + f"{ALLEN},Round 1,Christian Leroy Duncan,1,9 of 30,30%,9 of 30,0 of 0,---,0.0,0,--,"
    "5 of 20,2 of 5,2 of 5,9 of 30,0 of 0,0 of 0\n"
    + f"{ALLEN},Round 2,Brendan Allen,0,4 of 6,66%,10 of 12,1 of 1,100%,1.0,0,2:10,"
    "4 of 6,0 of 0,0 of 0,1 of 3,0 of 0,3 of 3\n"
    + f"{ALLEN},Round 2,Christian Leroy Duncan,0,1 of 4,25%,1 of 4,0 of 0,---,0.0,1,0:05,"
    "1 of 4,0 of 0,0 of 0,1 of 4,0 of 0,0 of 0\n"
    + "UFC Test Night: Allen vs. Duncan,Old Timer vs. Other Guy,,,,,,,,,,,,,,,,,\n"
)

ODDS = """R_fighter,B_fighter,R_odds,B_odds,date,Winner
Rob Font,Jose Aldo,-150.0,130.0,2026-10-10,Red
Brendan Allen,Chris Duncan,,,2026-10-10,Red
"""


@pytest.fixture
def raw_dir(tmp_path: Path) -> Path:
    stats = tmp_path / "ufcstats"
    stats.mkdir()
    (stats / "ufc_event_details.csv").write_text(EVENTS)
    (stats / "ufc_fight_results.csv").write_text(RESULTS)
    (stats / "ufc_fight_stats.csv").write_text(STATS)
    (tmp_path / "odds").mkdir()
    (tmp_path / "odds" / "ufc-master.csv").write_text(ODDS)
    return tmp_path


def test_names_are_normalised_and_pair_keys_ignore_order() -> None:
    assert normalise_name("  José Aldo Jr. ") == "jose aldo jr"
    assert pair_key("Rob Font", "José Aldo") == pair_key("Jose Aldo", "Rob Font")


def test_fights_are_parsed_and_renamed_event_duplicates_dropped(raw_dir: Path) -> None:
    fights = load_fights(raw_dir / "ufcstats")
    assert fights["fight_id"].to_list() == ["ddd444", "aaa111", "bbb222", "ccc333"]
    allen = fights.row(by_predicate=pl.col("fight_id") == "aaa111", named=True)
    assert (allen["fighter_a"], allen["fighter_b"]) == ("Brendan Allen", "Chris Duncan")
    assert allen["event_date"] == date(2026, 10, 10)
    assert (allen["outcome"], allen["method_class"]) == ("a", "submission")
    assert (allen["end_round"], allen["end_time_s"], allen["scheduled_rounds"]) == (2, 166, 5)
    assert allen["modern_format"] and not allen["title_bout"]

    aldo = fights.row(by_predicate=pl.col("fight_id") == "bbb222", named=True)
    assert (aldo["outcome"], aldo["method_class"], aldo["title_bout"]) == ("b", "decision", True)
    assert aldo["fighter_b"] == "Rob Font"  # doubled space in the source is collapsed

    old = fights.row(by_predicate=pl.col("fight_id") == "ccc333", named=True)
    assert (old["outcome"], old["scheduled_rounds"], old["modern_format"]) == ("nc", None, False)


def test_rounds_parse_counts_clocks_and_sides(raw_dir: Path) -> None:
    fights = load_fights(raw_dir / "ufcstats")
    rounds = load_rounds(raw_dir / "ufcstats", fights)
    assert rounds.height == 4  # the empty stats row is dropped
    assert rounds["side"].to_list() == ["a", "b", "a", "b"]
    first_a, first_b, second_a, _ = rounds.iter_rows(named=True)
    assert (first_a["sig_landed"], first_a["sig_att"], first_a["ctrl_s"]) == (15, 22, 91)
    assert (first_a["td_landed"], first_a["td_att"], first_a["ground_att"]) == (1, 4, 0)
    assert (first_b["fighter"], first_b["kd"], first_b["ctrl_s"]) == (
        "Christian Leroy Duncan",
        1,
        None,
    )
    assert second_a["sub_att"] == 1


def test_odds_are_converted_to_vig_free_probabilities(raw_dir: Path) -> None:
    odds = load_odds(raw_dir / "odds")
    assert odds.height == 1  # the row without odds is dropped
    row = odds.row(0, named=True)
    raw_red, raw_blue = 150 / 250, 100 / 230
    assert row["p_red"] == pytest.approx(raw_red / (raw_red + raw_blue))
    assert row["overround"] == pytest.approx(raw_red + raw_blue - 1)


def test_prior_is_oriented_to_fighter_a(raw_dir: Path) -> None:
    fights = attach_prior(load_fights(raw_dir / "ufcstats"), load_odds(raw_dir / "odds"))
    priors = dict(zip(fights["fight_id"], fights["prior_a"], strict=True))
    raw_red, raw_blue = 150 / 250, 100 / 230
    # Rob Font is the red corner in the odds file but fighter B in the stats file.
    assert priors["bbb222"] == pytest.approx(1 - raw_red / (raw_red + raw_blue))
    assert priors["aaa111"] is None


def test_build_writes_tables_and_counts_checkpoints(raw_dir: Path, tmp_path: Path) -> None:
    summary = build_tables(raw_dir, tmp_path / "processed")
    assert summary["fights"] == 4
    assert summary["usable_fights"] == 3
    # Finishes in round 2 give one checkpoint each; the three-round decision gives two.
    assert summary["round_break_checkpoints"] == 4
    assert summary["usable_fights_with_odds"] == 1
    assert pl.read_parquet(tmp_path / "processed" / "rounds.parquet").height == 4


def test_fetch_verifies_hashes_and_skips_files_already_present(tmp_path: Path) -> None:
    body = b"EVENT,URL\n"
    wrong_hash = "0" * 64
    good = RawFile("src", "owner/repo", "abc123", "dir/file.csv", wrong_hash, "MIT")
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=body)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="does not match the pinned"):
        fetch_raw(tmp_path, (good,), client, log=lambda _: None)
    assert not good.local(tmp_path).exists()  # a file with the wrong hash is never written

    right_hash = hashlib.sha256(body).hexdigest()
    pinned = RawFile("src", "owner/repo", "abc123", "dir/file.csv", right_hash, "MIT")
    (path,) = fetch_raw(tmp_path, (pinned,), client, log=lambda _: None)
    assert path == tmp_path / "src" / "file.csv"
    assert sha256_of(path) == pinned.sha256
    assert calls[-1] == "https://raw.githubusercontent.com/owner/repo/abc123/dir/file.csv"

    calls.clear()
    fetch_raw(tmp_path, (pinned,), client, log=lambda _: None)
    assert calls == []  # already present with the right hash
