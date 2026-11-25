import pickle
import time
from datetime import date
from pathlib import Path

import pytest

from fightprob.models.logistic import EvidenceModel
from fightprob.models.winner import WinnerModels
from fightprob.paper import cli


def test_each_model_has_its_own_folder() -> None:
    base = Path("data/paper/2026-10-17-event-1332")
    assert cli.run_folder(base, "current") == base
    assert cli.run_folder(base, "other") == Path("data/paper/2026-10-17-event-1332-other")
    # The shorter finish-risk model became the current one's own setting (100 rounds).
    assert cli.MODELS == {"current": {}}


def test_a_model_kept_by_older_code_is_refused_and_a_current_one_loads(tmp_path: Path) -> None:
    cache = tmp_path / "models.pkl"
    old = WinnerModels(None, None, None, None, "a logistic regression")  # type: ignore[arg-type]
    cache.write_bytes(pickle.dumps(old))
    with pytest.raises(SystemExit, match="older version"):
        cli.frozen_models(tmp_path, date(2026, 1, 1), cache)
    cache.write_bytes(b"not a pickle")
    with pytest.raises(SystemExit, match="older version"):
        cli.frozen_models(tmp_path, date(2026, 1, 1), cache)
    kept = WinnerModels(None, None, None, None, object.__new__(EvidenceModel))  # type: ignore[arg-type]
    cache.write_bytes(pickle.dumps(kept))
    assert isinstance(cli.frozen_models(tmp_path, date(2026, 1, 1), cache).logistic, EvidenceModel)


def test_traders_at_the_same_moment_share_a_read(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[tuple[object, ...]] = []

    def read(*args: object) -> int:
        calls.append(args)
        return len(calls)

    clock = iter([0.0, 0.5, 2.0, 2.1])
    monkeypatch.setattr(time, "monotonic", lambda: next(clock))
    once = cli.shared(read, seconds=1.5)
    assert once(["A", "B"], 1) == 1
    assert once(["A", "B"], 1) == 1  # half a second later: the same answer
    assert once(["A", "B"], 1) == 2  # two seconds later: read again
    assert once("other") == 3
    assert len(calls) == 3


def test_the_winner_rule_is_off_unless_asked_for() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    cli.add_commands(parser.add_subparsers())
    for command in (["paper", "live"], ["paper", "rehearse", "--event", "1344"]):
        args = parser.parse_args(command)
        assert args.winner is False and args.winner_budget == 1000.0
        asked = parser.parse_args([*command, "--winner", "--winner-budget", "500"])
        assert asked.winner and asked.winner_budget == 500.0
