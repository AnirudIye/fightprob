import time
from pathlib import Path

import pytest

from fightprob.paper import cli


def test_each_model_has_its_own_folder() -> None:
    base = Path("data/paper/2026-10-17-event-1332")
    assert cli.run_folder(base, "current") == base
    assert cli.run_folder(base, "shorter") == Path("data/paper/2026-10-17-event-1332-shorter")
    assert cli.MODELS["shorter"] == {"max_iter": 100} and cli.MODELS["current"] == {}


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
