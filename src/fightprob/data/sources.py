"""Third-party data files, pinned to an exact commit and SHA-256.

Nothing here is redistributed: files are downloaded into the git-ignored data/raw/
directory. Pinning means the inputs cannot change silently between runs. To take a
newer snapshot, update the commit and hashes together.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx


@dataclass(frozen=True)
class RawFile:
    source: str
    repo: str
    commit: str
    path: str
    sha256: str
    licence: str

    @property
    def url(self) -> str:
        return f"https://raw.githubusercontent.com/{self.repo}/{self.commit}/{self.path}"

    def local(self, root: Path) -> Path:
        return root / self.source / Path(self.path).name


_UFCSTATS = ("ufcstats", "Greco1899/scrape_ufc_stats", "c742842f29466758fedc3906dbad28d6d320a8da")
_DATALAB = ("datalab", "komaksym/UFC-DataLab", "3268146c05211de9deab8b9b4c0bb4a954815f0b")
_ODDS = ("odds", "shortlikeafox/ultimate_ufc_dataset", "31d2941509506c9f20e02a5f1de9c253c5289f9c")

RAW_FILES: tuple[RawFile, ...] = (
    # Round-by-round statistics scraped from ufcstats.com, refreshed daily upstream.
    RawFile(*_UFCSTATS, "ufc_fight_stats.csv",
            "f5b316d5e745bd89da921b2c9711ec9209c2fa39dcbcd80bcb063b62d9175bcb", "GPL-3.0"),
    RawFile(*_UFCSTATS, "ufc_fight_results.csv",
            "b99d94a82984f07ec34d9f04423fd7edd67ea28c365621a144e05aec64f3a840", "GPL-3.0"),
    RawFile(*_UFCSTATS, "ufc_fight_details.csv",
            "9e825e7413b56ccff2889e7b9ca0bea3d90bb48480459c0d9d45825d4b737776", "GPL-3.0"),
    RawFile(*_UFCSTATS, "ufc_event_details.csv",
            "07355c6e414bb5932a7a0f97e4088388ff7391876b7a9ab792433c83f5285841", "GPL-3.0"),
    RawFile(*_UFCSTATS, "ufc_fighter_tott.csv",
            "3296e67941f984cd5484488226e5a5d94de3249c63fe289fbc66d98546311ea1", "GPL-3.0"),
    RawFile(*_UFCSTATS, "ufc_fighter_details.csv",
            "a1f6e4326217fab9734ac42f1958cd07b0b2b98f3caa5da08497ec7648eb6f70", "GPL-3.0"),
    # Official judges' scorecards, read from scorecard images by OCR.
    RawFile(*_DATALAB, "data/merged_stats_n_scorecards/merged_stats_n_scorecards.csv",
            "ce16d7e6e06d5d96208182826327b617dc3675aced242fd8e9f2fd5779ede99c", "MIT"),
    RawFile(*_DATALAB, "data/scorecards/OCR_parsed_scorecards/SCORECARDS.csv",
            "83d32d673aaa8a595bfc4d9a252624fa0aa719ad39b13972741fe0f4967d38ba", "MIT"),
    # Closing sportsbook odds per fight.
    RawFile(*_ODDS, "ufc-master.csv",
            "b8aa6604539d5981bba561cb65da26133567732145ca48efbec2d9423b081937", "Apache-2.0"),
)  # fmt: skip


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch_raw(
    root: Path,
    files: tuple[RawFile, ...] = RAW_FILES,
    client: httpx.Client | None = None,
    log: Callable[[str], None] = print,
) -> list[Path]:
    """Download each pinned file unless a copy with the right hash is already present."""
    http = client or httpx.Client(timeout=60.0)
    paths = []
    try:
        for raw in files:
            target = raw.local(root)
            paths.append(target)
            if target.exists() and sha256_of(target) == raw.sha256:
                log(f"ok       {raw.source}/{target.name}")
                continue
            response = http.get(raw.url)
            response.raise_for_status()
            actual = hashlib.sha256(response.content).hexdigest()
            if actual != raw.sha256:
                raise ValueError(
                    f"{raw.url}: sha256 {actual} does not match the pinned {raw.sha256}"
                )
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(target.suffix + ".tmp")
            tmp.write_bytes(response.content)
            tmp.replace(target)
            log(f"fetched  {raw.source}/{target.name} ({len(response.content):,} bytes)")
    finally:
        if client is None:
            http.close()
    return paths
