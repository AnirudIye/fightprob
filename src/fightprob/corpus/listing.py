"""List public channel uploads (ids, titles, durations) with yt-dlp. Downloads no video."""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

Json = dict[str, Any]

# (language, channel search URL). YouTube caps a channel search at a few hundred results,
# so several phrasings are queried and the results merged.
SEARCHES: tuple[tuple[str, str], ...] = (
    ("en", "https://www.youtube.com/@ufc/search?query=full+fight"),
    ("en", "https://www.youtube.com/@ufc/search?query=free+fight"),
    ("es", "https://www.youtube.com/@UFCEspanol/search?query=pelea+gratis"),
    ("es", "https://www.youtube.com/@UFCEspanol/search?query=pelea+completa"),
)

_FIELDS = ("id", "title", "duration", "channel", "view_count")


def list_uploads(url: str) -> Iterator[Json]:
    """Yield one metadata record per video on a channel page or search."""
    command = [sys.executable, "-m", "yt_dlp", "--flat-playlist", "--dump-json", url]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True
    ) as process:
        assert process.stdout is not None
        for line in process.stdout:
            record = json.loads(line)
            yield {field: record.get(field) for field in _FIELDS}


def save_listings(
    path: Path,
    searches: tuple[tuple[str, str], ...] = SEARCHES,
    lister: Callable[[str], Iterator[Json]] = list_uploads,
    log: Callable[[str], None] = print,
) -> int:
    """Write the merged, de-duplicated listing as JSON lines; return the video count."""
    videos: dict[str, Json] = {}
    for language, url in searches:
        found = 0
        for record in lister(url):
            found += 1
            videos.setdefault(record["id"], {**record, "language": language})
        log(f"{found:5d} results  {url}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in videos.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    return len(videos)
