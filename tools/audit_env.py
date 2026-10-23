"""Supply-chain audit for the locked dependencies and the installed environment.

Run before installing (checks uv.lock only) and again after (adds the installed-file
checks). Standard library only, so it can run before any dependency exists:

    uv run --no-project python tools/audit_env.py            # lock checks
    uv run --no-project python tools/audit_env.py --venv .venv

What it establishes is provenance and integrity: every package comes from PyPI at a
pinned hash, has no known advisory, is not brand new, and matches what its own wheel
says was installed. It is not a line-by-line review, and it cannot read compiled code.
"""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import json
import re
import subprocess
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

PYPI_REGISTRY = "https://pypi.org/simple"
MIN_RELEASE_AGE_DAYS = 14
MIN_PROJECT_AGE_DAYS = 180

# .pth files run at every interpreter start. These are the ones we expect.
EXPECTED_PTH = {"_virtualenv.pth", "distutils-precedence.pth"}

# High-signal patterns only: each hit is reviewed by hand, so noise has a cost.
SUSPICIOUS = {
    "decode-then-execute": re.compile(
        r"\b(exec|eval)\s*\(.*(b64decode|fromhex|decompress|marshal\.loads|codecs\.decode)"
    ),
    "exfiltration endpoint": re.compile(
        r"discord(app)?\.com/api/webhooks|api\.telegram\.org/bot|pastebin\.com/raw"
        r"|transfer\.sh|webhook\.site|requestbin|interact\.sh|burpcollaborator|\.ngrok\."
    ),
    "credential path": re.compile(
        r"\.ssh/id_|\.aws/credentials|login\.keychain|wallet\.dat|\.config/gcloud"
        r"|Library/Application Support/Google/Chrome"
    ),
    "download piped to shell": re.compile(r"\b(curl|wget)\b[^\n|]*\|\s*(ba|z)?sh\b"),
    "URL with raw public IP": re.compile(
        r"https?://(?!127\.|10\.|192\.168\.|0\.0\.0\.0|169\.254\.|172\.(1[6-9]|2\d|3[01])\.)"
        r"\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b"
    ),
}


@dataclass
class Package:
    name: str
    version: str
    registry: str | None
    wheel_count: int
    newest_upload: datetime | None


@dataclass
class Report:
    failures: list[str] = field(default_factory=list)
    review: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def fail(self, message: str) -> None:
        self.failures.append(message)

    def flag(self, message: str) -> None:
        self.review.append(message)

    def note(self, message: str) -> None:
        self.notes.append(message)


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def http_json(url: str, payload: dict[str, object] | None = None) -> dict[str, object]:
    """Fetch JSON with the system curl, which uses the system certificate store."""
    cmd = ["curl", "--silent", "--show-error", "--fail", "--max-time", "60", url]
    if payload is not None:
        cmd += ["--header", "Content-Type: application/json", "--data", json.dumps(payload)]
    out = subprocess.run(cmd, capture_output=True, text=True, check=True).stdout
    data: dict[str, object] = json.loads(out)
    return data


def parse_time(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def read_overrides(path: Path) -> frozenset[str]:
    """Names the project has overridden out of the resolution (see [tool.uv] overrides)."""
    manifest = tomllib.loads(path.read_text()).get("manifest", {})
    return frozenset(normalise(entry["name"]) for entry in manifest.get("overrides", []))


def read_exceptions(path: Path) -> dict[str, datetime]:
    """Packages the project lets be newer than its cutoff, and to when ([tool.uv]
    exclude-newer-package, as the lock records it)."""
    options = tomllib.loads(path.read_text()).get("options", {})
    return {
        normalise(name): datetime.fromisoformat(until)
        for name, until in options.get("exclude-newer-package", {}).items()
    }


def read_lock(path: Path) -> list[Package]:
    lock = tomllib.loads(path.read_text())
    packages = []
    for entry in lock.get("package", []):
        source = entry.get("source", {})
        if "editable" in source or "virtual" in source:
            continue  # the project itself
        files = list(entry.get("wheels", []))
        if "sdist" in entry:
            files.append(entry["sdist"])
        uploads = [parse_time(f["upload-time"]) for f in files if "upload-time" in f]
        packages.append(
            Package(
                name=normalise(entry["name"]),
                version=entry["version"],
                registry=source.get("registry"),
                wheel_count=len(entry.get("wheels", [])),
                newest_upload=max(uploads) if uploads else None,
            )
        )
    return packages


def check_lock(
    packages: list[Package],
    report: Report,
    now: datetime,
    overridden: frozenset[str] = frozenset(),
    excepted: dict[str, datetime] | None = None,
) -> None:
    """A fresh release fails, unless the project made a deliberate exception for it; then it
    is listed for review on every run, so the exception is never silent."""
    for pkg in packages:
        label = f"{pkg.name} {pkg.version}"
        if pkg.wheel_count == 0 and pkg.name in overridden:
            report.note(f"{label}: excluded by a dependency override, never installed")
            continue
        if pkg.registry != PYPI_REGISTRY:
            report.fail(f"{label}: not from PyPI (source: {pkg.registry})")
        if pkg.wheel_count == 0:
            report.fail(f"{label}: no wheel, would need a source build")
        if pkg.newest_upload is None:
            report.flag(f"{label}: no upload time recorded in the lock")
        elif (now - pkg.newest_upload).days < MIN_RELEASE_AGE_DAYS:
            age = (now - pkg.newest_upload).days
            until = (excepted or {}).get(normalise(pkg.name))
            if until is not None and pkg.newest_upload <= until:
                report.flag(
                    f"{label}: released {age} days ago, allowed by the project's "
                    f"exclude-newer-package exception (to {until:%Y-%m-%d})"
                )
            else:
                report.fail(f"{label}: released {age} days ago (minimum {MIN_RELEASE_AGE_DAYS})")


def check_advisories(packages: list[Package], report: Report) -> None:
    queries = [
        {"package": {"name": p.name, "ecosystem": "PyPI"}, "version": p.version} for p in packages
    ]
    response = http_json("https://api.osv.dev/v1/querybatch", {"queries": queries})
    results = response.get("results")
    if not isinstance(results, list) or len(results) != len(packages):
        report.fail("OSV returned an unexpected response; advisories were not checked")
        return
    for pkg, result in zip(packages, results, strict=True):
        ids = [v["id"] for v in result.get("vulns", [])]
        for advisory in ids:
            kind = "MALWARE advisory" if advisory.startswith("MAL-") else "advisory"
            report.fail(f"{pkg.name} {pkg.version}: {kind} {advisory}")
    report.note(f"OSV advisory lookup covered {len(packages)} packages")


def check_project_age(packages: list[Package], report: Report, now: datetime) -> None:
    """A very young project with a familiar-looking name is the typosquat pattern."""
    for pkg in packages:
        meta = http_json(f"https://pypi.org/pypi/{pkg.name}/json")
        releases = meta.get("releases")
        if not isinstance(releases, dict):
            report.flag(f"{pkg.name}: PyPI metadata has no release list")
            continue
        uploads = [
            parse_time(f["upload_time_iso_8601"]) for files in releases.values() for f in files
        ]
        if not uploads:
            report.flag(f"{pkg.name}: PyPI lists no uploaded files")
            continue
        age_days = (now - min(uploads)).days
        if age_days < MIN_PROJECT_AGE_DAYS:
            report.fail(f"{pkg.name}: project first published only {age_days} days ago")
    report.note(f"PyPI project-age lookup covered {len(packages)} packages")


def site_packages(venv: Path) -> Path:
    matches = sorted(venv.glob("lib/python*/site-packages"))
    if len(matches) != 1:
        raise SystemExit(f"expected one site-packages under {venv}, found {len(matches)}")
    return matches[0]


def installed_distributions(site: Path) -> dict[str, tuple[str, Path]]:
    found = {}
    for dist_info in sorted(site.glob("*.dist-info")):
        fields: dict[str, str] = {}
        for line in (dist_info / "METADATA").read_text(errors="replace").splitlines():
            if not line.strip():
                break
            key, _, value = line.partition(": ")
            fields.setdefault(key, value)
        found[normalise(fields["Name"])] = (fields["Version"], dist_info)
    return found


def check_installed_set(
    packages: list[Package], installed: dict[str, tuple[str, Path]], project: str, report: Report
) -> None:
    locked = {p.name: p.version for p in packages}
    for name, (version, _) in installed.items():
        if name == project:
            continue
        if name not in locked:
            report.fail(f"{name} {version}: installed but not in uv.lock")
        elif locked[name] != version:
            report.fail(f"{name}: installed {version} but lock pins {locked[name]}")
    report.note(f"{len(installed)} installed distributions compared with the lock")


def check_record_hashes(installed: dict[str, tuple[str, Path]], site: Path, report: Report) -> None:
    """Every installed file must still match the hash its wheel declared."""
    checked = 0
    for name, (_, dist_info) in installed.items():
        with (dist_info / "RECORD").open(newline="") as handle:
            for rel_path, digest, _size in csv.reader(handle):
                if not digest:
                    continue  # RECORD itself and files written at install time
                algorithm, _, expected = digest.partition("=")
                target = (site / rel_path).resolve()
                if not target.is_file():
                    report.fail(f"{name}: {rel_path} listed in RECORD but missing")
                    continue
                actual = base64.urlsafe_b64encode(
                    hashlib.new(algorithm, target.read_bytes()).digest()
                ).rstrip(b"=")
                if actual.decode() != expected:
                    report.fail(f"{name}: {rel_path} does not match its RECORD hash")
                checked += 1
    report.note(f"{checked} installed files verified against wheel RECORD hashes")


def check_pth_files(site: Path, project: str, report: Report) -> None:
    for pth in sorted(site.glob("*.pth")):
        lines = pth.read_text(errors="replace").splitlines()
        runs_code = [ln for ln in lines if ln.startswith(("import ", "import\t"))]
        is_project_path = pth.name.endswith(f"{project}.pth") and not runs_code
        if pth.name in EXPECTED_PTH or is_project_path:
            report.note(f"startup file {pth.name}: expected")
        elif runs_code:
            report.fail(f"startup file {pth.name} executes code: {runs_code[0][:120]}")
        else:
            report.flag(f"startup file {pth.name}: unexpected, adds paths {lines[:2]}")


def scan_sources(site: Path, report: Report) -> None:
    scanned = 0
    for source in sorted(site.rglob("*.py")):
        scanned += 1
        try:
            text = source.read_text(errors="replace")
        except OSError:
            continue
        for number, line in enumerate(text.splitlines(), start=1):
            for label, pattern in SUSPICIOUS.items():
                if pattern.search(line):
                    where = source.relative_to(site)
                    report.flag(f"{label}: {where}:{number}: {line.strip()[:140]}")
    native = [p for p in site.rglob("*") if p.suffix in {".so", ".dylib"}]
    owners = sorted({p.relative_to(site).parts[0] for p in native})
    report.note(f"{scanned} Python source files scanned for suspicious patterns")
    report.note(f"{len(native)} compiled libraries (not reviewable) in: {', '.join(owners)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lock", type=Path, default=Path("uv.lock"))
    parser.add_argument("--venv", type=Path, help="also check this installed environment")
    parser.add_argument("--project", default="fightprob")
    parser.add_argument("--offline", action="store_true", help="skip OSV and PyPI lookups")
    args = parser.parse_args()

    now = datetime.now(UTC)
    report = Report()
    packages = read_lock(args.lock)
    report.note(f"{len(packages)} third-party packages in {args.lock}")
    overridden = read_overrides(args.lock)
    check_lock(packages, report, now, overridden, read_exceptions(args.lock))
    installable = [p for p in packages if not (p.wheel_count == 0 and p.name in overridden)]
    if not args.offline:
        check_advisories(installable, report)
        check_project_age(installable, report, now)

    if args.venv:
        site = site_packages(args.venv)
        installed = installed_distributions(site)
        check_installed_set(installable, installed, args.project, report)
        check_record_hashes(installed, site, report)
        check_pth_files(site, args.project, report)
        scan_sources(site, report)

    for title, items in (
        ("CHECKS RUN", report.notes),
        ("NEEDS MANUAL REVIEW", report.review),
        ("FAILURES", report.failures),
    ):
        print(f"\n{title} ({len(items)})")
        for item in items:
            print(f"  - {item}")
    return 1 if report.failures else 0


if __name__ == "__main__":
    sys.exit(main())
