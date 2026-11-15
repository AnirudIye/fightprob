"""Command-line entry point: `fightprob <group> <command>`."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from fightprob.corpus.listing import save_listings
from fightprob.corpus.manifest import match_listings, read_listings, select_corpus
from fightprob.data.build import WINNER_SERIES, build_tables
from fightprob.data.context import GROUPS as CONTEXT_GROUPS
from fightprob.data.context import attach_context, load_method_odds
from fightprob.data.names import normalise_name
from fightprob.data.profiles import attach_profiles
from fightprob.data.sources import fetch_raw
from fightprob.data.ufc_live import DEFAULT_LAST_EVENT, LiveFeed, crawl
from fightprob.edge.cli import add_commands as add_edge_commands
from fightprob.eval import outlier, patterns
from fightprob.eval.baselines import score, strike_leader
from fightprob.eval.checkpoints import build_checkpoints
from fightprob.eval.market import (
    anchored,
    attach_market_prices,
    blend,
    fit_anchor,
    market_column,
    venue_column,
)
from fightprob.eval.metrics import accuracy, bootstrap_gap, correct, log_loss, summarise, surprise
from fightprob.eval.venues import (
    VENUES,
    agreement,
    all_agree,
    attach_venue_prices,
    fight_timeline,
    prefight_prices,
)
from fightprob.feed.cli import add_commands as add_feed_commands
from fightprob.markets import polymarket_tape
from fightprob.markets.inplay import kalshi_prints, polymarket_prints
from fightprob.markets.kalshi import KalshiPublic
from fightprob.markets.polymarket import PolymarketPublic
from fightprob.markets.tape import backfill_series, load_markets, load_trades, reconcile_volume
from fightprob.markets.units import COUNT_SCALE
from fightprob.models.winner import BASE_COLUMNS, refit_starts, walk_forward
from fightprob.paper.cli import add_commands as add_paper_commands

DEFAULT_KALSHI_DIR = Path("data/kalshi")
DEFAULT_POLYMARKET_DIR = Path("data/polymarket")
DEFAULT_RAW_DIR = Path("data/raw")
DEFAULT_PROCESSED_DIR = Path("data/processed")
DEFAULT_LISTINGS = Path("data/corpus/listings.jsonl")
DEFAULT_MANIFEST = Path("corpus/manifest.csv")
DEFAULT_MODELS_DIR = Path("data/models")
SPEED_GATE_MINUTES = 20.0


def _video_embed(args: argparse.Namespace) -> int:
    """Frozen image features per fighter and look, or with `--scene` of one crop around every
    stored person, for each stored fight whose clock agrees."""
    import time
    from functools import partial

    import onnxruntime as ort

    from fightprob.video.embed import embed_fight, encoder, frames_at
    from fightprob.video.models import MODELS

    weights = MODELS["dinov2_small"].local(args.models)
    if not weights.exists():
        print(f"no {weights}: run `fightprob video fetch-models` first")
        return 1
    encode = encoder(ort.InferenceSession(str(weights), providers=["CPUExecutionProvider"]))
    done = 0
    for folder in _derived_folders(args.derived, []):
        if args.limit is not None and done >= args.limit:
            break
        started = time.monotonic()
        frames = partial(frames_at, args.dir / f"{folder.name}.mp4")
        written = embed_fight(folder, frames, encode, every=args.every, scene=args.scene)
        if written is None:
            continue
        done += 1
        looks, seconds = len(np.load(written)["video_s"]), time.monotonic() - started
        print(f"{folder.name}: {looks} looks in {seconds:.0f} s, {looks / seconds:.1f} a second")
    print(f"{done} fights embedded")
    return 0


def _video_fetch_models(args: argparse.Namespace) -> int:
    from fightprob.video.models import fetch_models

    fetch_models(args.models)
    return 0


def _video_benchmark(args: argparse.Namespace) -> int:
    """Time decoding, person detection and pose on a stretch of one video."""
    from fightprob.video.benchmark import run_benchmark

    result = run_benchmark(
        args.video, args.models, start_s=args.start, seconds=args.seconds, detector=args.detector
    )
    print(
        f"{args.video.name}: {result.width}x{result.height} at {result.video_fps:.0f} fps, "
        f"{result.video_seconds / 60:.1f} minutes"
    )
    print(
        f"timed {result.frames_timed} frames: decode {result.decode_fps:.0f} fps, "
        f"detect {result.detect_fps:.0f} fps on {result.detect_device}, "
        f"pose {result.pose_fps:.0f} fps on {result.pose_device} "
        f"({result.people_per_frame:.1f} people per frame)"
    )
    for stride in (1, 2):
        minutes = result.minutes_for_full_video(stride)
        verdict = "within" if minutes <= SPEED_GATE_MINUTES else "over"
        print(
            f"every {'frame' if stride == 1 else 'second frame'}: about {minutes:.1f} minutes "
            f"for the whole video ({verdict} the {SPEED_GATE_MINUTES:.0f}-minute gate)"
        )
    return 0


def _listed_fight(
    video_id: str, manifest: Path, processed: Path, fight_id: str | None = None
) -> dict[str, Any] | None:
    """The fight a video shows: named outright, or looked up in the manifest by video id."""
    if fight_id is None and manifest.exists():
        listed = pl.read_csv(manifest).filter(pl.col("video_id") == video_id)
        fight_id = listed["fight_id"][0] if listed.height else None
    if fight_id is None:
        return None
    matched = pl.read_parquet(processed / "fights.parquet").filter(pl.col("fight_id") == fight_id)
    return matched.row(0, named=True) if matched.height else None


def _clock_agrees(spans: Sequence[Any], fight: dict[str, Any]) -> bool:
    """Whether the rounds read off the clock match the official record of the fight."""
    ended = fight["end_time_s"] if fight["end_time_s"] is not None else 300
    # The bar can leave the screen a second or two before the horn.
    return bool(len(spans) == fight["end_round"] and abs(spans[-1].length_s - ended) <= 2)


def _video_batch(args: argparse.Namespace) -> int:
    """The clock and the poses of every video in a folder, stored as numbers."""
    from fightprob.video import clock
    from fightprob.video.poses import extract, load_tools

    videos = args.videos or sorted(args.dir.glob("*.mp4"))
    tools = None
    read = agreed = 0
    for video in videos:
        out = args.out / video.stem
        try:
            region = clock.find_bar(clock.spread_frames(str(video)))
            if region is None:
                raise ValueError("no fight clock was found")
            samples = clock.sample_video(str(video), region, stride=args.stride)
            spans, readings = clock.fight_clock(samples)
        except ValueError as error:
            print(f"{video.stem}: {error}", flush=True)
            # Noted, so that a test over a set of fights counts this one as left out.
            clock.save_rounds(out / "clock.json", [], video_id=video.stem, error=str(error))
            continue
        fight = _listed_fight(video.stem, args.manifest, args.processed)
        agrees = fight is not None and _clock_agrees(spans, fight)
        read, agreed = read + 1, agreed + agrees
        clock.save_rounds(
            out / "clock.json",
            spans,
            video_id=video.stem,
            fight_id=fight["fight_id"] if fight else None,
            bar_top=round(region.top, 4),
            looks=len(samples),
            readings=len(readings),
            agrees=agrees,
        )
        kept = "kept"
        if spans and (args.refresh or not (out / "poses.npz").exists()):
            tools = tools or load_tools(args.models)
            poses = extract(video, spans, *tools, stride=args.stride)
            poses.save(out / "poses.npz")
            kept = f"{len(poses.video_s):,} frames"
        verdict = "no record" if fight is None else "agrees" if agrees else "DISAGREES"
        print(
            f"{video.stem}: rounds of {[span.length_s for span in spans]} s on the clock "
            f"({verdict}); poses {kept}",
            flush=True,
        )
    print(f"{len(videos)} videos: clock read on {read}, agreeing with the record on {agreed}")
    return 0


def _video_watch(args: argparse.Namespace) -> int:
    """Look at the screen (or a stored video) about ten times a second during a card and log
    the state of the fight in each look; only numbers are kept."""
    from datetime import datetime

    from fightprob.video import live
    from fightprob.video.poses import load_tools

    # Named by the local date, which does not change during an evening card as UTC's does.
    out = (
        args.out or Path("data/video/live") / f"looks-{datetime.now().astimezone():%Y-%m-%d}.jsonl"
    )
    grab = live.from_file(args.file, args.rate) if args.file else live.screen(args.screen)
    detect, estimate = load_tools(args.models)
    print(f"looking {args.rate:g} times a second; the log is {out}. Ctrl-C stops it")
    try:
        looks = live.watch(
            grab, out, detect, estimate, rate=args.rate, pace=not args.no_pace,
            seconds=args.minutes * 60 if args.minutes else None, log=print,
        )  # fmt: skip
    except KeyboardInterrupt:
        looks = None
    print(f"stopped; {'' if looks is None else f'{looks} looks, '}log in {out}")
    return 0


def _video_positions(args: argparse.Namespace) -> int:
    """Seconds in each position from the stored poses of every fight, against UFC's own."""
    from fightprob.video import clock, position
    from fightprob.video.poses import Poses

    position_rounds = pl.read_parquet(args.processed / "position_rounds.parquet")
    fight_dates = pl.read_parquet(args.processed / "fights.parquet")
    dates = dict(fight_dates.select("fight_id", "event_date").iter_rows())

    def batched(folder: Path) -> bool:
        """Whether `video batch` is done with a fight: poses stored, or no clock to read."""
        notes = folder / "clock.json"
        return (folder / "poses.npz").exists() or (
            notes.exists() and not json.loads(notes.read_text())["rounds"]
        )

    wanted: list[str] = []
    if args.test_part:
        # The rule as committed, unchanged, on every fight of one part of the split file, once
        # `video batch` is done with all of them: a gate on whichever fights happen to be done
        # would be another test. Nothing about the rule is printed before then.
        parts = dict(pl.read_csv(args.split).select("video_id", "part").iter_rows())
        wanted = sorted(video for video, part in parts.items() if part == args.test_part)
        if not wanted:
            print(f"{args.split} names no fight in part {args.test_part!r}")
            return 1
        undone = [video for video in wanted if not batched(args.derived / video)]
        if undone:
            print(
                f"`video batch` is not done with {len(undone)} of the {len(wanted)} fights in "
                f"part {args.test_part!r} of {args.split}: {', '.join(undone)}"
            )
            return 1
    left_out: dict[str, str] = {}
    dated = []
    for folder in sorted(args.derived.iterdir()):
        if (wanted and folder.name not in wanted) or not (folder / "clock.json").exists():
            continue
        notes = json.loads((folder / "clock.json").read_text())
        spans = clock.load_rounds(folder / "clock.json")
        if not (folder / "poses.npz").exists():
            if not spans:
                left_out[folder.name] = notes.get("error", "no clock read")
                print(f"{folder.name}: left out ({left_out[folder.name]})")
            continue
        fight_id = notes.get("fight_id")
        official = position.official_seconds(position_rounds, fight_id) if fight_id else None
        reason: str | None
        if not notes.get("agrees"):
            reason = "clock against the record"
        elif official is None or official.height == 0:
            reason = "no official seconds"
        else:
            reason = clock.poorly_read(spans)
            if reason is None:
                try:
                    poses = Poses.load(folder / "poses.npz")
                except ValueError as error:
                    reason = str(error)
                else:
                    watched = position.Watched(
                        folder.name, poses, clock.round_lengths(spans), official
                    )
                    dated.append((dates[fight_id], watched))
        if reason is not None:
            left_out[folder.name] = reason
            print(f"{folder.name}: left out ({reason})")
    fights = [fight for _, fight in sorted(dated, key=lambda pair: (pair[0], pair[1].name))]
    shares = position.typical_shares(position_rounds)

    def report(
        label: str,
        chosen: Sequence[position.Watched],
        thresholds: position.Thresholds | None = None,
    ) -> pl.DataFrame:
        compared = position.errors(chosen, thresholds)
        states = ", ".join(
            f"{name} {compared[f'{name}_error_s'].abs().to_numpy().mean():.1f}"
            for name in position.STATES.values()
        )
        print(
            f"{label}: {len(chosen)} fights, {compared.height} rounds, mean error "
            f"{position.mean_absolute_error(compared):.1f} s per round and state ({states}); "
            f"guessing the average round's split misses by "
            f"{position.typical_error(compared, shares):.1f} s"
        )
        return compared

    def table(compared: pl.DataFrame) -> None:
        per_fight = compared.group_by("fight", maintain_order=True).agg(
            rounds=pl.len(),
            seen_share=pl.col("seen_share").mean().round(2),
            error_s=pl.mean_horizontal(
                [pl.col(f"{name}_error_s").abs() for name in position.STATES.values()]
            )
            .mean()
            .round(1),
            **{
                f"{name}_bias_s": pl.col(f"{name}_error_s").mean().round(1)
                for name in position.STATES.values()
            },
        )
        with pl.Config(
            tbl_rows=-1, tbl_cols=12, tbl_width_chars=160, tbl_hide_dataframe_shape=True
        ):
            print(per_fight)

    if args.test_part:
        stray = sorted(set(wanted) - set(left_out) - {fight.name for fight in fights})
        if stray:
            print(f"poses but no clock notes for {', '.join(stray)}; run `video batch` on them")
            return 1
        if len(left_out) > position.GATE_MAX_LEFT_OUT or not fights:
            print(
                f"INCOMPLETE: {len(left_out)} of the {len(wanted)} fights in part "
                f"{args.test_part!r} left out, more than {position.GATE_MAX_LEFT_OUT}; no verdict"
            )
            return 4
        compared = report(f"the committed rule on part {args.test_part}", fights)
        table(compared)
        print(
            "bias by state (rule minus UFC, s a round): "
            + ", ".join(
                f"{name} {compared[f'{name}_error_s'].to_numpy().mean():+.1f}"
                for name in position.STATES.values()
            )
        )
        # The error grows with the clinch, so it is shown by how much of the round UFC scored
        # as clinch: a set heavier in clinch than the fights the rule was chosen on is harder.
        seconds = [pl.col(f"official_{name}_s") for name in position.STATES.values()]
        clinch = pl.col("official_clinch_s") / pl.sum_horizontal(seconds)
        bands = (
            compared.with_columns(
                band=pl.when(clinch < 0.1)
                .then(pl.lit("under 10%"))
                .when(clinch < 0.3)
                .then(pl.lit("10 to 30%"))
                .otherwise(pl.lit("30% or more")),
                error=pl.mean_horizontal(
                    [pl.col(f"{name}_error_s").abs() for name in position.STATES.values()]
                ),
            )
            .group_by("band")
            .agg(rounds=pl.len(), error=pl.col("error").mean())
        )
        found = {row["band"]: row for row in bands.iter_rows(named=True)}
        print(
            "error by UFC's clinch share of the round: "
            + ", ".join(
                f"{band} {found[band]['error']:.1f} s ({found[band]['rounds']} rounds)"
                for band in ("under 10%", "10 to 30%", "30% or more")
                if band in found
            )
        )
        result = position.gate(compared, shares)
        verdict = "PASSES" if result["passes"] else "FAILS"
        print(
            f"gate on {result['fights']} of {len(wanted)} fights: mean error "
            f"{result['error_s']:.2f} s a round and state (at most {position.GATE_ERROR_S:g} s: "
            f"{'met' if result['small_error'] else 'NOT met'}), average-round guess "
            f"{result['typical_s']:.2f} s, gain {result['gain_s']:.2f} s (95% "
            f"{result['gain_low_s']:.2f} to {result['gain_high_s']:.2f}, resampling fights; "
            f"above zero: {'yes' if result['beats_average'] else 'NO'}): {verdict}"
        )
        print(
            f"the error's own 95% interval, resampling fights (not part of the verdict): "
            f"{result['error_low_s']:.2f} to {result['error_high_s']:.2f} s"
        )
        if left_out:
            # The same gate with each fight left out as if the rule knew nothing of it, so that
            # leaving a fight out cannot be what carries the verdict.
            print(
                "left out of the gate: " + "; ".join(f"{v} ({why})" for v, why in left_out.items())
            )
            ids = dict(pl.read_csv(args.split).select("video_id", "fight_id").iter_rows())
            columns = ["fight", *(f"official_{n}_s" for n in position.STATES.values())]
            columns += [f"{name}_error_s" for name in position.STATES.values()]
            filled = [
                position.at_average_round(
                    position.official_seconds(position_rounds, ids[video]), shares
                ).select(pl.lit(video).alias("fight"), pl.all())
                for video in left_out
            ]
            fuller = position.gate(
                pl.concat([compared.select(columns), *(f.select(columns) for f in filled)]), shares
            )
            print(
                f"counting them at the average round's error (not the verdict): mean error "
                f"{fuller['error_s']:.2f} s (at most {position.GATE_ERROR_S:g} s: "
                f"{'met' if fuller['small_error'] else 'NOT met'}), gain 95% from "
                f"{fuller['gain_low_s']:.2f} s: {'PASSES' if fuller['passes'] else 'FAILS'}"
            )
        return 0 if result["passes"] else 3
    if not fights:
        print(f"no fight with stored poses under {args.derived}; run `video batch` first")
        return 1
    table(report("default thresholds, every fight", fights))
    if not args.choose:
        return 0
    # The split file says which fights choose the thresholds and which only score them.
    parts = dict(pl.read_csv(args.split).select("video_id", "part").iter_rows())
    picking = [fight for fight in fights if parts.get(fight.name) == "choose"]
    scoring = [fight for fight in fights if parts.get(fight.name) == "score"]
    if not picking or not scoring:
        print(f"{args.split} names no stored fight for one of its two parts")
        return 1
    thresholds, _ = position.choose(picking)
    print(
        f"chosen on {len(picking)} fights: lean {thresholds.lean_deg}, overlap "
        f"{thresholds.overlap}, wide {thresholds.wide}, narrow {thresholds.narrow}, "
        f"relative area {thresholds.relative_area}"
    )
    report("  on the fights that chose them", picking, thresholds)
    report("  on the fights kept apart", scoring, thresholds)
    report("  default thresholds on the fights kept apart", scoring)
    return 0


def _video_identity(args: argparse.Namespace) -> int:
    """Which fighter is which in the stored poses, how far shorts and tape agree, and
    whether the feet put the red corner where the stances on record say."""
    from fightprob.video.identity import identify, left_foot_forward, stance_check
    from fightprob.video.poses import Poses

    parts = (
        dict(pl.read_csv(args.split).select("video_id", "part").iter_rows())
        if args.split.exists()
        else {}
    )
    live_path = args.processed / "live_fights.parquet"
    stances: dict[str, tuple[str | None, str | None]] = (
        {
            row[0]: (row[1], row[2])
            for row in pl.read_parquet(live_path)
            .select("fight_id", "red_stance", "blue_stance")
            .iter_rows()
        }
        if live_path.exists()
        else {}
    )
    rows = []
    for folder in sorted(args.derived.iterdir()):
        if not (folder / "poses.npz").exists():
            continue
        try:
            poses = Poses.load(folder / "poses.npz")
        except ValueError as error:
            print(f"{folder.name}: left out ({error})")
            continue
        who = identify(poses)
        red_left, blue_left = left_foot_forward(poses, who)
        clock_file = folder / "clock.json"
        notes = json.loads(clock_file.read_text()) if clock_file.exists() else {}
        red_stance, blue_stance = stances.get(notes.get("fight_id", ""), (None, None))
        rows.append(
            {
                "fight": folder.name,
                "part": parts.get(folder.name, ""),
                "frames": len(poses.video_s),
                "named": float((who.red >= 0).mean()),
                "followed": who.followed,
                "agreement": who.agreement,
                "apart": who.apart,
                "red_left": red_left,
                "blue_left": blue_left,
                "stances": f"{red_stance or '?'}/{blue_stance or '?'}",
                "stance": stance_check(red_left, blue_left, red_stance, blue_stance),
            }
        )
    if not rows:
        print(f"no fight with stored poses under {args.derived}; run `video batch` first")
        return 1
    table = pl.DataFrame(rows)
    rounded = pl.col("named", "followed", "agreement", "apart", "red_left", "blue_left").round(3)
    with pl.Config(tbl_rows=-1, tbl_cols=12, tbl_width_chars=200, tbl_hide_dataframe_shape=True):
        print(table.with_columns(rounded))
    print(
        "red_left and blue_left: share of frames with the left foot forward (orthodox stands "
        "so, a southpaw the other way)"
    )
    for part, chosen in table.group_by("part", maintain_order=True):
        judged = chosen.filter(pl.col("agreement").is_not_nan())
        weight = (judged["frames"] * judged["named"]).to_numpy()
        agreed = float(np.average(judged["agreement"].to_numpy(), weights=weight))
        named = float(np.average(chosen["named"].to_numpy(), weights=chosen["frames"].to_numpy()))
        print(
            f"{part[0] or 'every fight'}: {chosen.height} fights; shorts and tape agree in "
            f"{100 * agreed:.1f}% of the frames where both were seen; a fighter is named in "
            f"{100 * named:.0f}% of all frames"
        )
    verdicts = dict(table["stance"].value_counts().iter_rows())
    opposite = sum(count for verdict, count in verdicts.items() if verdict != "n/a")
    print(
        f"red corner against the stances on record, in the {opposite} fights with one orthodox "
        f"and one southpaw: {verdicts.get('agrees', 0)} agree, "
        f"{verdicts.get('DISAGREES', 0)} disagree, {verdicts.get('unclear', 0)} unclear"
    )
    return 0


def _derived_folders(derived: Path, videos: Sequence[Path]) -> list[Path]:
    if videos:
        return [derived / video.stem for video in videos]
    return sorted(folder for folder in derived.iterdir() if (folder / "poses.npz").exists())


def _video_second(args: argparse.Namespace) -> int:
    """The second pass: the camera's motion at every stored look, and the tangled looks
    (one box in the clinch or on the ground) looked at again with a one-stage pose model."""
    import time

    from fightprob.video.camera import track
    from fightprob.video.poses import Poses
    from fightprob.video.tangle import Separator, load_rtmo, tangled_looks

    find = None
    for folder in _derived_folders(args.derived, args.videos):
        video = args.dir / f"{folder.name}.mp4"
        if not (video.exists() and (folder / "poses.npz").exists()):
            print(f"{folder.name}: left out (no video or no stored poses)", flush=True)
            continue
        done = (folder / "camera.npz").exists() and (folder / "tangles.npz").exists()
        if done and not args.refresh:
            print(f"{folder.name}: kept", flush=True)
            continue
        poses = Poses.load(folder / "poses.npz")
        notes = json.loads((folder / "clock.json").read_text())
        looks = tangled_looks(poses)
        find = find or load_rtmo(args.models)
        separator = Separator(find, looks)
        started = time.perf_counter()
        motion = track(video, poses, notes.get("bar_top"), on_look=separator)
        motion.save(folder / "camera.npz")
        separator.tangles.save(folder / "tangles.npz")
        people = (~np.isnan(separator.tangles.boxes[:, :, 0])).sum(axis=1)
        two = float((people >= 2).mean()) if len(people) else float("nan")
        print(
            f"{folder.name}: camera known on {motion.known.mean():.0%} of "
            f"{len(poses.video_s):,} looks; {len(looks):,} tangled looks, two or more people "
            f"on {two:.0%}; {time.perf_counter() - started:.0f} s",
            flush=True,
        )
    return 0


def _video_moves(args: argparse.Namespace) -> int:
    """What the second pass says, against what the record says: forward movement before
    logged takedowns, the tangled fighters named, and who was on top on the ground."""
    from fightprob.video import clock
    from fightprob.video.camera import CameraMotion
    from fightprob.video.identity import identify
    from fightprob.video.movement import around, by_round, steps
    from fightprob.video.poses import Poses
    from fightprob.video.position import GROUND, frame_states
    from fightprob.video.tangle import Tangles, corners, name, on_top

    parts = (
        dict(pl.read_csv(args.split).select("video_id", "part").iter_rows())
        if args.split.exists()
        else {}
    )
    actions = pl.read_parquet(args.processed / "actions.parquet")
    official = pl.read_parquet(args.processed / "position_rounds.parquet")
    live = pl.read_parquet(args.processed / "live_fights.parquet")
    rows, rounds, shots = [], [], []
    for folder in _derived_folders(args.derived, []):
        if not ((folder / "camera.npz").exists() and (folder / "tangles.npz").exists()):
            continue
        if args.part != "all" and parts.get(folder.name) != args.part:
            continue
        notes = json.loads((folder / "clock.json").read_text())
        fight_id = notes.get("fight_id")
        spans = clock.load_rounds(folder / "clock.json")
        poses = Poses.load(folder / "poses.npz")
        camera = CameraMotion.load(folder / "camera.npz")
        tangles = Tangles.load(folder / "tangles.npz")
        who = identify(poses)
        moved, on_screen = steps(poses, who, camera), steps(poses, who, None)

        # Forward movement in the seconds before each logged takedown attempt.
        shot = actions.filter(
            (pl.col("fight_id") == fight_id)
            & pl.col("type").is_in(["takedown_attempt", "takedown"])
            & pl.col("corner").is_not_null()
            & pl.col("elapsed_s").is_not_null()
        )
        moments, shooters = [], []
        for row in shot.iter_rows(named=True):
            moment = clock.video_time(spans, row["round"], row["elapsed_s"])
            if moment is not None:
                moments.append(moment)
                shooters.append(0 if row["corner"] == "red" else 1)
        for kind, measured in (("camera out", moved), ("on screen", on_screen)):
            windows = around(poses, measured, moments)
            for shooter, (red, blue) in zip(shooters, windows, strict=True):
                if not np.isnan(red + blue):
                    ahead = (red - blue) if shooter == 0 else (blue - red)
                    shots.append({"fight": folder.name, "kind": kind, "ahead": ahead})

        # The tangled looks: who is who, and who is on top.
        look = corners(poses, who)
        named = name(tangles, look, by=args.naming) if look is not None else None
        ground = frame_states(poses)[tangles.look] == GROUND
        top = (
            on_top(tangles, named, ground, poses.height)
            if named is not None
            else np.full(len(tangles.look), np.nan)
        )
        tangled_round = poses.round[tangles.look]
        a_is_red = live.filter(pl.col("fight_id") == fight_id)["a_is_red"]
        red_side = ("a" if a_is_red[0] else "b") if len(a_is_red) else None
        for number in np.unique(poses.round):
            inside = tangled_round == number
            control = official.filter(
                (pl.col("fight_id") == fight_id) & (pl.col("round") == number)
            )
            red_control = control.filter(pl.col("side") == red_side)["ground_control_s"].sum()
            blue_control = control.filter(pl.col("side") != red_side)["ground_control_s"].sum()
            forward = by_round(poses, moved).filter(pl.col("round") == number)
            rounds.append(
                {
                    "fight": folder.name,
                    "part": parts.get(folder.name, ""),
                    "round": int(number),
                    "red_top_s": 0.1 * float((top[inside] == 1).sum()),
                    "blue_top_s": 0.1 * float((top[inside] == 0).sum()),
                    "red_control_s": float(red_control),
                    "blue_control_s": float(blue_control),
                    "red_forward": forward.filter(pl.col("corner") == "red")["forward_per_min"][0],
                    "blue_forward": forward.filter(pl.col("corner") == "blue")["forward_per_min"][
                        0
                    ],
                }
            )
        both = (named.red >= 0) & (named.blue >= 0) if named is not None else np.zeros(0, bool)
        rows.append(
            {
                "fight": folder.name,
                "part": parts.get(folder.name, ""),
                "camera_known": float(camera.known.mean()),
                "tangled": len(tangles.look),
                "both_named": float(both.mean()) if len(both) else float("nan"),
                "cues_agree": float(np.nanmean(named.cues_agree))
                if named is not None and (~np.isnan(named.cues_agree)).any()
                else float("nan"),
                "takedowns": len(moments),
            }
        )
    if not rows:
        print(f"no fight under {args.derived} has the second pass; run `video second` first")
        return 1
    table, per_round, ahead = pl.DataFrame(rows), pl.DataFrame(rounds), pl.DataFrame(shots)
    with pl.Config(tbl_rows=-1, tbl_cols=12, tbl_width_chars=200, tbl_hide_dataframe_shape=True):
        print(table.with_columns(pl.col("camera_known", "both_named", "cues_agree").round(3)))
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        per_round.write_csv(args.out)
        print(f"per-round figures saved to {args.out}")
    for part, chosen in table.group_by("part", maintain_order=True):
        label = part[0] or "every fight"
        names = chosen["fight"]
        print(f"\n{label}: {chosen.height} fights")
        tangled = chosen["tangled"].to_numpy()
        named_share = float(
            np.sum(chosen["both_named"].to_numpy() * tangled) / max(tangled.sum(), 1)
        )
        cues = float(np.nanmean(chosen["cues_agree"].to_numpy()))
        print(
            f"  tangled looks with both fighters named (by {args.naming}): {named_share:.1%}; "
            f"tape and shorts agree on {cues:.1%} where both speak (fight average)"
        )
        for kind in ("camera out", "on screen"):
            picked = ahead.filter(pl.col("fight").is_in(names.implode()) & (pl.col("kind") == kind))
            if picked.height:
                lead = picked["ahead"].to_numpy()
                print(
                    f"  before {picked.height} logged takedown attempts ({kind}): the shooter "
                    f"came forward more than the other in {np.mean(lead > 0):.0%}, "
                    f"by {np.median(lead):+.2f} box heights (median)"
                )
        ground = per_round.filter(
            pl.col("fight").is_in(names.implode())
            & (pl.col("red_control_s") + pl.col("blue_control_s") >= args.min_control)
            & (pl.col("red_top_s") + pl.col("blue_top_s") > 0)
        )
        if ground.height:
            video_red = ground["red_top_s"].to_numpy() > ground["blue_top_s"].to_numpy()
            record_red = ground["red_control_s"].to_numpy() > ground["blue_control_s"].to_numpy()
            print(
                f"  {ground.height} rounds with at least {args.min_control:.0f} s of official "
                f"ground control and a top read on video: the video's top fighter is the "
                f"official controller in {np.mean(video_red == record_red):.0%}"
            )
    return 0


def _video_timeline(args: argparse.Namespace) -> int:
    """Rounds from the fight clock and seconds in each position, beside the official split."""
    from fightprob.video import clock, position
    from fightprob.video.poses import Poses, extract, load_tools

    samples = clock.sample_video(str(args.video), stride=args.stride)
    spans, readings = clock.fight_clock(samples)
    print(
        f"{args.video.name}: a clock was found on {len(samples):,} looks and read on "
        f"{len(readings):,}; {len(spans)} rounds"
    )
    for span in spans:
        stopped = f", clock stopped for {span.stopped_s:.0f} s" if span.stopped_s >= 2 else ""
        print(
            f"  round {span.number}: starts {span.start_s:7.1f} s into the video, runs "
            f"{span.length_s} s on the clock, {span.readings:,} readings{stopped}"
        )

    fight = _listed_fight(args.video.stem, args.manifest, args.processed, args.fight_id)
    fight_id = fight["fight_id"] if fight is not None else args.fight_id
    if fight is not None:
        ended = fight["end_time_s"] if fight["end_time_s"] is not None else clock.ROUND_SECONDS
        agrees = _clock_agrees(spans, fight)
        print(
            f"official record: {fight['fighter_a']} vs {fight['fighter_b']}, ended in round "
            f"{fight['end_round']} at {ended} s. The clock {'agrees' if agrees else 'DISAGREES'}."
        )

    stored = args.out / args.video.stem / "poses.npz"
    if stored.exists() and not args.refresh:
        poses = Poses.load(stored)
        print(f"poses read from {stored} ({len(poses.video_s):,} frames)")
    else:
        detect, estimate = load_tools(args.models)
        poses = extract(args.video, spans, detect, estimate, stride=args.stride, log=print)
        poses.save(stored)
        print(f"poses of {len(poses.video_s):,} frames saved to {stored}")

    estimated = position.estimate(poses, clock.round_lengths(spans))
    seconds = pl.col("^.*_s$").round(0).cast(pl.Int64)
    with pl.Config(tbl_cols=12, tbl_width_chars=160, tbl_hide_dataframe_shape=True):
        if fight_id is None:
            print(estimated.with_columns(seconds, pl.col("seen_share").round(2)))
            return 0
        official = position.official_seconds(
            pl.read_parquet(args.processed / "position_rounds.parquet"), fight_id
        )
        if official.height == 0:
            print("the live feed has no position times for this fight")
            print(estimated.with_columns(seconds, pl.col("seen_share").round(2)))
            return 0
        compared = position.compare(estimated, official)
        print("seconds per round, estimated from video beside UFC's own:")
        print(
            compared.select(
                "round",
                pl.col("seen_share").round(2),
                *[
                    pl.col(f"{prefix}{name}_s").round(0).cast(pl.Int64)
                    for name in position.STATES.values()
                    for prefix in ("", "official_")
                ],
            )
        )
    print(
        f"mean error {position.mean_absolute_error(compared):.1f} s per round and state. The "
        "thresholds were chosen on fifteen fights and scored on fifteen others."
    )
    return 0


def _eval_baselines(args: argparse.Namespace) -> int:
    """Score the baselines at each round break, overall and on the most recent fights."""
    fights = pl.read_parquet(args.processed / "fights.parquet")
    rounds = pl.read_parquet(args.processed / "rounds.parquet")
    checkpoints = build_checkpoints(fights, rounds)
    checkpoints.write_parquet(args.processed / "checkpoints.parquet")
    # Compare like with like: only fights that have a pre-fight market probability.
    priced = checkpoints.filter(pl.col("prior").is_not_null())
    recent_ids = (
        priced.select("fight_id", "event_date").unique().sort("event_date").tail(args.holdout)
    )
    holdout = priced.join(recent_ids.select("fight_id"), on="fight_id", how="semi")
    print(f"{checkpoints.height} checkpoints from {checkpoints['fight_id'].n_unique()} fights")
    with pl.Config(tbl_rows=10, float_precision=3):
        print(f"\nAll fights with a pre-fight price ({priced['fight_id'].n_unique()} fights):")
        print(score(priced))
        first = str(recent_ids["event_date"].min())
        print(f"\nMost recent {recent_ids.height} of them (from {first}):")
        print(score(holdout))
    return 0


def _score_holdout(
    processed: Path,
    holdout_fights: int,
    stack_start: date,
    *,
    profiles: bool = False,
    positions: bool = False,
    context: tuple[str, ...] = (),
    raw: Path = DEFAULT_RAW_DIR,
    refit_months: int | None = None,
) -> tuple[pl.DataFrame, pl.DataFrame, NDArray[np.float64], date, int]:
    """Walk-forward predictions with the baselines attached.

    Returns (validation, hold-out, stack weights, hold-out start, hold-out fights).
    """
    fights = pl.read_parquet(processed / "fights.parquet")
    rounds = pl.read_parquet(processed / "rounds.parquet")
    judge_rounds = pl.read_parquet(processed / "judge_rounds.parquet")
    position_rounds = None
    if profiles:
        fights = attach_profiles(fights, rounds)
    if context:
        fights = attach_context(
            fights,
            method_odds=load_method_odds(raw / "odds") if "method" in context else None,
            live_fights=pl.read_parquet(processed / "live_fights.parquet"),
            groups=context,
        )
    if positions:
        position_rounds = pl.read_parquet(processed / "position_rounds.parquet")

    priced = build_checkpoints(fights, rounds).filter(pl.col("prior").is_not_null())
    recent = (
        priced.select("fight_id", "event_date").unique().sort("event_date").tail(holdout_fights)
    )
    holdout_start = recent.select(pl.col("event_date").min()).item()
    validation, holdout, weights = walk_forward(
        fights,
        rounds,
        judge_rounds,
        stack_start,
        holdout_start,
        position_rounds,
        refit_months=refit_months,
    )
    extra = {"p_favourite": pl.col("prior"), "p_strike_leader": strike_leader()}
    return (
        validation.with_columns(**extra),
        holdout.with_columns(**extra),
        weights,
        holdout_start,
        recent.height,
    )


def _eval_ablation(args: argparse.Namespace) -> int:
    """The winner model taken apart on the hold-out: every set of its base models, stacked
    on validation, against the model itself (fixed stack weights); and the baselines."""
    from fightprob.eval.ablation import ablate
    from fightprob.eval.metrics import bootstrap_gap, correct, surprise

    validation, holdout, weights, holdout_start, holdout_fights = _score_holdout(
        args.processed, args.holdout, args.stack_start
    )
    names = {"p_sim": "simulator", "p_direct": "direct", "p_logistic": "evidence"}
    table = ablate(validation, holdout, names, against="p_stack")
    shipped = {
        names[name]: round(float(w), 2) for name, w in zip(BASE_COLUMNS, weights, strict=True)
    }
    print(
        f"hold-out: the {holdout_fights} most recent fights (from {holdout_start!s}), "
        f"{holdout.height} round breaks; the model itself: acc "
        f"{100 * holdout.select(accuracy('p_stack')).item():.1f}%  ll "
        f"{holdout.select(log_loss('p_stack')).item():.4f}  fixed weights {shipped}"
    )
    print(
        f"each set below is stacked on validation ({args.stack_start!s} to {holdout_start!s}) "
        "with weights fitted there; differences are against the model itself, 95% intervals "
        "from resampling fights"
    )
    for row in table.iter_rows(named=True):
        print(
            f"  {row['models']:30} acc {100 * row['accuracy']:.1f}%  ll {row['log_loss']:.4f}  "
            f"acc {100 * row['accuracy_vs_stack']:+.1f} ({100 * row['accuracy_low']:+.1f} to "
            f"{100 * row['accuracy_high']:+.1f})  ll {row['log_loss_vs_stack']:+.4f} "
            f"({row['log_loss_low']:+.4f} to {row['log_loss_high']:+.4f})  weights {row['weights']}"
        )
    for label, column in (
        ("pre-fight favourite", "p_favourite"),
        ("stat-sheet leader", "p_strike_leader"),
    ):
        gap_acc, low_acc, high_acc = bootstrap_gap(holdout, column, "p_stack", correct)
        line = (
            f"  {label:30} acc {100 * gap_acc:+.1f} ({100 * low_acc:+.1f} to {100 * high_acc:+.1f})"
        )
        if column == "p_favourite":
            gap_ll, low_ll, high_ll = bootstrap_gap(holdout, column, "p_stack", surprise)
            line += f"  ll {gap_ll:+.4f} ({low_ll:+.4f} to {high_ll:+.4f})"
        print(line)
    return 0


def _eval_model(args: argparse.Namespace) -> int:
    """Walk-forward test of the stats-only winner model on the most recent fights."""
    validation, holdout, weights, holdout_start, holdout_fights = _score_holdout(
        args.processed,
        args.holdout,
        args.stack_start,
        profiles=args.profiles,
        positions=args.positions,
        context=tuple(args.context),
        raw=args.raw,
        refit_months=args.refit_months,
    )
    holdout.write_parquet(args.processed / "holdout_scored.parquet")

    base = {"simulator": "p_sim", "direct": "p_direct", "logistic": "p_logistic"}
    baselines = {"favourite": "p_favourite", "strike_leader": "p_strike_leader"}
    print(
        f"validation: {validation['fight_id'].n_unique()} fights from {args.stack_start!s} "
        f"to {holdout_start!s}, models fitted on earlier fights"
    )
    with pl.Config(tbl_cols=14, float_precision=3, tbl_width_chars=200):
        print(
            summarise(validation, base | baselines).select(
                "after_round", "fights", pl.col("^.*_acc$")
            )
        )
        print(
            f"\nhold-out: the {holdout_fights} most recent fights (from {holdout_start!s}), "
            f"stack weights {dict(zip(BASE_COLUMNS, weights.round(2).tolist(), strict=True))}"
        )
        summary = summarise(holdout, {"stack": "p_stack"} | base | baselines)
        print(summary.select("after_round", "fights", pl.col("^.*_acc$")))
        print(
            summary.select("after_round", pl.col("^.*_logloss$").exclude("strike_leader_logloss"))
        )
    if args.refit_months is not None:
        _, frozen, _, _, _ = _score_holdout(
            args.processed,
            args.holdout,
            args.stack_start,
            profiles=args.profiles,
            positions=args.positions,
            context=tuple(args.context),
            raw=args.raw,
        )
        keys = ["fight_id", "after_round"]
        both = holdout.join(frozen.select(*keys, p_frozen="p_stack"), on=keys)
        last_event = max(both["event_date"].to_list())
        starts = refit_starts(holdout_start, last_event, args.refit_months)
        print(
            f"\nrefitted every {args.refit_months} months minus fitted once before "
            f"{holdout_start!s}, 95% intervals from resampling fights:"
        )
        recent = starts[-2] if len(starts) > 1 else starts[-1]  # the last block can be tiny
        for label, part in (
            ("whole hold-out", both),
            (f"from {recent!s}", both.filter(pl.col("event_date") >= recent)),
        ):
            print(
                f"  {label:18} {part.height} checkpoints of {part['fight_id'].n_unique()} "
                f"fights: {_gap_text(part, 'p_stack', 'p_frozen')}"
            )
    return 0


def _eval_market(args: argparse.Namespace) -> int:
    """The winner model against the live Kalshi price at round breaks of the hold-out."""
    _, holdout, _, holdout_start, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    timed = attach_market_prices(
        holdout,
        pl.read_parquet(args.processed / "round_times.parquet"),
        pl.read_parquet(args.processed / "kalshi_fights.parquet"),
        load_trades(args.kalshi, WINNER_SERIES),
        args.offsets,
        window=timedelta(seconds=args.window),
    )
    market = {f"market{offset:+d}s": market_column(offset) for offset in args.offsets}
    latest = market_column(max(args.offsets))
    priced = timed.drop_nulls(list(market.values())).with_columns(p_blend=blend("p_stack", latest))
    print(
        f"hold-out from {holdout_start!s}: {timed.height} checkpoints of "
        f"{timed['fight_id'].n_unique()} fights have a Kalshi market and a logged bell; "
        f"{priced.height} have a price at every offset"
    )
    print(
        f"market: volume-weighted Kalshi price over the {args.window:g} s ending at the given "
        "offset from the end-of-round bell"
    )
    columns = (
        {"stack": "p_stack"}
        | market
        | {"blend": "p_blend", "favourite": "p_favourite", "strike_leader": "p_strike_leader"}
    )
    summary = summarise(priced, columns)
    overall = priced.select(
        fights=pl.len(),
        **{f"{label}_acc": accuracy(column) for label, column in columns.items()},
        **{f"{label}_logloss": log_loss(column) for label, column in columns.items()},
    )
    with pl.Config(tbl_cols=14, float_precision=3, tbl_width_chars=200):
        print(summary.select("after_round", "fights", pl.col("^.*_acc$")))
        print(
            summary.select("after_round", pl.col("^.*_logloss$").exclude("strike_leader_logloss"))
        )
        print("\nall checkpoints:")
        print(overall.select("fights", pl.col("^.*_acc$")))
        print(overall.select(pl.col("^.*_logloss$").exclude("strike_leader_logloss")))

    def gap(first: str, second: str) -> str:
        picks = bootstrap_gap(priced, first, second, correct)
        loss = bootstrap_gap(priced, first, second, surprise)
        return (
            f"accuracy {picks[0] * 100:+.1f} points ({picks[1] * 100:+.1f} to "
            f"{picks[2] * 100:+.1f}), log-loss {loss[0]:+.3f} ({loss[1]:+.3f} to {loss[2]:+.3f})"
        )

    print("\nstack minus market, 95% intervals from resampling fights:")
    for label, column in market.items():
        print(f"  {label:12} {gap('p_stack', column)}")
    print(f"blend minus market{max(args.offsets):+d}s (equal-weight log-odds, nothing fitted):")
    print(f"  {'':12} {gap('p_blend', latest)}")

    if args.anchor_from is not None:
        at_bell = market_column(0) if 0 in args.offsets else latest
        pair = [at_bell, "p_stack"]
        earlier = priced.filter(pl.col("event_date") < args.anchor_from)
        later = priced.filter(pl.col("event_date") >= args.anchor_from)
        weights = fit_anchor(earlier, pair)
        later = later.with_columns(p_anchored=anchored(pair, weights.tolist()))
        print(
            f"\nmarket-anchored model: weights {weights[0]:.2f} on the Kalshi price "
            f"({at_bell}) and {weights[1]:.2f} on the model, fitted on {earlier.height} "
            f"checkpoints before {args.anchor_from!s}; scored on {later.height} checkpoints "
            f"of {later['fight_id'].n_unique()} later fights:"
        )
        for label, column in (
            ("anchored", "p_anchored"),
            ("Kalshi", at_bell),
            ("model", "p_stack"),
        ):
            scores = later.select(accuracy=accuracy(column), loss=log_loss(column)).row(0)
            print(f"  {label:10} accuracy {scores[0]:.1%}, log-loss {scores[1]:.3f}")
        print(f"  anchored minus model:  {_gap_text(later, 'p_anchored', 'p_stack')}")
        print(f"  anchored minus Kalshi: {_gap_text(later, 'p_anchored', at_bell)}")
    return 0


def _venue_tapes(
    args: argparse.Namespace,
) -> tuple[dict[str, pl.DataFrame], dict[str, pl.DataFrame], pl.DataFrame, pl.DataFrame]:
    """Both venues' trades as prints on fighter A and as purchases of each fighter.

    Returns (prints, asks, Kalshi links, Polymarket links).
    """
    fights = pl.read_parquet(args.processed / "fights.parquet")
    kalshi_links = pl.read_parquet(args.processed / "kalshi_fights.parquet")
    kalshi_trades = load_trades(args.kalshi, WINNER_SERIES)
    polymarket_links = polymarket_tape.link_fights(
        fights, pl.read_parquet(args.polymarket / "fights.parquet")
    )
    polymarket_trades = polymarket_tape.load_trades(args.polymarket)
    prints = {
        "kalshi": kalshi_prints(kalshi_links, kalshi_trades),
        "polymarket": polymarket_prints(polymarket_links, polymarket_trades),
    }
    asks = {
        "kalshi": outlier.kalshi_asks(kalshi_links, kalshi_trades),
        "polymarket": outlier.polymarket_asks(polymarket_links, polymarket_trades),
    }
    return prints, asks, kalshi_links, polymarket_links


def _gap_text(scored: pl.DataFrame, first: str, second: str) -> str:
    picks = bootstrap_gap(scored, first, second, correct)
    loss = bootstrap_gap(scored, first, second, surprise)
    return (
        f"accuracy {picks[0] * 100:+.1f} points ({picks[1] * 100:+.1f} to "
        f"{picks[2] * 100:+.1f}), log-loss {loss[0]:+.3f} ({loss[1]:+.3f} to {loss[2]:+.3f})"
    )


def _eval_inround(args: argparse.Namespace) -> int:
    """The in-round model against holding the last break's reading, and against Kalshi's
    price at the same moment, inside the rounds of the market era."""
    from fightprob.eval.inround import against_market
    from fightprob.models.inround import InRound, moments, with_base
    from fightprob.models.winner import STACK_WEIGHTS, apply_stack, fit_models, predict

    fights = pl.read_parquet(args.processed / "fights.parquet")
    rounds = pl.read_parquet(args.processed / "rounds.parquet")
    judges = pl.read_parquet(args.processed / "judge_rounds.parquet")
    round_times = pl.read_parquet(args.processed / "round_times.parquet")
    grid = moments(fights, pl.read_parquet(args.processed / "actions.parquet"), round_times)
    day = pl.col("event_date")

    # Fitted on moments whose round-break readings come from yearly refits on earlier fights.
    stack_start = args.fit_from.replace(year=args.fit_from.year - 1)
    before = fights.filter(day < args.split)
    _, bases, _ = walk_forward(before, rounds, judges, stack_start, args.fit_from, refit_months=12)
    fit = with_base(
        grid.filter(day.is_between(args.fit_from, args.split, closed="left")), bases, fights
    )
    model = InRound.fit(fit)

    era = fights.filter(day.is_between(args.split, args.last))
    readings = predict(fit_models(fights, rounds, judges, args.split), era, rounds)
    breaks = apply_stack(readings, np.array(STACK_WEIGHTS))
    links = pl.read_parquet(args.processed / "kalshi_fights.parquet")
    linked = era.join(links.select("fight_id"), on="fight_id", how="semi").select("fight_id")
    rows = with_base(grid.join(linked, on="fight_id", how="semi"), breaks, fights)
    prints = kalshi_prints(links, load_trades(args.kalshi, WINNER_SERIES))
    timed = against_market(rows, model.predict(rows), round_times, prints)
    priced = timed.filter(pl.col("p_kalshi").is_not_null())
    print(
        f"in-round model fitted on {fit.height} moments of {fit['fight_id'].n_unique()} fights "
        f"({args.fit_from!s} to {args.split!s}); scored on {timed.height} moments of "
        f"{timed['fight_id'].n_unique()} fights with a Kalshi market ({args.split!s} to "
        f"{args.last!s}), {priced.height} with a trade in the 15 s before the moment"
    )
    for label, part in (
        ("all priced moments", priced),
        ("first moment after a knockdown", priced.filter("after_kd")),
    ):
        if part.is_empty():
            print(f"{label}: none")
            continue
        losses = part.select(
            model=surprise("p_model").mean(),
            hold=surprise("p_hold").mean(),
            kalshi=surprise("p_kalshi").mean(),
        ).row(0, named=True)
        mean, low, high = bootstrap_gap(part, "p_model", "p_kalshi", surprise)
        print(
            f"{label}: {part.height} moments of {part['fight_id'].n_unique()} fights; log-loss "
            f"model {losses['model']:.4f}, hold {losses['hold']:.4f}, Kalshi "
            f"{losses['kalshi']:.4f}; model minus Kalshi {mean:+.4f} ({low:+.4f} to {high:+.4f})"
        )
    return 0


def _eval_venues(args: argparse.Namespace) -> int:
    """The model beside the Kalshi and Polymarket prices at round breaks of the hold-out."""
    _, holdout, _, holdout_start, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    prints, _, _, _ = _venue_tapes(args)
    timed = attach_venue_prices(
        holdout,
        pl.read_parquet(args.processed / "round_times.parquet"),
        prints,
        args.offsets,
        window=timedelta(seconds=args.window),
    )
    print(
        f"hold-out from {holdout_start!s}: {timed.height} checkpoints have a trustworthy "
        f"end-of-round time. Prices: volume-weighted trades over the {args.window:g} s "
        "ending at the given offset from the bell."
    )
    for offset in args.offsets:
        columns = {"model": "p_stack"} | {v: venue_column(v, offset) for v in VENUES}
        priced = timed.drop_nulls([columns[v] for v in VENUES])
        if priced.height == 0:
            print(f"\nbell {offset:+d} s: no checkpoint has a price on both venues")
            continue
        counts = ", ".join(f"{v} {timed[columns[v]].is_not_null().sum()}" for v in VENUES)
        print(
            f"\nbell {offset:+d} s: priced on {counts}; on both, {priced.height} checkpoints "
            f"of {priced['fight_id'].n_unique()} fights ({priced['event_date'].min()!s} to "
            f"{priced['event_date'].max()!s})"
        )
        scores = pl.concat(
            [
                priced.select(
                    source=pl.lit(label), accuracy=accuracy(column), log_loss=log_loss(column)
                )
                for label, column in columns.items()
            ]
        )
        same = priced.select(all_agree(list(columns.values())).mean()).item()
        with pl.Config(float_precision=3, tbl_hide_dataframe_shape=True, tbl_width_chars=120):
            print(scores)
            print(agreement(priced, columns))
        print(f"all three pick the same fighter at {same:.1%} of these checkpoints")
        for first, second in (
            ("polymarket", "kalshi"),
            ("model", "kalshi"),
            ("model", "polymarket"),
        ):
            print(f"  {first} minus {second}: {_gap_text(priced, columns[first], columns[second])}")
    return 0


def _eval_fight(args: argparse.Namespace) -> int:
    """One fight, round by round: the model beside the Kalshi and Polymarket prices."""
    _, holdout, _, holdout_start, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    fights = pl.read_parquet(args.processed / "fights.parquet").filter(
        pl.col("event_date") >= holdout_start
    )
    wanted = [normalise_name(word) for word in args.names]
    bouts = [
        normalise_name(f"{row['fighter_a']} {row['fighter_b']}")
        for row in fights.select("fighter_a", "fighter_b").iter_rows(named=True)
    ]
    matches = fights.filter(
        pl.Series([all(word in bout for word in wanted) for bout in bouts], dtype=pl.Boolean)
    )
    if args.date is not None:
        matches = matches.filter(pl.col("event_date") == args.date)
    if matches.height == 0:
        print(f"no fight since {holdout_start!s} matches {' '.join(args.names)!r}")
        return 1
    fight = matches.sort("event_date").row(-1, named=True)
    if matches.height > 1:
        print(f"{matches.height} fights match; showing the most recent (use --date to choose)")

    prints, _, kalshi_links, _ = _venue_tapes(args)
    name_a, name_b = fight["fighter_a"], fight["fighter_b"]
    print(
        f"{name_a} vs {name_b}, {fight['event']}, {fight['event_date']!s} "
        f"({fight['scheduled_rounds']} rounds scheduled)"
    )
    header = f"{'P(' + name_a + ' wins)':34}{'model':>9}{'Kalshi':>9}{'Polymarket':>12}"
    print(header)

    def cell(value: float | None, width: int) -> str:
        return f"{'-' if value is None else format(value, '.3f'):>{width}}"

    cutoff = kalshi_links.filter(pl.col("fight_id") == fight["fight_id"])
    before: dict[str, float | None] = {venue: None for venue in VENUES}
    if cutoff.height and cutoff["cutoff_ts"][0] is not None:
        priced = prefight_prices(cutoff.select("fight_id", ts="cutoff_ts"), prints)
        before = {venue: priced[f"p_{venue}_prefight"][0] for venue in VENUES}
    print(
        f"{'before the fight (model: its prior)':34}{cell(fight['prior'], 9)}"
        f"{cell(before['kalshi'], 9)}{cell(before['polymarket'], 12)}"
    )
    scored = holdout.filter(pl.col("fight_id") == fight["fight_id"])
    timed = attach_venue_prices(
        scored,
        pl.read_parquet(args.processed / "round_times.parquet"),
        prints,
        [args.offset],
        window=timedelta(seconds=args.window),
    )
    timeline = fight_timeline(timed, args.offset)
    for row in timeline:
        label = f"after round {row['after_round']} (bell {args.offset:+d} s)"
        print(
            f"{label:34}{cell(row['model'], 9)}{cell(row['kalshi'], 9)}"
            f"{cell(row['polymarket'], 12)}"
        )
    if not timeline:
        reason = (
            "it has no round break with a winner still to come"
            if scored.height == 0
            else "its end-of-round times were not logged"
        )
        print(f"no in-fight rows: {reason}")
    winner = {"a": name_a, "b": name_b}.get(fight["outcome"], fight["outcome"])
    print(f"result: {winner}, {fight['method']}, round {fight['end_round']}")
    for row in timeline:
        picks = {
            source: (name_a if value > 0.5 else name_b)
            for source, value in (
                ("model", row["model"]),
                ("Kalshi", row["kalshi"]),
                ("Polymarket", row["polymarket"]),
            )
            if value is not None
        }
        verdict = ", ".join(
            f"{source} {name}{'' if name == winner else ' (wrong)'}"
            for source, name in picks.items()
        )
        print(f"  picks after round {row['after_round']}: {verdict}")
    return 0


def _outlier_line(label: str, summary: dict[str, object]) -> str:
    if not summary["traded"]:
        return f"  {label:28} {summary['signals']} signals, none filled"
    interval = (
        f" (95% {summary['pnl_low']:+,.0f} to {summary['pnl_high']:+,.0f})"
        if summary["pnl_low"] is not None
        else " (too few fights for an interval)"
    )
    return (
        f"  {label:28} {summary['signals']} signals, {summary['traded']} filled in "
        f"{summary['fights']} fights, {summary['winners']} profitable; paid "
        f"${summary['cost']:,.0f} incl. ${summary['fees']:,.2f} fees; profit "
        f"${summary['pnl']:+,.2f}{interval}, {summary['return_on_cost']:+.1%} on cost"
    )


def _eval_outlier(args: argparse.Namespace) -> int:
    """Paper trades where the model and one venue agree and the other is the outlier."""
    _, holdout, _, holdout_start, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    prints, asks, _, _ = _venue_tapes(args)
    timed = attach_venue_prices(
        holdout, pl.read_parquet(args.processed / "round_times.parquet"), prints, []
    )
    base = outlier.Settings(
        close=args.close,
        far=args.far,
        stake=args.stake,
        latency_s=args.latency,
        fill_window_s=args.fill_window,
        slippage=args.slippage,
        max_price_age_s=args.max_age,
    )
    looks = outlier.scan(timed, prints, base)
    breaks = looks.select("fight_id", "after_round").unique().height
    print(
        f"hold-out from {holdout_start!s}: {breaks} round breaks of "
        f"{looks['fight_id'].n_unique()} fights have a fresh price on both venues at some "
        f"look ({looks.height} looks, every 10 s from the bell to the next round)"
    )
    print(
        f"rule: the model within {args.close:.2f} of one venue and at least {args.far:.2f} from "
        f"the other. ${args.stake:,.0f} on the far venue, hedged contract for contract on "
        f"the near one; {args.latency:g} s latency, fills for {args.fill_window:g} s up to "
        f"{args.slippage:.2f} above the price seen, taker fees, held to settlement. Paper only."
    )
    trades = outlier.simulate(timed, prints, asks, base)
    if trades.height:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        trades.write_csv(args.out)
        shown = trades.select(
            "fight_id", "after_round", "look_s", pl.col("^p_(model|kalshi|polymarket)$").round(3),
            "far_venue", "side", "a_won", "far_contracts", pl.col("far_price").round(3),
            pl.col("far_pnl").round(2), "near_contracts", pl.col("near_price").round(3),
            pl.col("near_pnl").round(2),
        )  # fmt: skip
        with pl.Config(
            tbl_rows=60, tbl_cols=16, tbl_width_chars=220, tbl_hide_dataframe_shape=True
        ):
            print(shown)
        print(f"every signal is saved to {args.out}")
    print("\nmodel-and-one-venue rule:")
    print(_outlier_line("far venue only (directional)", outlier.summarise(trades, ["far"])))
    print(_outlier_line("with the hedge (pair)", outlier.summarise(trades, ["far", "near"])))

    print("\ncomparisons, same execution:")
    against = outlier.simulate(timed, prints, asks, replace(base, rule=outlier.MODEL))
    print(_outlier_line("model against Kalshi alone", outlier.summarise(against, ["far"])))
    for far in sorted({args.far, *args.grid_far}):
        apart = outlier.simulate(timed, prints, asks, replace(base, rule=outlier.GAP, far=far))
        label = f"venues {far:.2f} apart, no model"
        print(_outlier_line(f"{label}: pair", outlier.summarise(apart, ["far", "near"])))

    print("\nsensitivity of the rule (profit with a 95% interval where five fights traded):")
    for close in args.grid_close:
        for far in args.grid_far:
            if close >= far:
                continue
            grid = outlier.simulate(timed, prints, asks, replace(base, close=close, far=far))
            one, pair = outlier.summarise(grid, ["far"]), outlier.summarise(grid, ["far", "near"])

            def money(summary: dict[str, object]) -> str:
                if summary["pnl_low"] is None:
                    return f"${summary['pnl']:+,.0f}"
                return (
                    f"${summary['pnl']:+,.0f} ({summary['pnl_low']:+,.0f} to "
                    f"{summary['pnl_high']:+,.0f})"
                )

            print(
                f"  close {close:.2f}, far {far:.2f}: {one['signals']:3} signals, "
                f"{one['traded']:3} filled; directional {money(one)}; pair {money(pair)}"
            )
    return 0


def _pattern_line(label: str, summary: dict[str, object]) -> str:
    if not summary["bets"]:
        return f"  {label:44} no bets"
    interval = (
        f" ({summary['low']:+.1%} to {summary['high']:+.1%})"
        if summary["low"] is not None
        else " (too few fights for an interval)"
    )
    return (
        f"  {label:44} {summary['bets']:4} bets in {summary['fights']:3} fights, paid "
        f"${summary['cost']:8,.0f}, profit ${summary['pnl']:+8,.0f}, "
        f"{summary['return']:+.1%}{interval}"
    )


def _eval_dashboard(args: argparse.Namespace) -> int:
    """The model run against past fights beside both venues' live prices, as one HTML page."""
    from fightprob.eval import dashboard

    _, holdout, _, holdout_start, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    prints, asks, kalshi_links, polymarket_links = _venue_tapes(args)
    round_times = pl.read_parquet(args.processed / "round_times.parquet")
    listed = pl.concat([kalshi_links.select("fight_id"), polymarket_links.select("fight_id")])
    fights = (
        pl.read_parquet(args.processed / "fights.parquet")
        .filter(pl.col("event_date") >= args.since)
        .join(listed.unique(), on="fight_id", how="semi")
    )
    shown = holdout.join(fights.select("fight_id"), on="fight_id", how="semi")
    timed = attach_venue_prices(shown, round_times, prints, [args.offset])
    columns = {venue: venue_column(venue, args.offset) for venue in VENUES}
    placed = {}
    for venue in VENUES:
        settings = outlier.Settings(
            rule=outlier.MODEL, against=venue, close=0.0, far=args.min_gap, stake=args.stake
        )
        placed[venue] = patterns.bets(
            attach_venue_prices(shown, round_times, prints, []),
            {venue: prints[venue]},
            {venue: asks[venue]},
            settings,
        )
    windows = dashboard.fight_windows(fights, round_times)
    paths = {venue: dashboard.price_paths(prints[venue], windows) for venue in VENUES}
    video = (
        dashboard.video_rounds(
            pl.read_csv(args.moves),
            pl.read_csv(args.split),
            pl.read_parquet(args.processed / "live_fights.parquet"),
        )
        if args.moves.exists() and args.split.exists()
        else {}
    )
    model = "stack" + (
        f", base models refitted every {args.refit_months} months" if args.refit_months else ""
    )
    payload = {
        "made": dashboard.made_at(),
        "model": model,
        "holdout_from": str(holdout_start),
        "since": str(args.since),
        "offset_s": args.offset,
        "min_gap": args.min_gap,
        "stake": args.stake,
        "scores": {
            "both": dashboard.scores(
                timed,
                {
                    "Model": "p_stack",
                    "Kalshi": columns["kalshi"],
                    "Polymarket": columns["polymarket"],
                },
            ),
            "kalshi": dashboard.scores(timed, {"Model": "p_stack", "Kalshi": columns["kalshi"]}),
        },
        "by_round": dashboard.scores_by_round(
            timed,
            {"Model": "p_stack", "Kalshi": columns["kalshi"], "Polymarket": columns["polymarket"]},
        ),
        "calibration": {
            label: dashboard.calibration(
                timed.drop_nulls([columns["kalshi"], columns["polymarket"]]),
                column,
                [0.5, 0.6, 0.7, 0.8, 0.9, 1.0001],
            )
            for label, column in (
                ("Model", "p_stack"),
                ("Kalshi", columns["kalshi"]),
                ("Polymarket", columns["polymarket"]),
            )
        },
        "bets": {venue: dashboard.bet_summary(placed[venue]) for venue in VENUES},
        "fights": dashboard.fight_entries(
            fights, round_times, shown, timed, paths, placed, args.offset, video
        ),
    }
    page = dashboard.render(payload)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(page, encoding="utf-8")
    both = payload["scores"]["both"]
    print(
        f"{len(payload['fights'])} fights since {args.since}; {both[0]['checkpoints']} round "
        f"breaks priced on both venues; {sum(p.height for p in placed.values())} paper bets"
    )
    print(f"wrote {args.out} ({len(page) / 1e6:.1f} MB); open it in a browser")
    return 0


def _eval_strategies(args: argparse.Namespace) -> int:
    """Paper trading rules on both venues' tapes: chosen on earlier fights, scored on later."""
    from fightprob.eval import strategies as st

    prints, asks, _, _ = _venue_tapes(args)
    prints["polymarket"] = st.shift(prints["polymarket"], args.shift)
    asks["polymarket"] = st.shift(asks["polymarket"], args.shift)
    fights = pl.read_parquet(args.processed / "fights.parquet")
    round_times = pl.read_parquet(args.processed / "round_times.parquet")
    windows = st.fight_windows(round_times, fights)
    grids = {venue: st.seconds_grid(prints[venue], windows) for venue in st.VENUES}
    print(f"Polymarket times moved {args.shift:g} s earlier; split at {args.split!s}")
    lags = st.lead_lag(grids, (-10, -6, -4, -2, -1, 0, 1, 2, 4, 6, 10))
    print(
        "Kalshi's 5-s changes against Polymarket's that many seconds later (a peak at a "
        "positive lag means Kalshi moves first):"
    )
    print(
        "  "
        + "  ".join(f"{r['lag_s']:+d}s {r['correlation']:.2f}" for r in lags.iter_rows(named=True))
    )

    actions = pl.read_parquet(args.processed / "actions.parquet")
    moments = st.event_moments(actions, round_times)
    holdout = pl.read_parquet(args.processed / "holdout_scored.parquet")
    timed = attach_venue_prices(holdout, round_times, prints, [30]).with_columns(
        ts=(pl.col("bell_ts") + timedelta(seconds=30)).dt.truncate("1s")
    )
    columns = {venue: venue_column(venue, 30) for venue in st.VENUES}
    rows = []
    for name, signals in st.rule_grid(grids, moments, timed, columns).items():
        placed = st.execute(signals, asks, grids, windows)
        for part, chosen in (
            ("earlier", pl.col("event_date") < args.split),
            ("later", pl.col("event_date") >= args.split),
        ):
            frame = placed.filter(chosen) if placed.height else placed
            rows.append({"rule": name, "part": part, "signals": len(signals), **st.summary(frame)})
    results = pl.DataFrame(rows, infer_schema_length=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    results.write_csv(args.out)

    def pct(value: Any) -> str:
        return "    -" if value is None else f"{100 * value:+5.1f}"

    print(
        f"\nbest setting of each rule on fights before {args.split!s}, and the same setting "
        "on later fights. Return on money paid [95%]; m60/m300: price one and five minutes "
        "after the fill minus price and fee paid, cents per contract"
    )
    for row in st.pick(results).iter_rows(named=True):
        print(
            f"  {row['rule'][:44]:44} earlier {row['bets']:4d} bets {pct(row['return'])}% "
            f"m60 {pct(row.get('markout_60'))}c | later {row['bets_later'] or 0:4d} bets "
            f"{pct(row['return_later'])}% [{pct(row['low_later'])},{pct(row['high_later'])}] "
            f"m60 {pct(row.get('markout_60_later'))}c "
            f"[{pct(row.get('markout_60_low_later'))},{pct(row.get('markout_60_high_later'))}] "
            f"m300 {pct(row.get('markout_300_later'))}c"
        )
    print(f"every rule and setting is saved to {args.out}")
    return 0


def _eval_distance(args: argparse.Namespace) -> int:
    """The model's chance a fight goes the distance, against Kalshi's distance market."""
    from fightprob.eval import distance as dist
    from fightprob.eval import strategies as st
    from fightprob.eval.market import attach_prices, timed_checkpoints
    from fightprob.markets.inplay import price_from_prints

    links = dist.link_markets(
        load_markets(args.kalshi, dist.SERIES),
        pl.read_parquet(args.processed / "kalshi_fights.parquet"),
    )
    trades = load_trades(args.kalshi, dist.SERIES)
    prints, offers = dist.prints(trades, links), dist.asks(trades, links)
    fights = pl.read_parquet(args.processed / "fights.parquet")
    round_times = pl.read_parquet(args.processed / "round_times.parquet")
    settled = dist.outcomes(fights, round_times).join(
        prints.select("fight_id").unique(), on="fight_id", how="semi"
    )
    print(f"{links.height} distance markets linked to fights; {settled.height} of them ended")

    _, holdout, _, _, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    scored = holdout.drop("a_won").join(settled.select("fight_id", a_won="a_won"), on="fight_id")
    timed = attach_prices(
        timed_checkpoints(scored, round_times, plausible_rounds=True),
        prints,
        [args.offset],
        venue="distance",
    )
    timed = timed.rename({venue_column("distance", args.offset): "p_market"}).with_columns(
        ts=(pl.col("bell_ts") + timedelta(seconds=args.offset)).dt.truncate("1s")
    )
    priced = timed.drop_nulls("p_market")
    parts = (
        ("earlier", pl.col("event_date") < args.split),
        ("later", pl.col("event_date") >= args.split),
    )
    print(
        f"{priced.height} round breaks of {priced['fight_id'].n_unique()} fights with a "
        f"distance price {args.offset} s after the bell; split at {args.split!s}"
    )
    for part, chosen in parts:
        frame = priced.filter(chosen)
        if frame.height:
            got = frame.select(
                accuracy("p_distance"), accuracy("p_market").alias("market"),
                log_loss("p_distance").alias("ll_model"), log_loss("p_market").alias("ll_market"),
            ).row(0)  # fmt: skip
            print(
                f"  {part:7} {frame.height:4d} breaks: correct calls model {100 * got[0]:.1f}% "
                f"market {100 * got[1]:.1f}%; log-loss model {got[2]:.3f} market {got[3]:.3f}"
            )

    first = round_times.filter(pl.col("round") == 1).select("fight_id", "start_ts")
    before = settled.join(first, on="fight_id").select(
        "fight_id", "a_won", ts=pl.col("start_ts") - timedelta(minutes=5)
    )
    pre = before.join(
        price_from_prints(
            prints, before.select("fight_id", "ts"), window=timedelta(minutes=60),
            max_staleness=timedelta(minutes=60),
        ).select("fight_id", "p_market"),
        on="fight_id",
    )  # fmt: skip
    for label, frame, price in (
        ("before the fight, market", pre, "p_market"),
        ("at round breaks, market", priced, "p_market"),
        ("at round breaks, model", priced, "p_distance"),
    ):
        table = dist.calibration(frame, price, "a_won")
        cells = "  ".join(
            f"{row['price']:.2f}->{row['went']:.2f} ({row['n']})"
            for row in table.iter_rows(named=True)
        )
        print(f"  went the distance by price, {label}: {cells}")

    grid = st.seconds_grid(prints, settled.with_columns(pl.col("end_ts") + timedelta(minutes=10)))
    rows = []
    for gap in (None, 0.05, 0.10, 0.15, 0.20):
        found = dist.signals(priced, gap=-1.0 if gap is None else gap)
        name = "every break" if gap is None else f"model {gap:.2f} above"
        placed = st.execute(found, {"kalshi": offers}, {"kalshi": grid}, settled)
        capped = dist.capped_takes(found, offers, settled, cap=args.cap)
        for part, chosen in parts:
            for kind, frame in (
                ("$100 within 20 s", placed),
                (f"up to ${args.cap:,.0f} within 5 min", capped),
            ):
                result = st.summary(frame.filter(chosen) if frame.height else frame)
                rows.append({"rule": name, "stake": kind, "part": part, **result})
    table = pl.DataFrame(rows, infer_schema_length=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out)

    def pct(value: Any) -> str:
        return "    -" if value is None else f"{100 * value:+5.1f}"

    print('buying "goes the distance", taker fees, held to settlement; return [95%, by fight]:')
    for row in table.iter_rows(named=True):
        print(
            f"  {row['rule']:18} {row['stake']:26} {row['part']:7} {row['bets']:4d} bets "
            f"paid ${row['cost']:>8,.0f} profit ${row['pnl']:>+8,.0f} "
            f"{pct(row['return'])}% [{pct(row['low'])},{pct(row['high'])}]"
        )
    print(f"saved to {args.out}")
    return 0


def _eval_rounds(args: argparse.Namespace) -> int:
    """The model's chance a fight ends before round k, against Kalshi's round-of-finish market."""
    from fightprob.eval import distance as dist
    from fightprob.eval import rounds as rnd
    from fightprob.eval import strategies as st
    from fightprob.eval.market import timed_checkpoints
    from fightprob.markets.inplay import price_from_prints
    from fightprob.models.winner import fit_models, refit_starts

    links = rnd.link_markets(
        load_markets(args.kalshi, rnd.SERIES),
        pl.read_parquet(args.processed / "kalshi_fights.parquet"),
    )
    trades = load_trades(args.kalshi, rnd.SERIES)
    fights = pl.read_parquet(args.processed / "fights.parquet")
    rounds = pl.read_parquet(args.processed / "rounds.parquet")
    judges = pl.read_parquet(args.processed / "judge_rounds.parquet")
    round_times = pl.read_parquet(args.processed / "round_times.parquet")
    pool = fights.filter(
        pl.col("method_class").is_in(["decision", "ko_tko", "submission"])
        & pl.col("outcome").is_in(["a", "b"])
    ).join(links.select("fight_id").unique(), on="fight_id", how="semi")
    if pool.height == 0:
        print(
            "no ended fight has a round-of-finish market; "
            "run `kalshi backfill --series KXUFCROUNDS`"
        )
        return 1
    last = pool.select(pl.col("event_date").max()).item()
    starts = refit_starts(args.first_fit, last, args.refit_months)
    parts = []
    for start, end in zip(starts, [*starts[1:], None], strict=True):
        block = pool.filter(pl.col("event_date") >= start)
        block = block if end is None else block.filter(pl.col("event_date") < end)
        if block.height:
            parts.append(rnd.finish_risks(fit_models(fights, rounds, judges, start), block, rounds))
    risks = pl.concat(parts).join(
        pool.select("fight_id", "end_round", "method_class"), on="fight_id"
    )
    print(f"{links.height} round-of-finish markets linked; {risks.height} round breaks scored")

    rows, scored = [], []
    for k in (3, 4, 5):
        market = trades.join(
            links.filter(pl.col("k") == k).select("ticker", "fight_id"), on="ticker"
        )
        if market.height == 0:
            continue
        still_open = pl.col(f"ends_before_{k}").is_not_null() & (pl.col("after_round") <= k - 2)
        checkpoints = risks.filter(still_open).with_columns(
            p_model=pl.col(f"ends_before_{k}"),
            a_won=(pl.col("method_class") != "decision") & (pl.col("end_round") < k),
        )
        timed = timed_checkpoints(checkpoints, round_times, plausible_rounds=True)
        moments = timed.select(
            "fight_id", "after_round", ts=pl.col("bell_ts") + timedelta(seconds=30)
        )
        fresh = price_from_prints(
            dist.prints(market, links), moments, window=timedelta(seconds=15),
            max_staleness=timedelta(seconds=args.fresh),
        )  # fmt: skip
        timed = (
            timed.join(
                fresh.select("fight_id", "after_round", "p_market"), on=["fight_id", "after_round"]
            )
            .drop_nulls("p_market")
            .with_columns(ts=pl.col("bell_ts") + timedelta(seconds=30))
        )
        scored.append(timed.select("fight_id", "event_date", "a_won", "p_model", "p_market"))
        settled = (
            checkpoints.select("fight_id", "event_date", "a_won").unique("fight_id")
            .join(timed.select("fight_id").unique(), on="fight_id", how="semi")
        )  # fmt: skip
        offers = dist.asks(market, links)
        for gap in (0.0, 0.10, 0.20):
            found = [
                {"fight_id": r["fight_id"], "ts": r["ts"].replace(microsecond=0), "venue": "kalshi",
                 "side": "b", "seen": 1 - r["p_market"]}
                for r in timed.iter_rows(named=True) if r["p_market"] - r["p_model"] >= gap
            ]  # fmt: skip
            taken = dist.capped_takes(found, offers, settled, cap=args.cap)
            if taken.height:
                rows.append(taken.with_columns(gap=pl.lit(gap), k=pl.lit(k)))
    every = pl.concat(scored)
    print(
        f"{every.height} round breaks with a {args.fresh:g}-s fresh price; chance it ends before "
        "round k, by the market's price -> how often it did (model's mean):"
    )
    table = (
        every.with_columns(bucket=(pl.col("p_market") / 0.2).floor() * 0.2)
        .group_by("bucket")
        .agg(
            n=pl.len(),
            market=pl.col("p_market").mean(),
            model=pl.col("p_model").mean(),
            went=pl.col("a_won").cast(pl.Float64).mean(),
        )  # fmt: skip
        .sort("bucket")
    )
    for row in table.iter_rows(named=True):
        print(
            f"  {row['market']:.2f} -> {row['went']:.2f} "
            f"({row['n']} breaks; model {row['model']:.2f})"
        )
    placed = pl.concat(rows) if rows else pl.DataFrame()
    print(
        'buying "the fight lasts" where the model gives a finish less than the price, '
        f"up to ${args.cap:,.0f} a signal within 5 min:"
    )
    for gap in (0.0, 0.10, 0.20):
        for part, chosen in (
            ("earlier", pl.col("event_date") < args.split),
            ("later", pl.col("event_date") >= args.split),
        ):
            frame = placed.filter((pl.col("gap") == gap) & chosen) if placed.height else placed
            result = st.summary(frame)
            if result["bets"]:
                print(
                    f"  model {gap:.2f} below, {part:7}: {result['bets']:3d} signals filled, paid "
                    f"${result['cost']:,.0f}, profit ${result['pnl']:+,.0f}, "
                    f"{100 * result['return']:+.1f}% [{100 * (result['low'] or 0):+.1f}, "
                    f"{100 * (result['high'] or 0):+.1f}]"
                )
    return 0


def _eval_method(args: argparse.Namespace) -> int:
    """The model's chance of each way a fight ends, against Kalshi's method-of-victory market."""
    from fightprob.eval import distance as dist
    from fightprob.eval import method as mv
    from fightprob.eval import strategies as st
    from fightprob.eval.market import timed_checkpoints
    from fightprob.markets.inplay import price_from_prints

    markets = load_markets(args.kalshi, mv.SERIES)
    links = mv.link_markets(markets, pl.read_parquet(args.processed / "kalshi_fights.parquet"))
    if links.height == 0:
        print(
            "no method-of-victory market links to a fight; run `kalshi backfill --series KXUFCMOV`"
        )
        return 1
    keyed = mv.by_ticker(links)
    trades = load_trades(args.kalshi, mv.SERIES)
    prints, offers = dist.prints(trades, keyed), dist.asks(trades, keyed)
    round_times = pl.read_parquet(args.processed / "round_times.parquet")
    _, holdout, _, _, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    timed = timed_checkpoints(mv.leg_chances(holdout), round_times, plausible_rounds=True).filter(
        pl.col("after_round") < pl.col("scheduled_rounds")
    )
    legs = timed.select(
        "fight_id", "event_date", "after_round", "decision_a", "decision_b", "finish_a",
        "finish_b", ts=(pl.col("bell_ts") + timedelta(seconds=args.offset)).dt.truncate("1s"),
    ).join(links, on="fight_id").join(mv.settlements(markets), on="ticker")  # fmt: skip
    moments = legs.select("after_round", "ts", fight_id="ticker")

    def priced(staleness: float, name: str) -> pl.DataFrame:
        return price_from_prints(
            prints,
            moments,
            window=timedelta(seconds=15),
            max_staleness=timedelta(seconds=staleness),
        ).select("after_round", ticker="fight_id", **{name: "p_market"})

    legs = mv.leg_model(
        legs.join(priced(args.fresh, "p_market"), on=["ticker", "after_round"], how="left").join(
            priced(args.share_staleness, "p_share"), on=["ticker", "after_round"], how="left"
        )
    )
    quoted = legs.drop_nulls("p_market")
    print(
        f"{links.height} outcomes of {links['fight_id'].n_unique()} fights linked; "
        f"{quoted.height} outcome-checkpoints of {quoted['fight_id'].n_unique()} fights with a "
        f"price traded in the {args.fresh:g} s before {args.offset} s after the bell"
    )
    print("how often each outcome happened, by the market's price (model's mean):")
    for (kind,), frame in sorted(quoted.partition_by("method", as_dict=True).items()):
        table = (
            frame.with_columns(bucket=(pl.col("p_market") / 0.2).floor() * 0.2)
            .group_by("bucket")
            .agg(
                n=pl.len(),
                market=pl.col("p_market").mean(),
                went=pl.col("won").cast(pl.Float64).mean(),
                model=pl.col("p_model").mean(),
            )
            .sort("bucket")
        )
        cells = "  ".join(
            f"{r['market']:.2f}->{r['went']:.2f}"
            + ("" if r["model"] is None else f" ({r['model']:.2f})")
            + f" n={r['n']}"
            for r in table.iter_rows(named=True)
        )
        print(f"  {kind:10} {cells}")

    span = round_times.group_by("fight_id").agg(
        bell_ts=pl.col("start_ts").min(),
        end_ts=pl.max_horizontal("start_ts", "end_ts").max() + timedelta(minutes=10),
    )
    windows = (
        legs.select("ticker", "fight_id", "event_date", a_won="won").unique("ticker")
        .join(span, on="fight_id").drop_nulls(["bell_ts", "end_ts"])
        .drop("fight_id").rename({"ticker": "fight_id"})
    )  # fmt: skip
    settled = windows.select("fight_id", "event_date", "a_won")
    grid = st.seconds_grid(prints.join(windows, on="fight_id", how="semi"), windows)
    fight_of = pl.col("fight_id").replace_strict(
        dict(links.select("ticker", "fight_id").iter_rows())
    )
    decisions = quoted.filter(pl.col("method") == "decision")
    finishes = quoted.filter(pl.col("method").is_in(mv.FINISHES))
    rules = [("decision, yes", "a", decisions, pl.col("p_model") - pl.col("p_market"))]
    rules.append(("finish, no", "b", finishes, pl.col("p_market") - pl.col("p_model")))
    parts = (
        ("earlier", pl.col("event_date") < args.split),
        ("later", pl.col("event_date") >= args.split),
    )
    rows = []
    for name, side, frame, edge in rules:
        for gap in (None, 0.0, 0.05, 0.10, 0.20):
            chosen = frame if gap is None else frame.filter(edge >= gap)
            found = [
                {"fight_id": r["ticker"], "ts": r["ts"], "venue": "kalshi", "side": side,
                 "seen": r["p_market"] if side == "a" else 1 - r["p_market"]}
                for r in chosen.iter_rows(named=True)
            ]  # fmt: skip
            placed = st.execute(found, {"kalshi": offers}, {"kalshi": grid}, windows)
            capped = dist.capped_takes(found, offers, settled, cap=args.cap)
            rule = f"{name}, " + ("every one" if gap is None else f"model {gap:.2f} better")
            for stake, taken in (
                ("$100 within 20 s", placed),
                (f"up to ${args.cap:,.0f} within 5 min", capped),
            ):
                taken = taken.with_columns(fight_id=fight_of) if taken.height else taken
                for part, when in parts:
                    result = st.summary(taken.filter(when) if taken.height else taken)
                    rows.append({"rule": rule, "stake": stake, "part": part, **result})
    table = pl.DataFrame(rows, infer_schema_length=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.write_csv(args.out)

    def pct(value: Any) -> str:
        return "    -" if value is None else f"{100 * value:+5.1f}"

    print("buying an outcome (yes) or against it (no), taker fees, held to settlement; "
          "return [95%, by fight]:")  # fmt: skip
    for row in table.iter_rows(named=True):
        print(
            f"  {row['rule']:32} {row['stake']:26} {row['part']:7} {row['bets']:4d} bets "
            f"paid ${row['cost']:>8,.0f} profit ${row['pnl']:>+8,.0f} "
            f"{pct(row['return'])}% [{pct(row['low'])},{pct(row['high'])}]"
        )
    print(f"saved to {args.out}")
    return 0


def _eval_patterns(args: argparse.Namespace) -> int:
    """Where betting the model against a venue paid, and whether it held on later fights."""
    _, holdout, _, _, _ = _score_holdout(
        args.processed, args.holdout, args.stack_start, refit_months=args.refit_months
    )
    prints, asks, _, _ = _venue_tapes(args)
    timed = attach_venue_prices(
        holdout, pl.read_parquet(args.processed / "round_times.parquet"), prints, []
    )
    settings = outlier.Settings(
        rule=outlier.MODEL, against=args.venue, close=0.0, far=args.min_gap, stake=args.stake
    )
    placed = patterns.bets(
        timed, {args.venue: prints[args.venue]}, {args.venue: asks[args.venue]}, settings
    )
    earlier, later = patterns.split(placed, args.split)
    print(
        f"one paper bet of ${args.stake:,.0f} on the model's side at {args.venue} at every "
        f"round break where they differ by {args.min_gap:.2f} or more; taker fees, held to "
        "settlement. Returns are profit over money paid, 95% intervals from resampling fights."
    )
    print(_pattern_line("every bet", patterns.result(placed)))
    print(_pattern_line(f"  on fights before {args.split!s}", patterns.result(earlier)))
    print(_pattern_line(f"  on fights from {args.split!s}", patterns.result(later)))
    spread = patterns.concentration(placed)
    print(
        f"  {spread['share_won']:.0%} of bets won. The {spread['top']} best bets made "
        f"${spread['top_pnl']:,.0f} against ${spread['total_pnl']:+,.0f} in all, each bought "
        f"at {spread['cheapest_top_price']:.2f} or less."
    )

    table = patterns.by_trait(earlier)
    print(f"\nearlier fights (before {args.split!s}), by what was known when the bet was placed:")
    for row in table.iter_rows(named=True):
        print(_pattern_line(f"{row['trait']}: {row['group']}", row))
    loose = patterns.winners(table, min_bets=args.min_bets, clear=False)
    chosen = patterns.winners(table, min_bets=args.min_bets)
    print(
        f"\n{len(loose)} of {table.height} groups made money on the earlier fights; "
        f"{len(chosen)} did so with an interval above zero. Those, on the later fights:"
    )
    for trait, group in chosen:
        print(
            _pattern_line(
                f"{trait}: {group}", patterns.result(later.filter(pl.col(trait) == group))
            )
        )
    if len(chosen) > 1:
        together = patterns.matching(later, chosen, every=True)
        print(_pattern_line("all of them at once", patterns.result(together)))

    print("\nthe model's own scorecard leader against the fighter it has behind:")
    for label, part in (("earlier", earlier), ("later", later), ("all", placed)):
        for group in ("backs its leader", "backs the one behind"):
            chunk = part.filter(pl.col("scorecard") == group)
            print(_pattern_line(f"{label}: {group}", patterns.result(chunk)))
    print("\nstated beforehand: a round to go, the model's scorecard leader is not the favourite:")
    for label, part in (("earlier", earlier), ("later", later)):
        print(_pattern_line(label, patterns.result(part.filter(pl.col("banked_rounds")))))
    if placed.height:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        placed.write_csv(args.out)
        print(f"\nevery bet is saved to {args.out}")
    return 0


def _corpus_urls(args: argparse.Namespace) -> int:
    """Print one watch URL per manifest row, for the user's own download step."""
    manifest = pl.read_csv(args.manifest)
    if args.tier:
        manifest = manifest.filter(pl.col("tier") == args.tier)
    for video_id in manifest["video_id"].head(args.limit or manifest.height):
        print(f"https://www.youtube.com/watch?v={video_id}")
    return 0


def _corpus_list(args: argparse.Namespace) -> int:
    print(f"{save_listings(args.listings)} unique videos listed in {args.listings}")
    return 0


def _corpus_build(args: argparse.Namespace) -> int:
    fights = pl.read_parquet(args.processed / "fights.parquet")
    matched = match_listings(read_listings(args.listings), fights)
    chosen = select_corpus(matched, fights, target=args.target)
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    chosen.write_csv(args.manifest)
    hours = chosen["duration_s"].sum() / 3600
    print(f"{matched.height} fights have a full-fight upload; {chosen.height} selected")
    print(f"{hours:.0f} hours of video, manifest written to {args.manifest}")
    with pl.Config(tbl_rows=12):
        print(chosen.group_by("tier", "method_class").len().sort("tier", "method_class"))
    return 0


def _data_fetch(args: argparse.Namespace) -> int:
    fetch_raw(args.raw)
    return 0


def _data_crawl_live(args: argparse.Namespace) -> int:
    feed = LiveFeed()
    try:
        summary = crawl(
            feed, args.raw / "ufc_live", first_event=args.first_event, last_event=args.last_event
        )
    finally:
        feed.close()
    print(
        f"{summary.events_saved} events saved, {summary.events_cached} already on disk, "
        f"{summary.events_missing} ids without a finished event, "
        f"{summary.fights_saved} fights saved, {feed.requests_made} requests"
    )
    return 0


def _data_build(args: argparse.Namespace) -> int:
    for name, value in build_tables(args.raw, args.out, args.kalshi).items():
        print(f"{name:32} {value}")
    return 0


def _kalshi_backfill(args: argparse.Namespace) -> int:
    client = KalshiPublic()
    try:
        summary = backfill_series(
            client, args.series, args.out, limit=args.limit, refresh=args.refresh
        )
    finally:
        client.close()
    print(
        f"{args.series}: {summary.events_seen} events seen, {summary.events_written} written, "
        f"{summary.events_skipped} already on disk, {summary.trades_written} trades, "
        f"{client.requests_made} requests"
    )
    return 0


def _polymarket_backfill(args: argparse.Namespace) -> int:
    client = PolymarketPublic()
    try:
        written, trades = polymarket_tape.backfill(
            client, args.out, limit=args.limit, refresh=args.refresh
        )
    finally:
        client.close()
    print(f"{written} fights written, {trades:,} trades, {client.requests_made} requests")
    return 0


def _kalshi_verify(args: argparse.Namespace) -> int:
    """Check that volume summed from the tape matches the exchange's published volume.

    A few archived markets are missing a handful of trades, so a market fails only when
    the tape exceeds the published figure or falls short by more than the tolerance.
    """
    markets = load_markets(args.out, args.series)
    report = reconcile_volume(markets, load_trades(args.out, args.series)).with_columns(
        relative=pl.col("diff_e2") / pl.col("volume_e2").clip(lower_bound=1)
    )
    inexact = report.filter(pl.col("diff_e2") != 0)
    failed = report.filter((pl.col("diff_e2") > 0) | (pl.col("relative") < -args.tolerance))
    totals = report.select(
        published=pl.col("volume_e2").sum().cast(pl.Float64),
        tape=pl.col("tape_volume_e2").sum().cast(pl.Float64),
        trades=pl.col("trade_count").sum().cast(pl.Int64),
        worst=pl.col("relative").min().fill_null(0.0),
    ).row(0, named=True)
    overall = (totals["tape"] - totals["published"]) / max(totals["published"], 1.0)
    print(
        f"{args.series}: {report.height} markets, {totals['trades']:,} trades, "
        f"{totals['published'] / COUNT_SCALE:,.0f} contracts published"
    )
    print(
        f"exact match: {report.height - inexact.height} markets; tape short: {inexact.height} "
        f"(worst {totals['worst']:.4%}); overall gap {overall:.5%}; "
        f"outside tolerance: {failed.height}"
    )
    if failed.height:
        with pl.Config(tbl_rows=20, tbl_width_chars=120):
            print(failed.sort("relative").head(20))
    return 1 if failed.height else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="fightprob")
    groups = parser.add_subparsers(dest="group", required=True)

    kalshi = groups.add_parser("kalshi", help="Kalshi public market data")
    commands = kalshi.add_subparsers(dest="command", required=True)

    backfill = commands.add_parser("backfill", help="download a series' trade tape to Parquet")
    backfill.add_argument("--series", default="KXUFCFIGHT")
    backfill.add_argument("--out", type=Path, default=DEFAULT_KALSHI_DIR)
    backfill.add_argument("--limit", type=int, help="only the N most recent events")
    backfill.add_argument("--refresh", action="store_true", help="re-download events on disk")
    backfill.set_defaults(func=_kalshi_backfill)

    verify = commands.add_parser("verify", help="reconcile tape volume with published volume")
    verify.add_argument("--series", default="KXUFCFIGHT")
    verify.add_argument("--out", type=Path, default=DEFAULT_KALSHI_DIR)
    verify.add_argument("--tolerance", type=float, default=0.005, help="allowed shortfall")
    verify.set_defaults(func=_kalshi_verify)

    poly = groups.add_parser("polymarket", help="Polymarket public market data")
    poly_commands = poly.add_subparsers(dest="command", required=True)
    poly_backfill = poly_commands.add_parser("backfill", help="save closed fights' trade prints")
    poly_backfill.add_argument("--out", type=Path, default=DEFAULT_POLYMARKET_DIR)
    poly_backfill.add_argument("--limit", type=int, help="only the N most recent fights")
    poly_backfill.add_argument("--refresh", action="store_true", help="re-download fights on disk")
    poly_backfill.set_defaults(func=_polymarket_backfill)

    data = groups.add_parser("data", help="fight statistics, scorecards and odds")
    data_commands = data.add_subparsers(dest="command", required=True)

    fetch = data_commands.add_parser("fetch", help="download the pinned raw files")
    fetch.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    fetch.set_defaults(func=_data_fetch)

    live = data_commands.add_parser("crawl-live", help="save UFC's live-stats feed (scorecards)")
    live.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    live.add_argument("--first-event", type=int, default=1)
    live.add_argument("--last-event", type=int, default=DEFAULT_LAST_EVENT)
    live.set_defaults(func=_data_crawl_live)

    build = data_commands.add_parser("build", help="build the processed tables")
    build.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    build.add_argument("--out", type=Path, default=DEFAULT_PROCESSED_DIR)
    build.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI_DIR)
    build.set_defaults(func=_data_build)

    evaluation = groups.add_parser("eval", help="accuracy at fixed checkpoints")
    eval_commands = evaluation.add_subparsers(dest="command", required=True)
    baselines = eval_commands.add_parser("baselines", help="score the baselines to beat")
    baselines.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    baselines.add_argument("--holdout", type=int, default=1000, help="most recent N fights")
    baselines.set_defaults(func=_eval_baselines)

    refit_help = "refit the base models before each block of this many months of the hold-out"
    model_eval = eval_commands.add_parser("model", help="walk-forward test of the winner model")
    model_eval.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    model_eval.add_argument("--holdout", type=int, default=1000, help="most recent N fights")
    model_eval.add_argument(
        "--stack-start",
        type=date.fromisoformat,
        default=date(2021, 1, 1),
        help="start of the validation stretch that also fits the stack",
    )
    model_eval.add_argument("--profiles", action="store_true", help="add fighter profiles")
    model_eval.add_argument("--positions", action="store_true", help="add position-time stats")
    model_eval.add_argument(
        "--context",
        nargs="*",
        default=[],
        choices=CONTEXT_GROUPS,
        help="add pre-fight context: method-of-victory prices, age and reach, division",
    )
    model_eval.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    model_eval.add_argument("--refit-months", type=int, help=refit_help)
    model_eval.set_defaults(func=_eval_model)

    ablation_eval = eval_commands.add_parser(
        "ablation", help="the winner model taken apart: each set of its base models on the hold-out"
    )
    ablation_eval.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    ablation_eval.add_argument("--holdout", type=int, default=1000, help="most recent N fights")
    ablation_eval.add_argument(
        "--stack-start", type=date.fromisoformat, default=date(2021, 1, 1),
        help="start of the validation stretch that fits the stacks",
    )  # fmt: skip
    ablation_eval.set_defaults(func=_eval_ablation)

    market_eval = eval_commands.add_parser(
        "market", help="the winner model against the live Kalshi price at round breaks"
    )
    market_eval.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    market_eval.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI_DIR)
    market_eval.add_argument("--holdout", type=int, default=1000, help="most recent N fights")
    market_eval.add_argument("--stack-start", type=date.fromisoformat, default=date(2021, 1, 1))
    market_eval.add_argument(
        "--offsets",
        type=int,
        nargs="+",
        default=[-60, 0, 30, 60],
        help="seconds from the end-of-round bell at which the price is read",
    )
    market_eval.add_argument("--window", type=float, default=15.0, help="averaging window, s")
    market_eval.add_argument("--refit-months", type=int, help=refit_help)
    market_eval.add_argument(
        "--anchor-from",
        type=date.fromisoformat,
        help="also fit a combination of price and model before this date and score it after",
    )
    market_eval.set_defaults(func=_eval_market)

    inround_eval = eval_commands.add_parser(
        "inround", help="the in-round model against the last break's reading and Kalshi's price"
    )
    inround_eval.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    inround_eval.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI_DIR)
    inround_eval.add_argument(
        "--fit-from", type=date.fromisoformat, default=date(2019, 1, 1),
        help="first day of the moments the in-round model is fitted on",
    )  # fmt: skip
    inround_eval.add_argument(
        "--split", type=date.fromisoformat, default=date(2025, 5, 1),
        help="models are fitted on fights before this day and score the days from it",
    )  # fmt: skip
    inround_eval.add_argument(
        "--last", type=date.fromisoformat, default=date(2026, 10, 10),
        help="last day scored (default: the last card the model knockout used, so that the "
        "cards after it stay a forward test)",
    )  # fmt: skip
    inround_eval.set_defaults(func=_eval_inround)

    def venue_arguments(command: argparse.ArgumentParser) -> None:
        command.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
        command.add_argument("--kalshi", type=Path, default=DEFAULT_KALSHI_DIR)
        command.add_argument("--polymarket", type=Path, default=DEFAULT_POLYMARKET_DIR)
        command.add_argument("--holdout", type=int, default=1000, help="most recent N fights")
        command.add_argument("--stack-start", type=date.fromisoformat, default=date(2021, 1, 1))
        command.add_argument("--refit-months", type=int, help=refit_help)

    venues_eval = eval_commands.add_parser(
        "venues", help="the model beside the Kalshi and Polymarket prices at round breaks"
    )
    venue_arguments(venues_eval)
    venues_eval.add_argument("--offsets", type=int, nargs="+", default=[0, 30, 60])
    venues_eval.add_argument("--window", type=float, default=15.0, help="averaging window, s")
    venues_eval.set_defaults(func=_eval_venues)

    fight_eval = eval_commands.add_parser(
        "fight", help="one fight round by round: model, Kalshi and Polymarket"
    )
    fight_eval.add_argument("names", nargs="+", help="words from the two fighters' names")
    fight_eval.add_argument("--date", type=date.fromisoformat, help="event date, if ambiguous")
    venue_arguments(fight_eval)
    fight_eval.add_argument("--offset", type=int, default=30, help="seconds after the bell")
    fight_eval.add_argument("--window", type=float, default=15.0, help="averaging window, s")
    fight_eval.set_defaults(func=_eval_fight)

    outlier_eval = eval_commands.add_parser(
        "outlier",
        help="paper trades where the model and one venue agree and the other is far away",
    )
    venue_arguments(outlier_eval)
    outlier_eval.add_argument("--close", type=float, default=0.05, help="model to near venue")
    outlier_eval.add_argument("--far", type=float, default=0.10, help="model to far venue")
    outlier_eval.add_argument("--stake", type=float, default=100.0, help="dollars per leg")
    outlier_eval.add_argument("--latency", type=float, default=2.0, help="seconds")
    outlier_eval.add_argument("--fill-window", type=float, default=20.0, help="seconds")
    outlier_eval.add_argument("--slippage", type=float, default=0.02, help="above price seen")
    outlier_eval.add_argument("--max-age", type=float, default=60.0, help="newest trade, s")
    outlier_eval.add_argument("--grid-close", type=float, nargs="+", default=[0.03, 0.05, 0.08])
    outlier_eval.add_argument("--grid-far", type=float, nargs="+", default=[0.06, 0.10, 0.15])
    outlier_eval.add_argument("--out", type=Path, default=Path("data/outlier/trades.csv"))
    outlier_eval.set_defaults(func=_eval_outlier)

    patterns_eval = eval_commands.add_parser(
        "patterns", help="where betting the model against a venue paid, and whether it held"
    )
    venue_arguments(patterns_eval)
    patterns_eval.add_argument("--venue", choices=VENUES, default="kalshi")
    patterns_eval.add_argument("--min-gap", type=float, default=0.05, help="model to price")
    patterns_eval.add_argument("--stake", type=float, default=100.0, help="dollars per bet")
    patterns_eval.add_argument(
        "--split",
        type=date.fromisoformat,
        default=date(2026, 4, 1),
        help="fights before this date find the patterns; fights from it test them",
    )
    patterns_eval.add_argument("--min-bets", type=int, default=25, help="per group")
    patterns_eval.add_argument("--out", type=Path, default=Path("data/outlier/bets.csv"))
    patterns_eval.set_defaults(func=_eval_patterns)

    strategies_eval = eval_commands.add_parser(
        "strategies", help="paper trading rules on both venues, chosen early and scored late"
    )
    venue_arguments(strategies_eval)
    strategies_eval.add_argument(
        "--shift", type=float, default=5.0, help="move Polymarket's block times this much earlier"
    )
    strategies_eval.add_argument(
        "--split", type=date.fromisoformat, default=date(2026, 4, 1), help="first later fight"
    )
    strategies_eval.add_argument("--out", type=Path, default=Path("data/strategies/results.csv"))
    strategies_eval.set_defaults(func=_eval_strategies)

    distance_eval = eval_commands.add_parser(
        "distance", help="the model against Kalshi's goes-the-distance market"
    )
    venue_arguments(distance_eval)
    distance_eval.set_defaults(refit_months=6)
    distance_eval.add_argument("--offset", type=int, default=30, help="seconds after the bell")
    distance_eval.add_argument(
        "--split", type=date.fromisoformat, default=date(2026, 4, 1), help="first later fight"
    )
    distance_eval.add_argument("--cap", type=float, default=500.0, help="dollars per signal")
    distance_eval.add_argument("--out", type=Path, default=Path("data/strategies/distance.csv"))
    distance_eval.set_defaults(func=_eval_distance)

    rounds_eval = eval_commands.add_parser(
        "rounds", help="the model against Kalshi's round-of-finish market"
    )
    venue_arguments(rounds_eval)
    rounds_eval.set_defaults(refit_months=6)
    rounds_eval.add_argument(
        "--first-fit", type=date.fromisoformat, default=date(2023, 10, 7), help="first refit date"
    )
    rounds_eval.add_argument("--fresh", type=float, default=30.0, help="newest trade at most, s")
    rounds_eval.add_argument(
        "--split", type=date.fromisoformat, default=date(2026, 4, 1), help="first later fight"
    )
    rounds_eval.add_argument("--cap", type=float, default=500.0, help="dollars per signal")
    rounds_eval.set_defaults(func=_eval_rounds)

    method_eval = eval_commands.add_parser(
        "method", help="the model against Kalshi's method-of-victory market"
    )
    venue_arguments(method_eval)
    method_eval.set_defaults(refit_months=6)
    method_eval.add_argument("--offset", type=int, default=30, help="seconds after the bell")
    method_eval.add_argument("--fresh", type=float, default=30.0, help="newest trade at most, s")
    method_eval.add_argument(
        "--share-staleness", type=float, default=600.0,
        help="oldest price used to split a finish between KO and submission, s",
    )  # fmt: skip
    method_eval.add_argument(
        "--split", type=date.fromisoformat, default=date(2026, 4, 1), help="first later fight"
    )
    method_eval.add_argument("--cap", type=float, default=500.0, help="dollars per signal")
    method_eval.add_argument("--out", type=Path, default=Path("data/strategies/method.csv"))
    method_eval.set_defaults(func=_eval_method)

    dashboard_eval = eval_commands.add_parser(
        "dashboard", help="the model beside both venues on past fights, as an HTML page"
    )
    venue_arguments(dashboard_eval)
    dashboard_eval.set_defaults(refit_months=6)
    dashboard_eval.add_argument(
        "--since", type=date.fromisoformat, default=date(2025, 5, 1), help="first fight shown"
    )
    dashboard_eval.add_argument("--offset", type=int, default=30, help="seconds after the bell")
    dashboard_eval.add_argument("--min-gap", type=float, default=0.05, help="model to price")
    dashboard_eval.add_argument("--stake", type=float, default=100.0, help="dollars per bet")
    dashboard_eval.add_argument("--out", type=Path, default=Path("data/dashboard/fights.html"))
    dashboard_eval.add_argument(
        "--moves", type=Path, default=Path("data/video/moves.csv"), help="from `video moves`"
    )
    dashboard_eval.add_argument("--split", type=Path, default=Path("corpus/position_split.csv"))
    dashboard_eval.set_defaults(func=_eval_dashboard)

    corpus = groups.add_parser("corpus", help="video manifest (ids only, no footage)")
    corpus_commands = corpus.add_subparsers(dest="command", required=True)

    listing = corpus_commands.add_parser("list", help="list full-fight uploads on YouTube")
    listing.add_argument("--listings", type=Path, default=DEFAULT_LISTINGS)
    listing.set_defaults(func=_corpus_list)

    manifest = corpus_commands.add_parser("build", help="match uploads to fights, pick ~300")
    manifest.add_argument("--listings", type=Path, default=DEFAULT_LISTINGS)
    manifest.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    manifest.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    manifest.add_argument("--target", type=int, default=300)
    manifest.set_defaults(func=_corpus_build)

    urls = corpus_commands.add_parser("urls", help="print the manifest's video URLs")
    urls.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    urls.add_argument("--tier", choices=["train", "backtest"])
    urls.add_argument("--limit", type=int)
    urls.set_defaults(func=_corpus_urls)

    video = groups.add_parser("video", help="video models and throughput check")
    video_commands = video.add_subparsers(dest="command", required=True)

    fetch_models_cmd = video_commands.add_parser("fetch-models", help="download pinned weights")
    fetch_models_cmd.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    fetch_models_cmd.set_defaults(func=_video_fetch_models)
    embed = video_commands.add_parser(
        "embed", help="frozen image features per fighter and look (DINOv2-small)"
    )
    embed.add_argument("--dir", type=Path, default=Path("data/video"))
    embed.add_argument("--derived", type=Path, default=Path("data/video/derived"))
    embed.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    embed.add_argument("--limit", type=int, help="embed at most this many fights")
    embed.add_argument("--every", type=int, default=2, help="keep every Nth stored look")
    embed.add_argument(
        "--scene",
        action="store_true",
        help="one crop around every stored person (no fighter identified); writes scene.npz",
    )
    embed.set_defaults(func=_video_embed)

    bench = video_commands.add_parser("benchmark", help="time the pipeline on one video")
    bench.add_argument("video", type=Path)
    bench.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    bench.add_argument("--start", type=float, default=120.0, help="seconds into the video")
    bench.add_argument("--seconds", type=float, default=20.0, help="length of video to time")
    bench.add_argument("--detector", default="yolox_m_person")
    bench.set_defaults(func=_video_benchmark)

    timeline = video_commands.add_parser(
        "timeline", help="rounds from the fight clock and seconds in each position"
    )
    timeline.add_argument("video", type=Path)
    timeline.add_argument("--fight-id", help="default: looked up from the manifest by video id")
    timeline.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    timeline.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    timeline.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    timeline.add_argument("--out", type=Path, default=Path("data/video/derived"))
    timeline.add_argument("--stride", type=int, default=3, help="use every Nth frame")
    timeline.add_argument("--refresh", action="store_true", help="redo the stored poses")
    timeline.set_defaults(func=_video_timeline)

    batch = video_commands.add_parser(
        "batch", help="the clock and the poses of every video in a folder, stored as numbers"
    )
    batch.add_argument("videos", type=Path, nargs="*", help="default: every .mp4 in --dir")
    batch.add_argument("--dir", type=Path, default=Path("data/video"))
    batch.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    batch.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    batch.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    batch.add_argument("--out", type=Path, default=Path("data/video/derived"))
    batch.add_argument("--stride", type=int, default=3, help="use every Nth frame")
    batch.add_argument("--refresh", action="store_true", help="redo the stored poses")
    batch.set_defaults(func=_video_batch)

    watch = video_commands.add_parser(
        "watch", help="during a card: the state of the fight in every look at the screen"
    )
    watch.add_argument("--screen", type=int, default=1, help="the display to read (1: main)")
    watch.add_argument("--file", type=Path, help="read a stored video instead (for testing)")
    watch.add_argument("--rate", type=float, default=10.0, help="looks a second")
    watch.add_argument("--minutes", type=float, help="stop after this long")
    watch.add_argument("--no-pace", action="store_true", help="look as fast as possible")
    watch.add_argument("--out", type=Path, help="default: data/video/live/looks-DATE.jsonl")
    watch.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    watch.set_defaults(func=_video_watch)

    second = video_commands.add_parser(
        "second", help="second pass: camera motion, and tangled fighters told apart"
    )
    second.add_argument("videos", type=Path, nargs="*", help="default: every fight with poses")
    second.add_argument("--dir", type=Path, default=Path("data/video"))
    second.add_argument("--derived", type=Path, default=Path("data/video/derived"))
    second.add_argument("--models", type=Path, default=DEFAULT_MODELS_DIR)
    second.add_argument("--refresh", action="store_true", help="redo fights already done")
    second.set_defaults(func=_video_second)

    moves = video_commands.add_parser(
        "moves", help="forward movement and who is on top, against the record"
    )
    moves.add_argument("--derived", type=Path, default=Path("data/video/derived"))
    moves.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    moves.add_argument("--split", type=Path, default=Path("corpus/position_split.csv"))
    moves.add_argument("--min-control", type=float, default=20.0, help="seconds of ground control")
    moves.add_argument(
        "--part", choices=("all", "choose", "score"), default="all", help="fights of --split"
    )
    moves.add_argument(
        "--naming", choices=("shorts", "tape", "both"), default="tape", help="tangled fighters"
    )
    moves.add_argument("--out", type=Path, default=Path("data/video/moves.csv"))
    moves.set_defaults(func=_video_moves)

    positions = video_commands.add_parser(
        "positions", help="seconds in each position from stored poses, against UFC's own"
    )
    positions.add_argument("--derived", type=Path, default=Path("data/video/derived"))
    positions.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    positions.add_argument("--split", type=Path, default=Path("corpus/position_split.csv"))
    positions.add_argument(
        "--choose",
        action="store_true",
        help="choose thresholds on one part of --split and score them on the other",
    )
    positions.add_argument(
        "--test-part",
        help="score the committed rule on every fight of this part of --split and apply the "
        "gate (e.g. new); exits 3 when the gate fails and 4 when too many fights are left out",
    )
    positions.set_defaults(func=_video_positions)

    identity = video_commands.add_parser(
        "identity", help="which fighter is which in the stored poses, by shorts and by tape"
    )
    identity.add_argument("--derived", type=Path, default=Path("data/video/derived"))
    identity.add_argument("--split", type=Path, default=Path("corpus/position_split.csv"))
    identity.add_argument("--processed", type=Path, default=DEFAULT_PROCESSED_DIR)
    identity.set_defaults(func=_video_identity)

    add_edge_commands(groups)
    add_feed_commands(groups)
    add_paper_commands(groups)

    args = parser.parse_args(argv)
    result: int = args.func(args)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
