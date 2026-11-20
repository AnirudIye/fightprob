"""Read the fight clock from the broadcast bar and turn it into rounds.

The bar shows the time left in the round as M:SS. Uploads draw the same bar at
different heights, so its height is looked for first. The digits are bright on a dark
strip, so a threshold isolates them, and nothing needs installing to read them: the
countdown itself says which shape is which digit. Whenever the tens of seconds change,
the units have just gone from 0 to 9 and then fall by one each second, which labels
every units digit seen in the next ten seconds.

With the clock read, each moment of video is either inside a round at a known time, or
it is not live action (a replay, a break, the walkouts, a stopped clock).
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from numpy.typing import NDArray

Image = NDArray[Any]  # a colour frame or a one-channel mask, as OpenCV hands them over
Glyph = NDArray[np.float32]

GLYPH_HEIGHT, GLYPH_WIDTH = 16, 12
ROUND_SECONDS = 300
WHITE = 170  # every colour channel at least this bright
# Two looks at the same digit correlate above 0.95; different digits fall below 0.9.
SAME_DIGIT = 0.92
MIN_MATCH = 0.75


@dataclass(frozen=True)
class Region:
    """A rectangle as fractions of the frame's width and height. With `dark_digits` the clock is
    drawn dark on a light panel, and `crop` hands it over white on dark, as the reader wants it."""

    left: float
    top: float
    right: float
    bottom: float
    dark_digits: bool = False

    def crop(self, frame: Image) -> Image:
        height, width = frame.shape[:2]
        pixels = frame[
            round(self.top * height) : round(self.bottom * height),
            round(self.left * width) : round(self.right * width),
        ]
        return 255 - pixels if self.dark_digits else pixels


# Where the clock sits in the UFC broadcast bar of 2025: bottom centre, with a margin.
# This is its height on the first upload measured; `find_bar` finds it on the others.
UFC_BAR = Region(left=0.461, top=0.854, right=0.539, bottom=0.928)
# Where older broadcasts drew it, measured on uploads of fights from 2014 to 2022: right of
# the logo in the centre bar (2016 to March 2022), in a bar at the bottom left (2014), and
# in the Fox Sports box at the bottom left, whose digits are larger (2014 to 2016).
OLDER_BARS = (
    Region(left=0.493, top=0.854, right=0.571, bottom=0.928),
    Region(left=0.185, top=0.854, right=0.285, bottom=0.928),
    Region(left=0.032, top=0.780, right=0.172, bottom=0.895),
)
# Where the broadcast of UFC 334 (14 June 2026) draws it: left of centre at the very bottom,
# beside the round, dark on a light panel.
BAR_2026 = Region(left=0.426, top=0.854, right=0.512, bottom=0.928, dark_digits=True)


def _normalise(mask: Image) -> Glyph:
    """Scale a character to the glyph height and centre it, keeping its proportions."""
    height, width = mask.shape
    scaled_width = min(max(1, round(width * GLYPH_HEIGHT / height)), GLYPH_WIDTH)
    scaled = cv2.resize(
        mask.astype(np.float32), (scaled_width, GLYPH_HEIGHT), interpolation=cv2.INTER_AREA
    )
    glyph = np.zeros((GLYPH_HEIGHT, GLYPH_WIDTH), np.float32)
    offset = (GLYPH_WIDTH - scaled_width) // 2
    glyph[:, offset : offset + scaled_width] = scaled
    return glyph


def split_clock(crop: Image) -> tuple[Glyph, Glyph, Glyph] | None:
    """The minutes, tens-of-seconds and units glyphs of a clock crop, or None.

    A colon is two small dots, one above the other. A clock has exactly one tall
    character just left of its colon and two just right of it, each spanning the
    colon's height. Anything else in the crop is ignored, and a crop without that
    arrangement has no clock.
    """
    white = (crop.min(axis=2) >= WHITE).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    boxes = [tuple(int(value) for value in stats[index]) for index in range(1, count)]
    height = crop.shape[0]
    slack = max(1, round(0.04 * height))  # a dot's soft edge can hang a pixel past the digits
    dots = [box for box in boxes if box[2] <= 0.12 * height and box[3] <= 0.12 * height]
    dots = [box for box in dots if box[4] >= 4]
    tall = [
        box for box in boxes if 0.28 * height <= box[3] <= 0.50 * height and box[2] <= 0.45 * height
    ]
    for upper in dots:
        for lower in dots:
            if abs(upper[0] - lower[0]) > 1 or not 0 < lower[1] - upper[1] <= 0.3 * height:
                continue
            colon_x, colon_top, colon_bottom = upper[0], upper[1], lower[1] + lower[3]
            beside = [
                b for b in tall if b[1] <= colon_top + slack and b[1] + b[3] >= colon_bottom - slack
            ]
            left = [
                b
                for b in beside
                if b[0] + b[2] <= colon_x and colon_x - b[0] - b[2] <= 0.2 * height
            ]
            right = sorted(b for b in beside if b[0] > colon_x and b[0] - colon_x <= 0.9 * height)
            if len(left) == 1 and len(right) == 2:
                minutes, tens, units = (
                    _normalise(white[y : y + h, x : x + w]) for x, y, w, h, _ in (left[0], *right)
                )
                return minutes, tens, units
    return None


def find_bar(
    frames: Iterable[Image],
    bases: Sequence[Region] = (UFC_BAR, *OLDER_BARS, BAR_2026),
    *,
    lowest: float = 0.70,
    highest: float = 0.93,
    step: float = 0.01,
    min_looks: int = 3,
) -> Region | None:
    """Where the clock sits in these frames: one of `bases` moved up or down, or None if nowhere.

    Uploads of the same broadcast draw the bar at different heights. A clock is found
    wherever the rectangle holds the whole of the digits, which is a range of heights,
    so the middle of the range that finds one most often is returned: there the digits
    sit in the middle of the rectangle. The first of `bases` seen often enough is taken,
    so a later one never changes how a broadcast the earlier ones read is read.
    """
    heights = [base.bottom - base.top for base in bases]
    tops = [np.arange(lowest, min(highest, 1.0 - tall) + step / 2, step) for tall in heights]
    counts = [np.zeros(len(places), int) for places in tops]
    for frame in frames:
        for base, tall, places, found in zip(bases, heights, tops, counts, strict=True):
            for index, top in enumerate(places):
                region = replace(base, top=float(top), bottom=float(top) + tall)
                found[index] += split_clock(region.crop(frame)) is not None
    for base, tall, places, found in zip(bases, heights, tops, counts, strict=True):
        best = int(found.max())
        if best < min_looks:
            continue
        first = last = int(np.argmax(found))
        while first > 0 and 2 * found[first - 1] >= best:
            first -= 1
        while last < len(places) - 1 and 2 * found[last + 1] >= best:
            last += 1
        top = float(places[first] + places[last]) / 2
        return replace(base, top=top, bottom=top + tall)
    return None


def _correlation(first: Glyph, second: Glyph) -> float:
    a, b = first - first.mean(), second - second.mean()
    scale = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / scale) if scale else 0.0


@dataclass(frozen=True)
class Sample:
    """One look at the clock: when in the video, and the three glyphs seen."""

    video_s: float
    minutes: Glyph
    tens: Glyph
    units: Glyph


def learn_digits(samples: Sequence[Sample], *, min_examples: int = 3) -> NDArray[np.float32]:
    """Templates for the digits 0 to 9, learned from the countdown. Shape (10, H, W).

    `samples` are in video order. Between two changes of the tens digit ten seconds
    apart, the units digit at a moment is nine minus the whole seconds since the first
    change. Looks too close to a second boundary to be sure of are left out. Raises if
    some digit was never seen often enough, which means the clock region is wrong or
    the video holds too little of a round.
    """
    changes = [
        (before.video_s + after.video_s) / 2
        for before, after in zip(samples, samples[1:], strict=False)
        if after.video_s - before.video_s <= 0.5
        and _correlation(before.tens, after.tens) < SAME_DIGIT
    ]
    sums = np.zeros((10, GLYPH_HEIGHT, GLYPH_WIDTH), np.float32)
    counts = np.zeros(10, int)
    times = np.array([sample.video_s for sample in samples])
    for start, end in zip(changes, changes[1:], strict=False):
        if abs(end - start - 10.0) > 0.4:
            continue  # a cut, a missed change or a stopped clock: not a clean ten seconds
        inside = np.flatnonzero((times > start) & (times < end))
        offsets = (times[inside] - start) * 10.0 / (end - start)
        for index, offset in zip(inside, offsets, strict=True):
            if 0.25 <= offset % 1.0 <= 0.75:
                digit = 9 - int(offset)
                sums[digit] += samples[int(index)].units
                counts[digit] += 1
    if (counts < min_examples).any():
        missing = [digit for digit in range(10) if counts[digit] < min_examples]
        raise ValueError(f"the countdown never showed enough of the digits {missing}")
    templates: NDArray[np.float32] = (sums / counts[:, None, None]).astype(np.float32)
    return templates


def read_digit(glyph: Glyph, templates: NDArray[np.float32]) -> int | None:
    """The digit a glyph shows, or None if it looks like none of them."""
    scores = [_correlation(glyph, template) for template in templates]
    best = int(np.argmax(scores))
    return best if scores[best] >= MIN_MATCH else None


def read_clock(sample: Sample, templates: NDArray[np.float32]) -> int | None:
    """Seconds left in the round, or None for a reading no clock can show."""
    minutes = read_digit(sample.minutes, templates)
    tens = read_digit(sample.tens, templates)
    units = read_digit(sample.units, templates)
    if minutes is None or tens is None or units is None or tens > 5:
        return None
    remaining = minutes * 60 + tens * 10 + units
    return remaining if remaining <= ROUND_SECONDS else None


@dataclass(frozen=True)
class Stretch:
    """Part of a round through which the clock ran without stopping."""

    start_s: float  # video time at which the clock would have stood at the full five minutes
    first_s: float  # first and last video times with a reading
    last_s: float


@dataclass(frozen=True)
class RoundSpan:
    """One round as it appears in the video.

    The referee can stop the clock while the video runs on, so a round is one or more
    stretches, each with its own start. Between two stretches the clock was stopped.
    """

    number: int
    start_s: float  # video time at which the clock stood at the full five minutes
    first_s: float  # first and last video times with a reading
    last_s: float
    lowest_remaining: int  # the smallest reading: 0 for a completed round
    readings: int
    stretches: tuple[Stretch, ...]

    def elapsed(self, video_s: float) -> float:
        """Seconds of the round gone at a moment of video. It holds while the clock is stopped."""
        gone = 0.0
        for stretch in self.stretches:
            if video_s < stretch.first_s:
                break
            gone = min(video_s, stretch.last_s) - stretch.start_s
        return gone

    @property
    def length_s(self) -> int:
        return ROUND_SECONDS - self.lowest_remaining

    @property
    def live_s(self) -> float:
        """Seconds of video from the first to the last reading of each stretch."""
        return sum(stretch.last_s - stretch.first_s for stretch in self.stretches)

    @property
    def stopped_s(self) -> float:
        """How far the clock fell behind the video during the round."""
        return self.stretches[-1].start_s - self.stretches[0].start_s


def _pieces(
    times: NDArray[np.float64],
    left: NDArray[np.int_],
    tolerance_s: float,
    min_readings: int,
    gap_s: float,
) -> list[NDArray[np.intp]]:
    """Runs of readings that agree on when the clock began, as indices in time order.

    A reading says when the clock began counting: the video time minus the seconds
    already gone. While the video runs uncut and the clock is not stopped, readings
    agree on that start to within the second the clock holds each value for. Groups
    are taken most popular start first. A misread, or a clock sitting at 5:00 before
    the bell, agrees with too few others and is left out. A group is then split at
    every gap in time, and a run counts only if the clock falls during it: another
    timer shown in the clock's place agrees with any start for a moment as it passes.
    """
    starts = times - (ROUND_SECONDS - left)
    free = np.ones(len(times), bool)
    pieces = []
    while free.sum() >= min_readings:
        candidates = np.sort(starts[free])
        # The window of this width holding the most readings.
        ends = np.searchsorted(candidates, candidates + 2 * tolerance_s, side="right")
        best = int(np.argmax(ends - np.arange(len(candidates))))
        centre = float(np.median(candidates[best : ends[best]]))
        members = free & (np.abs(starts - centre) <= tolerance_s)
        free &= ~members
        if members.sum() < min_readings:
            break
        if len(np.unique(left[members])) < 5:
            continue  # a clock that is not counting
        chosen = np.flatnonzero(members)
        for run in np.split(chosen, np.flatnonzero(np.diff(times[chosen]) > gap_s) + 1):
            if left[run[-1]] < left[run[0]]:
                pieces.append(run)
    return sorted(pieces, key=lambda run: float(times[run[0]]))


def _stretches(
    times: NDArray[np.float64], starts: NDArray[np.float64], tolerance_s: float
) -> tuple[Stretch, ...]:
    """Cut a round's readings, in time order, where the clock falls out of step with the video."""
    cuts = [0]
    for index in range(1, len(times)):
        if abs(starts[index] - starts[cuts[-1]]) > tolerance_s:
            cuts.append(index)
    return tuple(
        Stretch(
            # The clock holds each value for a second, so the earliest start any
            # reading implies is the moment it first showed the full five minutes.
            start_s=float(np.percentile(starts[first:last], 5)),
            first_s=float(times[first]),
            last_s=float(times[last - 1]),
        )
        for first, last in zip(cuts, [*cuts[1:], len(times)], strict=True)
    )


# A clip shown before the fight (a teaser) can run the clock for a while and stop: a round that is
# not the last, stops more than this many seconds short of the horn, and is followed by a round
# read from its bell is such a clip.
SHORT_OF_HORN_S = 60


def find_rounds(
    readings: Iterable[tuple[float, int]],
    *,
    tolerance_s: float = 1.5,
    min_readings: int = 20,
    gap_s: float = 5.0,
) -> list[RoundSpan]:
    """Group clock readings into rounds.

    `readings` are (video time, seconds left). Readings that agree on when the clock
    began are found first, which sets misreads aside. Within a round the clock only
    falls: when the referee stops it and the video runs on, it resumes where it
    stopped. So a round is every such group until the clock goes back up, and it is
    cut into the stretches through which the clock kept step with the video. A clip that
    stopped well short of the horn before a fresh start is not a round (`SHORT_OF_HORN_S`).
    """
    rows = sorted(readings)
    times = np.array([video_s for video_s, _ in rows], float)
    left = np.array([remaining for _, remaining in rows], int)
    starts = times - (ROUND_SECONDS - left)
    rounds: list[list[NDArray[np.intp]]] = []
    for piece in _pieces(times, left, tolerance_s, min_readings, gap_s):
        if rounds:
            earlier = np.concatenate(rounds[-1])
            earlier = earlier[times[earlier] < times[piece[0]]]
            # Two seconds of slack: a reading is a whole second, taken at any moment of it.
            if len(earlier) == 0 or left[piece[0]] <= left[earlier].min() + 2:
                rounds[-1].append(piece)
                continue
        rounds.append([piece])
    spans = []
    for number, pieces in enumerate(rounds, 1):
        members = np.sort(np.concatenate(pieces))
        stretches = _stretches(times[members], starts[members], tolerance_s)
        spans.append(
            RoundSpan(
                number=number,
                start_s=stretches[0].start_s,
                first_s=float(times[members[0]]),
                last_s=float(times[members[-1]]),
                lowest_remaining=int(left[members].min()),
                readings=len(members),
                stretches=stretches,
            )
        )
    clips = {
        span.number
        for span, after in zip(spans, spans[1:], strict=False)
        if span.lowest_remaining > SHORT_OF_HORN_S
        and min(part.first_s - part.start_s for part in after.stretches) <= FIRST_READING_S
    }
    kept = [span for span in spans if span.number not in clips]
    return [replace(span, number=number) for number, span in enumerate(kept, 1)]


def round_lengths(spans: Sequence[RoundSpan]) -> dict[int, float]:
    """Seconds each round ran on the clock.

    Every round but the last went the full five minutes, wherever its last reading
    fell: the bar can leave the screen before the horn.
    """
    return {
        span.number: float(
            ROUND_SECONDS
            if span.number < len(spans) or span.lowest_remaining <= 2
            else span.length_s
        )
        for span in spans
    }


# The record checks a reading only by its number of rounds and the last one's length, which
# an edited upload can pass. A round is trusted when its clock was read over most of it, from
# near the bell, and, unless it was the last, down to its final seconds.
READ_SHARE = 0.9
FIRST_READING_S = 20.0
LAST_READING_S = 5


def poorly_read(spans: Sequence[RoundSpan]) -> str | None:
    """Why some round's clock was read over too little of it to trust its seconds, or None."""
    lengths = round_lengths(spans)
    for span in spans:
        reads = sorted(
            (part.first_s - part.start_s, part.last_s - part.start_s) for part in span.stretches
        )
        covered = reach = 0.0
        for low, high in reads:  # the clock time read, counting overlaps between stretches once
            covered += max(0.0, high - max(low, reach))
            reach = max(reach, high)
        share = min(covered / max(lengths[span.number], 1.0), 1.0)
        if share < READ_SHARE:
            return f"round {span.number} read over {share:.0%} of its clock"
        if reads[0][0] > FIRST_READING_S:
            return f"round {span.number} first read {reads[0][0]:.0f} s after the bell"
        if span.number < len(spans) and span.lowest_remaining > LAST_READING_S:
            return f"round {span.number} read down to {span.lowest_remaining} s only"
    return None


def save_rounds(path: Path, spans: Sequence[RoundSpan], **notes: object) -> None:
    """Write the rounds as JSON, with whatever else is worth keeping beside them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({**notes, "rounds": [asdict(span) for span in spans]}, indent=1))


def load_rounds(path: Path) -> list[RoundSpan]:
    """The rounds written by `save_rounds`."""
    return [
        RoundSpan(**{**row, "stretches": tuple(Stretch(**part) for part in row["stretches"])})
        for row in json.loads(path.read_text())["rounds"]
    ]


def locate(spans: Sequence[RoundSpan], video_s: float) -> tuple[int, float] | None:
    """The round and seconds elapsed at a moment of video, or None outside the rounds.

    A moment between two stretches of a round, when the clock was stopped, is outside.
    """
    for span in spans:
        for stretch in span.stretches:
            if stretch.first_s <= video_s <= stretch.last_s:
                return span.number, video_s - stretch.start_s
    return None


def video_time(spans: Sequence[RoundSpan], round_number: int, elapsed_s: float) -> float | None:
    """The moment of video at which the clock showed `elapsed_s` gone in a round; the
    inverse of `locate`. None if the round was not read or the moment is outside it."""
    for span in spans:
        if span.number != round_number:
            continue
        for stretch in span.stretches:
            moment = stretch.start_s + elapsed_s
            if stretch.first_s - 1 <= moment <= stretch.last_s + 1:
                return moment
    return None


def spread_frames(path: str, count: int = 90) -> Iterator[Image]:
    """Frames spread evenly through a video file, leaving out its first and last twentieth."""
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"cannot open {path}")
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    for index in np.linspace(0.05 * total, 0.95 * total, count).astype(int):
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, frame = capture.read()
        if ok:
            yield frame
    capture.release()


def sample_video(path: str, region: Region | None = None, *, stride: int = 3) -> list[Sample]:
    """Look at the clock on every `stride`-th frame of a video file.

    Without a `region`, the bar's height is found first from frames spread through the file.
    """
    if region is None:
        region = find_bar(spread_frames(path))
        if region is None:
            raise ValueError(f"no fight clock was found in {path}")
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise ValueError(f"cannot open {path}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    samples = []
    index = 0
    while capture.grab():
        if index % stride == 0:
            ok, frame = capture.retrieve()
            if not ok:
                break
            glyphs = split_clock(region.crop(frame))
            if glyphs is not None:
                samples.append(Sample(index / fps, *glyphs))
        index += 1
    capture.release()
    return samples


def fight_clock(samples: Sequence[Sample]) -> tuple[list[RoundSpan], list[tuple[float, int]]]:
    """Rounds and every valid reading (video time, seconds left) from clock samples."""
    templates = learn_digits(samples)
    readings = [
        (sample.video_s, remaining)
        for sample in samples
        if (remaining := read_clock(sample, templates)) is not None
    ]
    return find_rounds(readings), readings
