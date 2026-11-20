import json
from pathlib import Path

import cv2
import numpy as np
import pytest
from numpy.typing import NDArray

from fightprob.video.clock import (
    BAR_2026,
    OLDER_BARS,
    ROUND_SECONDS,
    UFC_BAR,
    Region,
    Sample,
    fight_clock,
    find_bar,
    find_rounds,
    learn_digits,
    load_rounds,
    locate,
    poorly_read,
    read_clock,
    read_digit,
    round_lengths,
    sample_video,
    save_rounds,
    split_clock,
    video_time,
)

Frame = NDArray[np.uint8]
DIGIT_X = (24, 50, 68)  # where the three digits start, as in the broadcast bar


def _clock(remaining: int, *, clutter: bool = False, drop: int | None = None) -> Frame:
    """A clock crop showing `remaining` seconds as M:SS, white on a dark strip."""
    crop = np.full((53, 100, 3), 30, np.uint8)
    text = f"{remaining // 60}{remaining % 60:02d}"
    for place, (digit, x) in enumerate(zip(text, DIGIT_X, strict=True)):
        if place != drop:
            cv2.putText(crop, digit, (x, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    for y in (25, 34):
        crop[y : y + 4, 43:47] = 255
    if clutter:
        crop[0:3, :] = 255  # bright canvas showing above the bar
        crop[19:23, 0:5] = 255  # a logo's edge that looks like a colon: two stacked dots
        crop[30:34, 0:5] = 255
    return crop


def _broadcast(remaining: int, top: int, left: int = 590, scale: float = 1.0) -> Frame:
    """A 720p frame with the clock drawn `top` pixels down, in today's column or from `left`."""
    frame = np.zeros((720, 1280, 3), np.uint8)
    drawn = cv2.resize(_clock(remaining), None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    frame[top : top + drawn.shape[0], left : left + drawn.shape[1]] = drawn
    return frame


def _samples(readings: list[tuple[float, int]]) -> list[Sample]:
    samples = []
    for video_s, remaining in readings:
        glyphs = split_clock(_clock(remaining))
        assert glyphs is not None
        samples.append(Sample(video_s, *glyphs))
    return samples


def _countdown(start_s: float, first: int, last: int, rate: int = 10) -> list[tuple[float, int]]:
    """Readings `rate` times a second while the clock runs from `first` down to `last`."""
    return [
        (start_s + (ROUND_SECONDS - remaining) + tick / rate, remaining)
        for remaining in range(first, last - 1, -1)
        for tick in range(rate)
    ]


def test_region_is_cut_by_fractions_of_the_frame() -> None:
    frame = np.zeros((200, 400, 3), np.uint8)
    assert Region(0.25, 0.5, 0.75, 1.0).crop(frame).shape == (100, 200, 3)


def test_clock_is_split_into_three_glyphs_and_clutter_is_ignored() -> None:
    plain, cluttered = split_clock(_clock(187)), split_clock(_clock(187, clutter=True))
    assert plain is not None and cluttered is not None
    for clean, noisy in zip(plain, cluttered, strict=True):
        assert clean.shape == (16, 12) and np.array_equal(clean, noisy)
    # 3:07 shows three different digits.
    assert not np.array_equal(plain[0], plain[1]) and not np.array_equal(plain[1], plain[2])


def test_a_crop_without_a_whole_clock_has_no_reading() -> None:
    assert split_clock(np.full((53, 100, 3), 30, np.uint8)) is None
    assert split_clock(_clock(187, drop=0)) is None  # no minutes
    assert split_clock(_clock(187, drop=2)) is None  # one seconds digit missing
    no_colon = _clock(187)
    no_colon[25:38, 43:47] = 30
    assert split_clock(no_colon) is None


def test_a_colon_that_hangs_a_pixel_below_the_digits_is_still_a_clock() -> None:
    crop = _clock(187)
    crop[34, 43:47], crop[38, 43:47] = 30, 255  # the lower dot, one row further down
    assert split_clock(crop) is not None


def test_the_bar_is_found_at_the_height_it_is_drawn() -> None:
    frames = [_broadcast(remaining, 567) for remaining in (187, 186, 95, 12)]
    region = find_bar(frames)
    assert region is not None
    assert region.top == pytest.approx(567 / 720, abs=0.015)
    assert (region.left, region.right) == (UFC_BAR.left, UFC_BAR.right)
    assert all(split_clock(region.crop(frame)) is not None for frame in frames)
    # The rectangle measured on the first upload sits lower and misses this clock.
    assert split_clock(UFC_BAR.crop(frames[0])) is None
    # Two looks at a clock are too few to say where it is, and no clock is nowhere.
    assert find_bar(frames[:2]) is None
    assert find_bar([np.zeros((720, 1280, 3), np.uint8)] * 5) is None


@pytest.mark.parametrize(("base", "scale"), list(zip(OLDER_BARS, (1.0, 1.0, 1.55), strict=True)))
def test_an_older_broadcast_is_found_where_it_draws_its_clock(base: Region, scale: float) -> None:
    left = round(base.left * 1280) + 10
    frames = [_broadcast(remaining, 600, left, scale) for remaining in (187, 186, 95, 12)]
    region = find_bar(frames)
    assert region is not None
    assert (region.left, region.right) == (base.left, base.right)
    assert region.bottom - region.top == pytest.approx(base.bottom - base.top)
    assert all(split_clock(region.crop(frame)) is not None for frame in frames)
    assert find_bar(frames, (UFC_BAR,)) is None  # today's bar alone does not hold this clock


def test_the_2026_bar_is_read_dark_on_light() -> None:
    left = round(BAR_2026.left * 1280) + 10
    frames = []
    for remaining in (187, 186, 95, 12):
        frame = _broadcast(remaining, 630, left)
        panel = frame[630:683, left : left + 100]
        frame[630:683, left : left + 100] = 255 - panel  # dark digits on a light panel
        frames.append(frame)
    assert find_bar(frames, (UFC_BAR, *OLDER_BARS)) is None  # the earlier places want white digits
    region = find_bar(frames)
    assert region is not None and region.dark_digits
    assert (region.left, region.right) == (BAR_2026.left, BAR_2026.right)
    assert all(split_clock(region.crop(frame)) is not None for frame in frames)


def test_todays_bar_is_taken_when_an_older_one_is_seen_too() -> None:
    frames = [_broadcast(remaining, 600) for remaining in (187, 186, 95, 12)]
    for frame in frames:  # the same clock again where the 2014 bar drew it
        frame[600:653, 250:350] = frame[600:653, 590:690]
    assert find_bar(frames, (OLDER_BARS[1],)) is not None
    region = find_bar(frames)
    assert region is not None and (region.left, region.right) == (UFC_BAR.left, UFC_BAR.right)


def test_digits_are_learned_from_the_countdown_alone() -> None:
    samples = _samples(_countdown(100.0, 300, 255))
    templates = learn_digits(samples)
    assert templates.shape == (10, 16, 12)
    for digit in range(10):
        glyphs = split_clock(_clock(digit))  # the clock at 0:0d ends in that digit
        assert glyphs is not None
        assert read_digit(glyphs[2], templates) == digit
    # Every sample is then read back as the time it was drawn with.
    assert [read_clock(sample, templates) for sample in samples] == [
        remaining for _, remaining in _countdown(100.0, 300, 255)
    ]


def test_a_countdown_too_short_to_show_every_digit_is_refused() -> None:
    with pytest.raises(ValueError, match="never showed enough"):
        learn_digits(_samples(_countdown(0.0, 300, 293)))
    # A frozen clock has no changes to learn from either.
    with pytest.raises(ValueError, match="never showed enough"):
        learn_digits(_samples([(tick / 10, 300) for tick in range(300)]))


def test_impossible_readings_are_rejected() -> None:
    samples = _samples(_countdown(0.0, 300, 255))
    templates = learn_digits(samples)
    six, seven, zero = (templates[digit] for digit in (6, 7, 0))
    assert read_clock(Sample(0.0, zero, seven, zero), templates) is None  # 0:70
    assert read_clock(Sample(0.0, six, zero, zero), templates) is None  # 6:00
    assert read_clock(Sample(0.0, zero, zero, zero), templates) == 0
    blank = np.zeros_like(zero)
    assert read_digit(blank, templates) is None
    assert read_clock(Sample(0.0, zero, blank, zero), templates) is None


def test_rounds_are_found_from_readings_that_agree_on_when_the_round_began() -> None:
    waiting = [(tick / 10, 300) for tick in range(60)]  # the clock sits at 5:00 before the bell
    first = _countdown(10.0, 300, 0)
    misreads = [(150.05, 17), (200.05, 299)]
    second = _countdown(322.0, 300, 120)  # twelve seconds of break, then a finish at 2:00
    readings = sorted([*waiting, *first, *misreads, *second])
    spans = find_rounds(readings)
    assert [span.number for span in spans] == [1, 2]
    one, two = spans
    assert one.start_s == pytest.approx(10.0, abs=0.1) and one.lowest_remaining == 0
    assert one.length_s == 300 and one.readings == len(first)
    assert two.start_s == pytest.approx(322.0, abs=0.1) and two.length_s == 180
    for video_s, number, elapsed in ((70.0, 1, 60.0), (400.0, 2, 78.0)):
        where = locate(spans, video_s)
        assert where is not None
        assert where[0] == number and where[1] == pytest.approx(elapsed, abs=0.1)
    assert locate(spans, 316.0) is None  # the break
    assert locate(spans, 5.0) is None  # before the bell


def test_a_stopped_clock_does_not_split_a_round() -> None:
    first = _countdown(10.0, 300, 0)
    before = _countdown(320.0, 300, 40)  # the referee calls time with 0:40 left
    # For thirty seconds another timer counts up where the clock was. As it passes
    # 0:19 and 0:20 it agrees, for a moment, with the round's own start.
    timer = [(581.0 + tick / 10, tick // 10) for tick in range(300)]
    after = _countdown(350.0, 39, 0)  # the clock resumes where it stopped
    spans = find_rounds(sorted([*first, *before, *timer, *after]))
    assert [span.length_s for span in spans] == [300, 300]
    one, two = spans
    assert len(one.stretches) == 1 and one.stopped_s == 0
    assert two.readings == len(before) + len(after) and len(two.stretches) == 2
    assert two.start_s == pytest.approx(320.0, abs=0.1)
    assert two.stopped_s == pytest.approx(30.0, abs=0.2)
    assert two.live_s == pytest.approx(300.0, abs=1.0)
    # Each stretch counts from its own start: thirty seconds apart.
    for video_s, start_s in ((400.0, 320.0), (630.0, 350.0)):
        where = locate(spans, video_s)
        assert where is not None and where[0] == 2
        assert where[1] == pytest.approx(video_s - start_s, abs=0.1)
    assert locate(spans, 600.5) is None  # the clock is stopped, whatever the other timer shows
    assert two.elapsed(600.5) == pytest.approx(261.0, abs=0.2)  # and holds at 0:39 left
    assert two.elapsed(315.0) == 0.0
    # And back: the moment the clock showed a time, in whichever stretch it fell.
    assert video_time(spans, 2, 80.0) == pytest.approx(400.0, abs=0.1)
    assert video_time(spans, 2, 280.0) == pytest.approx(630.0, abs=0.1)
    assert video_time(spans, 3, 10.0) is None


def test_a_clock_that_slips_a_second_at_a_time_stays_one_round() -> None:
    pieces = [(10.0, 300, 226), (11.0, 225, 151), (12.0, 150, 76), (13.0, 75, 0)]
    readings = [reading for piece in pieces for reading in _countdown(*piece)]
    (only,) = find_rounds(readings)
    assert only.length_s == 300 and only.readings == len(readings)
    assert only.start_s == pytest.approx(10.0, abs=0.1)
    assert only.stopped_s == pytest.approx(3.0, abs=0.2)
    where = locate([only], 300.0)
    assert where is not None and where[1] == pytest.approx(287.0, abs=0.1)


def test_only_the_last_round_can_be_short_and_rounds_survive_a_round_trip(tmp_path: Path) -> None:
    # The bar leaves four seconds before the horn of the first round; the second ends at 2:00.
    spans = find_rounds([*_countdown(10.0, 300, 4), *_countdown(322.0, 300, 120)])
    assert [span.length_s for span in spans] == [296, 180]
    assert round_lengths(spans) == {1: 300.0, 2: 180.0}
    assert round_lengths(spans[:1]) == {
        1: 296.0
    }  # on its own, a round stopping at 0:04 ended there
    stored = tmp_path / "derived" / "clock.json"
    save_rounds(stored, spans, video_id="abc", agrees=True)
    assert load_rounds(stored) == spans
    notes = json.loads(stored.read_text())
    assert notes["video_id"] == "abc" and notes["agrees"] is True


def test_a_round_read_over_too_little_of_its_clock_is_not_trusted() -> None:
    whole = find_rounds([*_countdown(10.0, 300, 0), *_countdown(322.0, 300, 120)])
    assert poorly_read(whole) is None
    # An edited upload: the first round's bar is seen only from 4:00 down to 1:00.
    cut = find_rounds([*_countdown(10.0, 240, 60), *_countdown(322.0, 300, 120)])
    assert poorly_read(cut) == "round 1 read over 60% of its clock"
    # Seen from 4:30 to the horn: 90% of it, but first read half a minute in.
    late = find_rounds([*_countdown(10.0, 270, 0), *_countdown(322.0, 300, 120)])
    assert poorly_read(late) == "round 1 first read 30 s after the bell"
    # Read from the bell, but the fight went on and this round was never read below 0:08.
    early = find_rounds([*_countdown(10.0, 300, 8), *_countdown(322.0, 300, 120)])
    assert poorly_read(early) == "round 1 read down to 8 s only"
    assert poorly_read(early[:1]) is None  # as the last round, it ended at 0:08


def test_fight_clock_reads_a_whole_synthetic_fight() -> None:
    readings = [*_countdown(30.0, 300, 0), *_countdown(340.0, 300, 0)]
    spans, read = fight_clock(_samples(readings))
    assert read == readings
    assert [span.length_s for span in spans] == [300, 300]
    assert [span.start_s for span in spans] == pytest.approx([30.0, 340.0], abs=0.1)


def test_a_video_file_is_sampled_frame_by_frame(tmp_path: Path) -> None:
    # A tiny video whose whole frame is the clock: fifty seconds at ten frames a second.
    path = tmp_path / "clock.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10.0, (100, 53))
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write a test video")
    shown = [remaining for remaining in range(300, 250, -1) for _ in range(10)]
    for remaining in shown:
        writer.write(_clock(remaining))
    writer.release()
    samples = sample_video(str(path), Region(0.0, 0.0, 1.0, 1.0), stride=2)
    assert len(samples) == len(shown) // 2
    assert samples[1].video_s == pytest.approx(0.2)
    templates = learn_digits(samples)
    assert [read_clock(sample, templates) for sample in samples] == shown[::2]
    with pytest.raises(ValueError, match="cannot open"):
        sample_video(str(tmp_path / "missing.avi"))


def test_the_bar_is_looked_for_when_no_region_is_given(tmp_path: Path) -> None:
    def write(name: str, frames: list[Frame]) -> str:
        path = tmp_path / name
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter.fourcc(*"MJPG"), 10.0, (1280, 720))
        if not writer.isOpened():
            pytest.skip("this OpenCV build cannot write a test video")
        for frame in frames:
            writer.write(frame)
        writer.release()
        return str(path)

    shown = [remaining for remaining in range(300, 296, -1) for _ in range(10)]
    raised = write("raised.avi", [_broadcast(remaining, 567) for remaining in shown])
    assert len(sample_video(raised, stride=2)) == len(shown) // 2
    assert sample_video(raised, UFC_BAR, stride=2) == []  # the fixed rectangle misses it
    blank = write("blank.avi", [np.zeros((720, 1280, 3), np.uint8)] * 5)
    with pytest.raises(ValueError, match="no fight clock"):
        sample_video(blank)


def test_a_clip_before_the_fight_that_stops_the_clock_early_is_not_a_round() -> None:
    # An upload opens with ten seconds of the fight, 4:19 to 4:10, then shows it from the bell.
    teaser, fight = _countdown(-40.9, 259, 250), _countdown(107.3, 300, 211)
    (only,) = find_rounds([*teaser, *fight])
    assert only.number == 1 and only.lowest_remaining == 211
    assert only.start_s == pytest.approx(107.3, abs=0.1)
    # A first round whose bar leaves 20 s before the horn is still a round.
    spans = find_rounds([*_countdown(10.0, 300, 20), *_countdown(322.0, 300, 120)])
    assert [span.length_s for span in spans] == [280, 180]
    # So is one that stops early when the next is first read long after its bell.
    spans = find_rounds([*_countdown(10.0, 300, 250), *_countdown(322.0, 260, 120)])
    assert [span.number for span in spans] == [1, 2]
