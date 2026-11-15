import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from fightprob.video.embed import DEVIATION, MEAN, crops, embed_fight, encoder, union
from fightprob.video.identity import Identity
from fightprob.video.poses import KEYPOINTS, SPOTS, Poses

LOOKS = 6


def test_a_crop_per_box_padded_and_clamped_to_the_frame() -> None:
    frame = np.zeros((200, 300, 3), np.uint8)
    out = crops(frame, np.array([[50.0, 40.0, 150.0, 190.0], [-50.0, -50.0, 100.0, 100.0]]))
    assert out.shape == (2, 3, 224, 224) and out.dtype == np.float32 and np.isfinite(out).all()


def test_the_mean_colour_maps_to_zero_in_rgb_order() -> None:
    # The nearest 8-bit colour to the mean, stored as OpenCV does (blue first).
    frame = np.empty((100, 100, 3), np.uint8)
    frame[...] = np.round(MEAN[::-1] * 255).astype(np.uint8)
    out = crops(frame, np.array([[10.0, 10.0, 90.0, 90.0]]))
    assert np.abs(out).max() < 0.01  # within one 8-bit step of the mean, in deviations


def _fight(folder: Path, agrees: bool) -> None:
    boxes = np.tile(
        np.array([[20, 20, 80, 180], [120, 20, 180, 180], [0, 0, 0, 0]], np.float32), (LOOKS, 1, 1)
    )
    Poses(
        video_s=np.arange(LOOKS) / 10,
        round=np.ones(LOOKS, np.int32),
        elapsed_s=np.arange(LOOKS) / 10,
        boxes=boxes,
        keypoints=np.zeros((LOOKS, 3, KEYPOINTS, 2), np.float32),
        scores=np.zeros((LOOKS, 3, KEYPOINTS), np.float32),
        shorts=np.zeros((LOOKS, 3, 3), np.float32),
        upper=np.zeros((LOOKS, 3, 3), np.float32),
        spots=np.zeros((LOOKS, 3, len(SPOTS), 3), np.float32),
        width=200,
        height=200,
    ).save(folder / "poses.npz")
    (folder / "clock.json").write_text(
        json.dumps({"fight_id": "f1", "agrees": agrees, "rounds": []})
    )


class _Session:
    """Stands in for an onnxruntime session: every token of every crop is ones."""

    def get_inputs(self) -> list[Any]:
        return [type("Input", (), {"name": "pixel_values"})()]

    def run(self, names: Any, feed: dict[str, NDArray[np.float32]]) -> list[NDArray[np.float32]]:
        assert list(feed) == ["pixel_values"]
        return [np.ones((len(feed["pixel_values"]), 257, 384), np.float32)]


def _frames(times: NDArray[np.float64]) -> Iterator[NDArray[np.uint8]]:
    for _ in times:
        yield np.zeros((200, 200, 3), np.uint8)


def test_embeddings_are_written_per_corner_with_nan_where_a_fighter_is_not_named(
    tmp_path: Path,
) -> None:
    _fight(tmp_path, agrees=True)
    who = Identity(
        red=np.zeros(LOOKS, np.intp), blue=np.array([1, -1, 1, -1, 1, -1], np.intp),
        followed=1.0, agreement=1.0, apart=1.0,
    )  # fmt: skip
    written = embed_fight(tmp_path, _frames, encoder(_Session()), every=2, who=who)
    assert written == tmp_path / "embed.npz"
    stored = np.load(written)
    assert stored["video_s"].tolist() == pytest.approx([0.0, 0.2, 0.4])
    cls = stored["cls"]
    assert cls.shape == (3, 2, 384) and cls.dtype == np.float16
    assert (cls[:, 0] == 1).all()  # red named in every look
    assert (cls[:, 1] == 1).all()  # blue named at looks 0, 2 and 4, the ones kept
    who.blue[2] = -1
    (tmp_path / "embed.npz").unlink()
    cls = np.load(embed_fight(tmp_path, _frames, encoder(_Session()), every=2, who=who))["cls"]  # type: ignore[arg-type]
    assert np.isnan(cls[1, 1]).all() and (cls[1, 0] == 1).all()


def test_a_fight_whose_clock_disagrees_or_that_is_done_is_skipped(tmp_path: Path) -> None:
    _fight(tmp_path, agrees=False)
    assert embed_fight(tmp_path, _frames, encoder(_Session())) is None
    assert not (tmp_path / "embed.npz").exists()
    (tmp_path / "clock.json").write_text(
        json.dumps({"fight_id": "f1", "agrees": True, "rounds": []})
    )
    (tmp_path / "embed.npz").write_bytes(b"done before")
    assert embed_fight(tmp_path, _frames, encoder(_Session())) is None
    assert (tmp_path / "embed.npz").read_bytes() == b"done before"


def test_the_scene_box_is_the_smallest_around_every_stored_person() -> None:
    assert union(np.full((3, 4), np.nan)) is None
    assert union(np.zeros((3, 4))) is None  # a box with no area is not a person
    box = union(np.array([[10, 20, 30, 40], [5, 25, 15, 60], [np.nan] * 4]))
    assert box is not None and box.tolist() == [5, 20, 30, 60]


class _MeanSession(_Session):
    """Every token of a crop is the crop's mean, so a test can tell what was cropped."""

    def run(self, names: Any, feed: dict[str, NDArray[np.float32]]) -> list[NDArray[np.float32]]:
        mean = feed["pixel_values"].mean(axis=(1, 2, 3), dtype=np.float32)
        return [np.broadcast_to(mean[:, None, None], (len(mean), 257, 384))]


def _halves(times: NDArray[np.float64]) -> Iterator[NDArray[np.uint8]]:
    for _ in times:
        frame = np.zeros((200, 200, 3), np.uint8)
        frame[:, 100:] = 255  # red's box lies in the dark half, blue's in the bright one
        yield frame


def test_scene_features_take_one_crop_around_everyone_and_need_no_identification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fight(tmp_path, agrees=True)
    poses = Poses.load(tmp_path / "poses.npz")
    poses.boxes[2] = np.nan  # nobody is stored at the second look kept
    poses.save(tmp_path / "poses.npz")
    monkeypatch.setattr("fightprob.video.embed.identify", lambda _: pytest.fail("identified"))
    (tmp_path / "embed.npz").write_bytes(b"the per-fighter file does not stand in for this one")
    written = embed_fight(tmp_path, _halves, encoder(_MeanSession()), every=2, scene=True)
    assert written == tmp_path / "scene.npz"
    stored = np.load(written)
    assert stored["video_s"].tolist() == pytest.approx([0.0, 0.2, 0.4])
    cls = stored["cls"]
    assert cls.shape == (3, 384) and cls.dtype == np.float16
    assert np.isnan(cls[1]).all()
    # Half dark and half bright, so the crop spans both fighters. One fighter's own crop would
    # give about -2.0 (all dark) or +2.4 (all bright).
    both = float(((0.5 - MEAN) / DEVIATION).mean())
    assert np.abs(cls[[0, 2]].astype(np.float64) - both).max() < 0.05
    assert embed_fight(tmp_path, _halves, encoder(_MeanSession()), every=2, scene=True) is None
