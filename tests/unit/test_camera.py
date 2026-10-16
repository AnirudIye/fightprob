import numpy as np
import pytest

from fightprob.video.camera import apply, background_mask, background_motion, to_full_size, zoom


def _texture(seed: int = 0, size: tuple[int, int] = (360, 640)) -> np.ndarray:
    """A background with plenty of corners: random blocks, blurred a little."""
    rng = np.random.default_rng(seed)
    small = rng.integers(0, 255, (size[0] // 8, size[1] // 8), dtype=np.uint8)
    return np.kron(small, np.ones((8, 8), np.uint8))


def _moved(image: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.warpAffine(image, matrix, (image.shape[1], image.shape[0]), borderValue=128)


def test_a_pan_and_a_zoom_of_the_background_are_recovered() -> None:
    before = _texture()
    angle, scale, shift = 0.0, 1.03, (6.0, -4.0)
    truth = np.array(
        [[scale * np.cos(angle), -scale * np.sin(angle), shift[0]],
         [scale * np.sin(angle), scale * np.cos(angle), shift[1]]]
    )  # fmt: skip
    after = _moved(before, truth)
    mask = np.full(before.shape, 255, np.uint8)
    mask[:40], mask[-40:], mask[:, :40], mask[:, -40:] = 0, 0, 0, 0  # edges go out of view
    fitted, agreed = background_motion(before, after, mask)
    assert fitted is not None and agreed >= 30
    assert fitted == pytest.approx(truth, abs=0.05)
    assert zoom(fitted) == pytest.approx(1.03, abs=0.005)


def test_a_cut_to_another_camera_gives_no_transform() -> None:
    mask = np.full((360, 640), 255, np.uint8)
    fitted, _ = background_motion(_texture(0), _texture(1), mask)
    assert fitted is None


def test_people_and_the_bar_are_left_out_of_the_background() -> None:
    boxes = np.array([[100, 100, 300, 600], [np.nan] * 4], np.float32)
    mask = background_mask((360, 640), boxes, bar_top=0.85, scale=0.5)
    assert mask[150, 100] == 0  # inside the first person, at half size
    assert mask[150, 30] == 255
    assert (mask[int(0.85 * 360) :] == 0).all()


def test_a_transform_from_shrunk_looks_works_on_full_size_points() -> None:
    small = np.array([[1.0, 0.0, 5.0], [0.0, 1.0, -2.0]])
    full = to_full_size(small, scale=0.5)
    assert apply(full, np.array([[100.0, 200.0]])) == pytest.approx(np.array([[110.0, 196.0]]))
