"""Pinned model weights (ONNX). Only the model file is taken out of each archive; a plain
`.onnx` file is saved as it comes. Every file is checked against its pinned SHA-256."""

from __future__ import annotations

import hashlib
import io
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from fightprob.data.sources import sha256_of

_OPENMMLAB = "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk"
_RTMO = "https://download.openmmlab.com/mmpose/v1/projects/rtmo/onnx_sdk"
# The ONNX export of Meta's DINOv2-small (Apache-2.0) by onnx-community, at a pinned commit.
_DINOV2 = (
    "https://huggingface.co/onnx-community/dinov2-small/resolve/"
    "8b1f705a3a7f6f062f6bdd21986c1583d3ef105d"
)


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    archive_sha256: str
    onnx_sha256: str
    input_size: tuple[int, int]  # (width, height) the network expects

    def local(self, root: Path) -> Path:
        return root / f"{self.name}.onnx"


# Apache-2.0 weights published by OpenMMLab (MMPose project).
MODELS: dict[str, ModelFile] = {
    model.name: model
    for model in (
        ModelFile(
            "yolox_m_person",
            f"{_OPENMMLAB}/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
            "a000224fd8ba283202bc62d4a5fcdfe353adb9f468777dbac1ea2ada2093adde",
            "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
            (640, 640),
        ),
        ModelFile(
            "yolox_tiny_person",
            f"{_OPENMMLAB}/yolox_tiny_8xb8-300e_humanart-6f3252f9.zip",
            "36e09ca555916253fa1b5d51bec01e48e98e1f0af966c51ce3e844d8c8fc4cfc",
            "ceb11c07298f95c50d7c5abeb906d03340c85f23aa79e3e66966e7fb6c307250",
            (416, 416),
        ),
        ModelFile(
            "rtmpose_m_body",
            f"{_OPENMMLAB}/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
            "f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741",
            "5c0a4bf67953e6d2ac43ce15e77dc9d5d354ae18430a47d2c5963a7bc5683e3c",
            (192, 256),
        ),
        # One-stage: finds every person's keypoints at once, so two tangled fighters can
        # come out as two people where the detector above sees one box.
        ModelFile(
            "rtmo_m_body",
            f"{_RTMO}/rtmo-m_16xb16-600e_body7-640x640-39e78cc4_20231211.zip",
            "6b9d3be1323cc030444f731bbe593ea61f59b9481e23da2f8b60cb4b72136e16",
            "750d872151ff4652f02c738efc3a547e112ce9b688fe920bc17f948e8c3afdac",
            (640, 640),
        ),
        # A frozen image encoder: its class token describes a cropped fighter in 384 numbers.
        ModelFile(
            "dinov2_small",
            f"{_DINOV2}/onnx/model.onnx",
            "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a",
            "f22797eabf810a75e41de68d378541ebea372122b25c4ce3ef25ff618250c20a",
            (224, 224),
        ),
    )
}


def extract_onnx(archive: bytes) -> bytes:
    """Return the single end2end.onnx member of a model archive; touch nothing else."""
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        members = [
            name
            for name in bundle.namelist()
            if name == "end2end.onnx" or name.endswith("/end2end.onnx")
        ]
        if len(members) != 1:
            raise ValueError(f"expected one end2end.onnx in the archive, found {len(members)}")
        return bundle.read(members[0])


def fetch_models(
    root: Path,
    names: tuple[str, ...] = tuple(MODELS),
    client: httpx.Client | None = None,
    log: Callable[[str], None] = print,
) -> dict[str, Path]:
    """Download each model unless a copy with the pinned hash is already present."""
    http = client or httpx.Client(timeout=300.0, follow_redirects=True)
    paths = {}
    try:
        for name in names:
            model = MODELS[name]
            target = model.local(root)
            paths[name] = target
            if target.exists() and sha256_of(target) == model.onnx_sha256:
                log(f"ok       {target.name}")
                continue
            response = http.get(model.url)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != model.archive_sha256:
                raise ValueError(f"{model.url}: archive does not match its pinned sha256")
            plain = model.url.endswith(".onnx")
            onnx = response.content if plain else extract_onnx(response.content)
            if hashlib.sha256(onnx).hexdigest() != model.onnx_sha256:
                raise ValueError(f"{model.url}: model file does not match its pinned sha256")
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            tmp.write_bytes(onnx)
            tmp.replace(target)
            log(f"fetched  {target.name} ({len(onnx):,} bytes)")
    finally:
        if client is None:
            http.close()
    return paths
