import hashlib
import io
import zipfile
from pathlib import Path

import httpx
import pytest

from fightprob.video import models
from fightprob.video.models import ModelFile, extract_onnx, fetch_models


def _archive(onnx: bytes, extra_onnx: bool = False) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("20230928/model/deploy.json", "{}")
        bundle.writestr("20230928/model/end2end.onnx", onnx)
        bundle.writestr("20230928/model/run_me.sh", "#!/bin/sh\necho should never be written\n")
        if extra_onnx:
            bundle.writestr("20230928/other/end2end.onnx", b"second")
    return buffer.getvalue()


def test_only_the_model_file_is_taken_from_the_archive() -> None:
    assert extract_onnx(_archive(b"weights")) == b"weights"
    with pytest.raises(ValueError, match="found 2"):
        extract_onnx(_archive(b"weights", extra_onnx=True))


def test_a_model_file_at_the_top_of_the_archive_is_found_too() -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        bundle.writestr("deploy.json", "{}")
        bundle.writestr("end2end.onnx", b"weights")
        bundle.writestr("not_end2end.onnx", b"other")
    assert extract_onnx(buffer.getvalue()) == b"weights"


def test_fetch_verifies_both_hashes_and_writes_only_the_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive = _archive(b"weights")
    good = ModelFile(
        "tiny",
        "https://example.test/tiny.zip",
        hashlib.sha256(archive).hexdigest(),
        hashlib.sha256(b"weights").hexdigest(),
        (416, 416),
    )
    bad = ModelFile("bad", "https://example.test/bad.zip", "0" * 64, good.onnx_sha256, (416, 416))
    monkeypatch.setattr(models, "MODELS", {"tiny": good, "bad": bad})
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        return httpx.Response(200, content=archive)

    client = httpx.Client(transport=httpx.MockTransport(handler))
    with pytest.raises(ValueError, match="archive does not match"):
        fetch_models(tmp_path, ("bad",), client, log=lambda _: None)

    paths = fetch_models(tmp_path, ("tiny",), client, log=lambda _: None)
    assert paths["tiny"].read_bytes() == b"weights"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["tiny.onnx"]  # nothing else extracted

    calls.clear()
    fetch_models(tmp_path, ("tiny",), client, log=lambda _: None)
    assert calls == []  # already present with the pinned hash


def test_a_plain_model_file_is_saved_as_it_comes_and_checked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    digest = hashlib.sha256(b"plain weights").hexdigest()
    good = ModelFile("plain", "https://example.test/model.onnx", digest, digest, (224, 224))
    bad = ModelFile("bad", "https://example.test/bad.onnx", "0" * 64, "0" * 64, (224, 224))
    monkeypatch.setattr(models, "MODELS", {"plain": good, "bad": bad})
    client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=b"plain weights"))
    )
    with pytest.raises(ValueError, match="does not match"):
        fetch_models(tmp_path, ("bad",), client, log=lambda _: None)
    assert (
        fetch_models(tmp_path, ("plain",), client, log=lambda _: None)["plain"].read_bytes()
        == b"plain weights"
    )
    assert sorted(p.name for p in tmp_path.iterdir()) == ["plain.onnx"]


def test_the_encoder_is_pinned_as_a_plain_file() -> None:
    encoder = models.MODELS["dinov2_small"]
    assert encoder.url.endswith(".onnx") and "/resolve/" in encoder.url
    assert encoder.archive_sha256 == encoder.onnx_sha256 and encoder.input_size == (224, 224)
