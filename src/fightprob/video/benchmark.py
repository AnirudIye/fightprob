"""Throughput check: how long would one full fight take to process on this machine?

Decodes a stretch of video, finds the people in each frame, and estimates the pose of
the two largest (the fighters). Needs the optional `video` dependency group.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from fightprob.video.models import MODELS


@dataclass
class BenchmarkResult:
    width: int
    height: int
    video_fps: float
    video_seconds: float
    frames_timed: int
    decode_fps: float
    detect_fps: float
    pose_fps: float
    people_per_frame: float
    pipeline_fps: float
    detect_device: str
    pose_device: str

    def minutes_for_full_video(self, stride: int = 1) -> float:
        """Estimated minutes to process the whole file, taking every `stride`-th frame."""
        total_frames = self.video_fps * self.video_seconds
        decode = total_frames / self.decode_fps  # every frame is decoded
        inference = total_frames / stride * (1 / self.detect_fps + 1 / self.pose_fps)
        return (decode + inference) / 60


def run_benchmark(
    video: Path,
    models_dir: Path,
    *,
    start_s: float = 120.0,
    seconds: float = 20.0,
    detector: str = "yolox_m_person",
    pose: str = "rtmpose_m_body",
    device: str = "mps",
    max_people: int = 2,
) -> BenchmarkResult:
    import cv2
    import numpy as np
    import onnxruntime as ort
    from rtmlib import YOLOX, RTMPose

    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"cannot open {video}")
    video_fps = capture.get(cv2.CAP_PROP_FPS)
    frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    video_seconds = frame_count / video_fps
    capture.set(cv2.CAP_PROP_POS_MSEC, min(start_s, max(video_seconds - seconds, 0)) * 1000)

    started = time.perf_counter()
    frames: list[Any] = []
    while len(frames) < int(seconds * video_fps):
        ok, frame = capture.read()
        if not ok:
            break
        frames.append(frame)
    decode_s = time.perf_counter() - started
    capture.release()
    if not frames:
        raise ValueError(f"no frames could be read from {video}")

    ort.set_default_logger_severity(3)  # errors only

    def load(tool: Any, name: str, warm_up: Any) -> tuple[Any, str]:
        """Load on the preferred device; fall back to the CPU if the model cannot run there."""
        model = MODELS[name]
        for candidate in dict.fromkeys((device, "cpu")):
            try:
                loaded = tool(
                    str(model.local(models_dir)),
                    model_input_size=model.input_size,
                    backend="onnxruntime",
                    device=candidate,
                )
                warm_up(loaded)  # the first call compiles the model for the device
                return loaded, candidate
            except Exception:  # noqa: BLE001 - any failure here means "try the next device"
                if candidate == "cpu":
                    raise
        raise AssertionError("unreachable")

    whole_frame = [[0, 0, width, height]]
    detect_model, detect_device = load(YOLOX, detector, lambda m: m(frames[0]))
    pose_model, pose_device = load(RTMPose, pose, lambda m: m(frames[0], bboxes=whole_frame))

    detect_s = pose_s = 0.0
    people = 0
    for frame in frames:
        tick = time.perf_counter()
        boxes = np.asarray(detect_model(frame)).reshape(-1, 4)
        detect_s += time.perf_counter() - tick
        if len(boxes):
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            boxes = boxes[np.argsort(-areas)[:max_people]]
            tick = time.perf_counter()
            pose_model(frame, bboxes=boxes)
            pose_s += time.perf_counter() - tick
            people += len(boxes)

    count = len(frames)
    return BenchmarkResult(
        width=width,
        height=height,
        video_fps=video_fps,
        video_seconds=video_seconds,
        frames_timed=count,
        decode_fps=count / decode_s,
        detect_fps=count / detect_s,
        pose_fps=count / pose_s if pose_s else float("inf"),
        people_per_frame=people / count,
        pipeline_fps=count / (decode_s + detect_s + pose_s),
        detect_device=detect_device,
        pose_device=pose_device,
    )
