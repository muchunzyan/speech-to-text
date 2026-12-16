"""Measure audio processed by the inference worker without changing decoding windows."""

from __future__ import annotations

import importlib
import queue
import time
from collections.abc import Iterator
from contextlib import contextmanager, suppress
from types import SimpleNamespace
from typing import Any

from tqdm import tqdm


class AudioProgress:
    def __init__(self, events: Any, event: str = "audio_progress") -> None:
        self.events = events
        self.event = event
        self.last = 0.0

    def __call__(self, done: float, total: float) -> int:
        now = time.monotonic()
        if total > 0 and done > 0 and (now - self.last >= 0.25 or done >= total):
            with suppress(queue.Full):
                self.events.put_nowait(
                    {"event": self.event, "done": float(min(done, total)), "total": float(total)}
                )
                self.last = now
        return 0  # sherpa-onnx stops if its callback returns a non-zero value.


@contextmanager
def mlx_frames(events: Any) -> Iterator[None]:
    """MLX exposes decoded frame counts through its local tqdm binding."""
    module = importlib.import_module("mlx_whisper.transcribe")
    original = module.tqdm
    report = AudioProgress(events)

    class FrameCounter(tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **{**kwargs, "disable": True})
            self.frames = 0

        def update(self, n: int = 1) -> None:
            self.frames += n
            report(self.frames / 100, self.total / 100)

    # The worker handles one recording. Leave the shared tqdm package untouched.
    module.tqdm = SimpleNamespace(tqdm=FrameCounter)
    try:
        yield
    finally:
        module.tqdm = original


@contextmanager
def gigaam_batches(events: Any) -> Iterator[None]:
    """Count speech seconds after each longform batch has finished decoding."""
    import gigaam.model as module

    original = module.DataLoader
    report = AudioProgress(events)

    def batches(dataset: Any, **kwargs: Any) -> Iterator[Any]:
        total = sum(sample.duration for sample in dataset.samples)
        done = 0.0
        events.put({"event": "speech_ready"})
        for batch in original(dataset, **kwargs):
            yield batch
            # The pinned longform loader yields mono 16 kHz audio and unpadded lengths.
            done += batch[1].sum().item() / 16000
            report(done, total)

    module.DataLoader = batches
    try:
        yield
    finally:
        module.DataLoader = original
