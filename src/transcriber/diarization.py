"""Optional, CPU-only speaker diarization using public sherpa-onnx releases."""

from __future__ import annotations

import hashlib
import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

MAX_SPEAKERS = 16
AUTO_THRESHOLD = 0.78
Turn = tuple[float, float, int]

BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
SEGMENTATION = "sherpa-onnx-pyannote-segmentation-3-0"
EMBEDDING = "3dspeaker_speech_eres2net_base_sv_zh-cn_3dspeaker_16k.onnx"
ARCHIVE_HASH = "24615ee884c897d9d2ba09bb4d30da6bb1b15e685065962db5b02e76e4996488"
HASHES = {
    "segmentation.onnx": "220ad67ca923bef2fa91f2390c786097bf305bceb5e261d4af67b38e938e1079",
    EMBEDDING: "f1ee61be04000b50392a63442e5dd9feaea7e81dddd494d3647cf1c3d88a1498",
}


def _valid(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def ready(cache: Path) -> bool:
    return all(_valid(cache / "speakers" / file, digest) for file, digest in HASHES.items())


def _fetch(url: str, target: Path, digest: str) -> None:
    with urllib.request.urlopen(url, timeout=60) as response, target.open("wb") as file:
        shutil.copyfileobj(response, file, 1024 * 1024)
    if not _valid(target, digest):
        raise RuntimeError("Не удалось проверить целостность файлов диаризации")


def prepare(cache: Path, offline: bool) -> Path:
    directory = cache / "speakers"
    if ready(cache):
        return directory
    if offline:
        raise RuntimeError(
            "Для разделения собеседников заранее выполните transcriber models download speakers"
        )
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        staging = Path(tmp)
        if not _valid(directory / "segmentation.onnx", HASHES["segmentation.onnx"]):
            archive = staging / "model.tar.bz2"
            _fetch(
                f"{BASE}/speaker-segmentation-models/{SEGMENTATION}.tar.bz2", archive, ARCHIVE_HASH
            )
            with tarfile.open(archive, "r:bz2") as bundle:
                for source, target in [("model.onnx", "segmentation.onnx"), ("LICENSE", "LICENSE")]:
                    stream = bundle.extractfile(f"{SEGMENTATION}/{source}")
                    if stream is None:
                        raise RuntimeError("Повреждён архив диаризации")
                    with stream, (staging / target).open("wb") as output:
                        shutil.copyfileobj(stream, output)
                    (staging / target).replace(directory / target)
        if not _valid(directory / EMBEDDING, HASHES[EMBEDDING]):
            # The release tag is spelled "recongition" upstream.
            _fetch(
                f"{BASE}/speaker-recongition-models/{EMBEDDING}",
                staging / EMBEDDING,
                HASHES[EMBEDDING],
            )
            (staging / EMBEDDING).replace(directory / EMBEDDING)
    if not ready(cache):
        raise RuntimeError("Повреждены файлы диаризации")
    return directory


def cpu_threads() -> int:
    """Keep spare CPU capacity for the UI, FFmpeg and the recognition worker."""
    return min(5, max(1, (os.cpu_count() or 1) // 2))


def _merge_voices(vectors: dict[int, Any], durations: dict[int, float]) -> dict[int, int]:
    """Combine similar voice profiles, retaining the strongest evidence first."""
    representatives = {}
    mapping = {}
    for key in sorted(durations, key=durations.get, reverse=True):
        vector = vectors.get(key)
        if vector is None:
            continue
        scores = {k: float(vector @ v) for k, v in representatives.items()}
        closest = max(scores, key=scores.get) if scores else None
        if closest is not None and (scores[closest] >= 0.5 or len(scores) >= MAX_SPEAKERS):
            mapping[key] = closest
        else:
            mapping[key] = key
            representatives[key] = vector
    # Very short fragments may not yield an embedding. Keep a distinct label when
    # possible. Beyond the UI limit, leave them to the nearest timed turn in assign().
    remaining = MAX_SPEAKERS - len(representatives)
    missing = sorted(durations.keys() - mapping.keys(), key=durations.get, reverse=True)
    for key in missing[:remaining]:
        mapping[key] = key
    return mapping


def _consolidate(turns: list[Turn], samples: Any, rate: int, config: Any) -> list[Turn]:
    """Compare short voice samples across distant portions of a long recording."""
    import numpy as np
    import sherpa_onnx as sherpa

    spans = defaultdict(list)
    durations = defaultdict(float)
    for start, end, speaker in turns:
        spans[speaker].append((start, end))
        durations[speaker] += end - start
    if len(spans) < 2 or (len(samples) < rate * 120 and len(spans) <= MAX_SPEAKERS):
        return turns

    extractor = sherpa.SpeakerEmbeddingExtractor(config)
    vectors = {}
    for key, intervals in spans.items():
        # Bound additional inference to six seconds per candidate, independent of file length.
        longest = sorted(intervals, key=lambda span: span[1] - span[0], reverse=True)[:3]
        clips = [samples[round(a * rate) : round(min(b, a + 6) * rate)] for a, b in longest]
        clip = np.concatenate(clips)[: 6 * rate]
        if len(clip) < rate // 4:
            continue
        stream = extractor.create_stream()
        stream.accept_waveform(rate, clip)
        stream.input_finished()
        if extractor.is_ready(stream):
            vector = np.asarray(extractor.compute(stream))
            norm = np.linalg.norm(vector)
            if norm > 0:
                vectors[key] = vector / norm
    mapping = _merge_voices(vectors, durations)
    return [(start, end, mapping[key]) for start, end, key in turns if key in mapping]


def detect(
    audio: str, directory: Path, count: int, callback: Callable[[int, int], int] | None = None
) -> list[tuple[float, float, int]]:
    import sherpa_onnx as sherpa
    import soundfile

    threads = cpu_threads()
    cfg = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            num_threads=threads,
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(
                model=str(directory / "segmentation.onnx")
            ),
        ),
        embedding=sherpa.SpeakerEmbeddingExtractorConfig(
            model=str(directory / EMBEDDING), num_threads=threads
        ),
        clustering=sherpa.FastClusteringConfig(num_clusters=count or -1, threshold=AUTO_THRESHOLD),
    )
    if not cfg.validate():
        raise RuntimeError("Не удалось настроить разделение собеседников")
    detector = sherpa.OfflineSpeakerDiarization(cfg)
    samples, rate = soundfile.read(audio, dtype="float32")
    if rate != detector.sample_rate or samples.ndim != 1:
        raise ValueError("Для диаризации нужен монофайл 16 кГц")
    turns = detector.process(samples, callback=callback).sort_by_start_time()
    result = [(turn.start, turn.end, turn.speaker) for turn in turns]
    if count:
        return result
    del detector
    return _consolidate(result, samples, rate, cfg.embedding)


def _units(segment: dict[str, Any]) -> list[tuple[float, float, str]]:
    """Use source text slices to keep punctuation and spacing intact."""
    text = segment["text"]
    words = segment.get("words") or []
    fallback = [(segment["start"], segment["end"], text)]
    if not words:
        return fallback
    offsets = []
    cursor = 0
    for word in words:
        token = word["word"].strip()
        pos = text.find(token, cursor)
        if not token or pos < 0:
            return fallback
        offsets.append(pos if offsets else 0)
        cursor = pos + len(token)
    offsets.append(len(text))
    return [(w["start"], w["end"], text[offsets[i] : offsets[i + 1]]) for i, w in enumerate(words)]


def assign(
    segments: list[dict[str, Any]], turns: list[tuple[float, float, int]]
) -> list[dict[str, Any]]:
    """Split ASR segments at speaker changes, preferring maximum overlap then nearest turn."""
    if not turns:
        return segments
    result = []
    ids: dict[int, int] = {}
    first = 0
    for segment in segments:
        group = None
        for start, end, text in _units(segment):
            while (
                first + 1 < len(turns) and turns[first + 1][1] <= start and turns[first][1] <= start
            ):
                first += 1
            best = first
            score = float("-inf")
            for index in range(first, len(turns)):
                left, right, _ = turns[index]
                overlap = min(right, end) - max(left, start)
                if overlap > score:
                    best, score = index, overlap
                if left > end:
                    break
            speaker = turns[best][2]
            number = ids.setdefault(speaker, len(ids) + 1)
            if group is None or group["speaker_id"] != number:
                group = {
                    "speaker_id": number,
                    "speaker": f"Собеседник {number}",
                    "start": start,
                    "end": end,
                    "text": text,
                }
                result.append(group)
            else:
                group["text"] += text
                group["end"] = max(group["end"], end)
    return result


def dialogue(segments: list[dict[str, Any]]) -> str:
    lines = []
    previous = None
    for segment in segments:
        if segment["speaker_id"] == previous:
            lines[-1] += " " + segment["text"]
        else:
            lines.append(f"{segment['speaker']}: {segment['text']}")
        previous = segment["speaker_id"]
    return "\n\n".join(lines)
