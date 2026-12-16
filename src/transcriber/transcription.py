from __future__ import annotations

import importlib.util
import io
import multiprocessing
import os
import queue
import time
from collections.abc import Callable
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from huggingface_hub import snapshot_download
from tqdm.auto import tqdm

from transcriber import diarization
from transcriber import gigaam_backend as giga
from transcriber.exporters import normalize_segments, write_exports
from transcriber.media import extract_audio
from transcriber.models import (
    default_model_cache_directory,
    detect_device_capabilities,
    find_cached_model,
    get_model_profile,
    inference_engine,
    model_repository,
)
from transcriber.progress import AudioProgress, mlx_frames

ProgressCallback = Callable[[str, float, str], None]
CancelCallback = Callable[[], bool]

# Long recordings are decoded in ~30-second windows. Reusing the previous window as a prompt can
# make a single mistaken phrase feed itself indefinitely. OpenAI Whisper documents disabling this
# option as the primary mitigation for repetition loops. A slightly stricter compression threshold
# also triggers temperature fallback earlier for highly repetitive output.
WHISPER_DECODING_OPTIONS: dict[str, Any] = {
    "condition_on_previous_text": False,
    "compression_ratio_threshold": 2.0,
}


class TranscriptionCancelled(RuntimeError):
    """Raised when the user cancels an active job."""


@dataclass(frozen=True, slots=True)
class TranscriptionRequest:
    source: Path
    original_name: str
    output_dir: Path
    model_profile: str = "balanced"
    language: str | None = "ru"
    initial_prompt: str | None = None
    offline: bool = False
    speaker_count: int | None = None  # None disables diarization, zero selects automatic counting.
    is_cancelled: CancelCallback | None = None
    model_cache_dir: Path = field(default_factory=default_model_cache_directory)


@dataclass(frozen=True, slots=True)
class TranscriptionResult:
    text: str
    language: str | None
    segments: list[dict[str, Any]]
    files: dict[str, Path]


def _format_bytes(value: float) -> str:
    size = float(value)
    for unit in ("Б", "КБ", "МБ", "ГБ"):
        if size < 1024 or unit == "ГБ":
            return f"{size:.1f} {unit}" if unit != "Б" else f"{size:.0f} {unit}"
        size /= 1024
    return f"{size:.1f} ГБ"


def _format_elapsed(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, secs = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _can_overlap(request: TranscriptionRequest, audio: Path) -> bool:
    if request.speaker_count is None or (os.cpu_count() or 1) < 8:
        return False
    device = detect_device_capabilities()
    if not device.gpu_acceleration or device.memory_gb < 16:
        return False
    # Keep short clips and very large decoded waveforms on the low-memory path.
    if not audio.is_file() or not (30 * 32000 <= audio.stat().st_size <= device.memory_gb * 2**25):
        return False
    return diarization.ready(request.model_cache_dir)


def _speakers_in_child(audio: str, cache: Path, count: int, events: Any) -> None:
    try:
        turns = diarization.detect(
            audio, cache / "speakers", count, AudioProgress(events, "speaker_progress")
        )
        events.put({"event": "speaker_result", "ok": True, "turns": turns})
    except Exception as exc:
        events.put({"event": "speaker_result", "ok": False, "error": str(exc)})


def _apply_turns(raw: dict[str, Any], turns: list[diarization.Turn]) -> None:
    segments = raw.get("segments") or []
    if turns:
        segments = diarization.assign(segments, turns)
    raw["segments"] = normalize_segments(segments)
    if turns and raw["segments"]:
        raw["text"] = diarization.dialogue(raw["segments"])


def _transcribe_in_child(
    audio_path: str,
    model_path: str,
    language: str | None,
    initial_prompt: str | None,
    engine: str,
    result_queue: Any,
    speaker_count: int | None = None,
    cache: Path | None = None,
    offline: bool = False,
    parallel: bool = False,
) -> None:
    """Run inference in a child process so an active job can be cancelled."""
    try:
        turns = []
        if speaker_count is not None and not parallel:
            assert cache is not None
            if not diarization.ready(cache):
                result_queue.put({"event": "speaker_download"})
            directory = diarization.prepare(cache, offline)
            result_queue.put({"event": "diarizing"})
            turns = diarization.detect(
                audio_path,
                directory,
                speaker_count,
                AudioProgress(result_queue, "speaker_progress"),
            )
            result_queue.put({"event": "asr"})
        if engine == "gigaam":
            if parallel:
                import torch

                # Limit only this worker while sherpa-onnx is also using the CPU.
                torch.set_num_threads(min(4, torch.get_num_threads()))
            raw_result = giga.transcribe(
                audio_path,
                Path(model_path),
                language,
                result_queue,
                word_timestamps=parallel or bool(turns),
            )
        elif engine == "mlx":
            raw_result = _transcribe_with_mlx(
                audio_path,
                model_path,
                language,
                initial_prompt,
                result_queue,
                word_timestamps=parallel or bool(turns),
            )
        elif engine == "ctranslate2":
            raw_result = _transcribe_with_faster_whisper(
                audio_path,
                model_path,
                language,
                initial_prompt,
                result_queue,
                word_timestamps=parallel or bool(turns),
            )
        else:
            raise RuntimeError(f"Неизвестный движок распознавания: {engine}")
        if not parallel:
            _apply_turns(raw_result, turns)
        result_queue.put(
            {
                "event": "result",
                "ok": True,
                "text": str(raw_result.get("text", "")).strip(),
                "language": raw_result.get("language", language),
                "segments": raw_result.get("segments") or [],
            }
        )
    except Exception as exc:
        result_queue.put({"event": "result", "ok": False, "error": f"{type(exc).__name__}: {exc}"})


def _transcribe_with_mlx(
    audio_path: str,
    model_path: str,
    language: str | None,
    initial_prompt: str | None,
    result_queue: Any,
    word_timestamps: bool = False,
) -> dict[str, Any]:
    import mlx.core as mx
    import mlx_whisper
    from mlx_whisper.load_models import load_model
    from mlx_whisper.transcribe import ModelHolder

    model = load_model(model_path, dtype=mx.float16)
    ModelHolder.model = model
    ModelHolder.model_path = model_path
    result_queue.put({"event": "model_loaded"})
    kwargs: dict[str, Any] = {
        "path_or_hf_repo": model_path,
        "verbose": None,
        **WHISPER_DECODING_OPTIONS,
    }
    if word_timestamps:
        kwargs["word_timestamps"] = True
    if language:
        kwargs["language"] = language
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    with mlx_frames(result_queue):
        return mlx_whisper.transcribe(audio_path, **kwargs)


def _transcribe_with_faster_whisper(
    audio_path: str,
    model_path: str,
    language: str | None,
    initial_prompt: str | None,
    result_queue: Any,
    word_timestamps: bool = False,
) -> dict[str, Any]:
    import ctranslate2
    from faster_whisper import WhisperModel

    device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
    compute_type = "float16" if device == "cuda" else "int8"
    try:
        model = WhisperModel(model_path, device=device, compute_type=compute_type)
    except (OSError, RuntimeError):
        if device != "cuda":
            raise
        # A driver can expose an NVIDIA GPU while optional CUDA/cuDNN DLLs are missing.
        # Keep the application usable by falling back to the always-available CPU backend.
        device = "cpu"
        compute_type = "int8"
        model = WhisperModel(model_path, device=device, compute_type=compute_type)
    result_queue.put({"event": "model_loaded", "device": device, "compute_type": compute_type})
    kwargs: dict[str, Any] = {
        "condition_on_previous_text": WHISPER_DECODING_OPTIONS["condition_on_previous_text"],
        "compression_ratio_threshold": WHISPER_DECODING_OPTIONS["compression_ratio_threshold"],
    }
    if word_timestamps:
        kwargs["word_timestamps"] = True
    if language:
        kwargs["language"] = language
    if initial_prompt:
        kwargs["initial_prompt"] = initial_prompt
    segment_iterator, info = model.transcribe(audio_path, **kwargs)
    report = AudioProgress(result_queue)
    segments = []
    for segment in segment_iterator:
        segments.append(
            {
                "start": segment.start,
                "end": segment.end,
                "text": segment.text,
                "words": [
                    {"word": w.word, "start": w.start, "end": w.end} for w in (segment.words or [])
                ]
                if word_timestamps
                else [],
            }
        )
        report(segment.end, getattr(info, "duration", 0))
    return {
        "text": "".join(str(segment["text"]) for segment in segments).strip(),
        "language": info.language or language,
        "segments": segments,
    }


def _download_model_in_child(repository: str, cache_dir: str, result_queue: Any) -> None:
    """Download a model in an isolated process so a stalled transfer can be killed."""

    class DownloadTqdm(tqdm):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            kwargs["file"] = io.StringIO()
            kwargs["leave"] = False
            super().__init__(*args, **kwargs)

        def update(self, n: int | float | None = 1) -> bool | None:
            result = super().update(n)
            with suppress(queue.Full):
                result_queue.put_nowait(
                    {
                        "event": "progress",
                        "downloaded": float(self.n),
                        "total": float(self.total or 0),
                    }
                )
            return result

    try:
        if repository in giga.TOKENIZERS:

            def report(received: int) -> None:
                with suppress(queue.Full):
                    result_queue.put_nowait({"event": "progress", "downloaded": received})

            directory = giga.download(repository, Path(cache_dir) / repository, report)
            result_queue.put({"event": "result", "ok": True, "path": str(directory)})
            return
        model_path = snapshot_download(
            repo_id=repository,
            cache_dir=cache_dir,
            tqdm_class=DownloadTqdm,
            max_workers=4,
        )
        result_queue.put({"event": "result", "ok": True, "path": model_path})
    except Exception as exc:
        result_queue.put({"event": "result", "ok": False, "error": f"{type(exc).__name__}: {exc}"})


class LocalTranscriber:
    @staticmethod
    def _cancelled(request: TranscriptionRequest) -> bool:
        return bool(request.is_cancelled and request.is_cancelled())

    def _check_cancelled(self, request: TranscriptionRequest) -> None:
        if self._cancelled(request):
            raise TranscriptionCancelled("Транскрипция отменена")

    def _ensure_model(
        self,
        request: TranscriptionRequest,
        progress: ProgressCallback,
    ) -> Path:
        profile = get_model_profile(request.model_profile)
        repository = model_repository(profile)
        cached = find_cached_model(repository, request.model_cache_dir)
        if cached is not None:
            progress(
                "loading_model",
                10,
                f"{profile.model_name} уже скачана — загружаем её с диска",
            )
            return cached
        if request.offline:
            raise RuntimeError(
                f"{profile.model_name} не скачана, а приложение запущено в офлайн-режиме. "
                f"Выполните: transcriber models download {profile.key}"
            )

        progress(
            "downloading_model",
            7,
            f"Скачиваем {profile.model_name} ({profile.size_hint}). Это требуется только один раз.",
        )
        model_path = self._download_model(request, progress)
        self._check_cancelled(request)
        progress("loading_model", 10, f"{profile.model_name} скачана — загружаем модель")
        return Path(model_path)

    def _download_model(
        self,
        request: TranscriptionRequest,
        progress: ProgressCallback,
    ) -> Path:
        profile = get_model_profile(request.model_profile)
        context = multiprocessing.get_context("spawn")
        result_queue = context.Queue(maxsize=64)
        process = context.Process(
            target=_download_model_in_child,
            args=(model_repository(profile), str(request.model_cache_dir), result_queue),
            name="model-download",
        )
        process.start()
        started_at = time.monotonic()
        last_report = 0.0
        download_size = sum(giga.files(profile.gigaam).values()) if profile.gigaam else 0
        payload: dict[str, Any] | None = None
        try:
            while process.is_alive():
                if self._cancelled(request):
                    process.terminate()
                    process.join(timeout=3)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=1)
                    raise TranscriptionCancelled("Скачивание модели отменено")
                try:
                    while True:
                        event = result_queue.get_nowait()
                        if event.get("event") == "result":
                            payload = event
                        elif event.get("event") == "progress":
                            downloaded = max(last_report, float(event.get("downloaded", 0)))
                            last_report = downloaded
                except queue.Empty:
                    pass

                elapsed = _format_elapsed(time.monotonic() - started_at)
                if last_report:
                    message = (
                        f"Скачиваем {profile.model_name}: получено "
                        f"{_format_bytes(last_report)}, прошло {elapsed}. "
                        "Это требуется только один раз."
                    )
                else:
                    message = (
                        f"Подключаемся для скачивания {profile.model_name} "
                        f"({profile.size_hint}) — прошло {elapsed}."
                    )
                fraction = min(1, last_report / download_size) if download_size else 0
                progress("downloading_model", 7 + 3 * fraction, message)
                process.join(timeout=0.5)

            if payload is None:
                try:
                    while True:
                        event = result_queue.get(timeout=2)
                        if event.get("event") == "result":
                            payload = event
                            break
                except queue.Empty as exc:
                    raise RuntimeError(
                        f"Процесс скачивания завершился без результата (код {process.exitcode})"
                    ) from exc
            if payload is None or not payload.get("ok"):
                error = payload.get("error") if payload else None
                raise RuntimeError(error or "Неизвестная ошибка скачивания модели")
            return Path(payload["path"])
        finally:
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
            result_queue.close()

    def _run_inference(
        self,
        request: TranscriptionRequest,
        audio_path: Path,
        model_path: Path,
        progress: ProgressCallback,
    ) -> dict[str, Any]:
        context = multiprocessing.get_context("spawn")
        engine = get_model_profile(request.model_profile).engine(inference_engine())
        parallel = _can_overlap(request, audio_path)
        result_queue = context.Queue(maxsize=8)
        process = context.Process(
            target=_transcribe_in_child,
            args=(
                str(audio_path),
                str(model_path),
                request.language,
                request.initial_prompt,
                engine,
                result_queue,
                request.speaker_count,
                request.model_cache_dir,
                request.offline,
                parallel,
            ),
            name=f"{engine}-inference",
        )
        workers = {"result": process}
        if parallel:
            workers["speaker_result"] = context.Process(
                target=_speakers_in_child,
                args=(
                    str(audio_path),
                    request.model_cache_dir,
                    request.speaker_count,
                    result_queue,
                ),
                name="diarization",
            )
        # Upload and preparation occupy 0–10%, optional diarization 10–28%.
        # Reserve the last percent for export, and 100% for successful completion.
        loading = 28 if request.speaker_count is not None else 10
        recognition = loading + 2
        device = ""
        pending = set(workers)
        turns = []
        started = []
        try:
            for worker in workers.values():
                worker.start()
                started.append(worker)
            if parallel:
                progress("parallel_voices", 0, "")
            while pending:
                if self._cancelled(request):
                    raise TranscriptionCancelled("Транскрипция отменена")
                try:
                    event = result_queue.get(timeout=0.25)
                except queue.Empty:
                    for key in pending:
                        if not workers[key].is_alive():
                            code = workers[key].exitcode
                            raise RuntimeError(
                                f"{workers[key].name} завершился без результата (код {code})"
                            ) from None
                    continue
                kind = event["event"]
                if kind in workers:
                    if not event.get("ok"):
                        raise RuntimeError(event.get("error") or "Ошибка обработки записи")
                    pending.remove(kind)
                    if kind == "result":
                        payload = event
                    else:
                        turns = event["turns"]
                    if parallel:
                        progress("parallel_asr" if kind == "result" else "parallel_voices", 100, "")
                    continue
                if parallel:
                    if kind == "speaker_progress":
                        progress("parallel_voices", 99 * event["done"] / event["total"], "")
                    elif kind == "audio_progress":
                        progress(
                            "parallel_asr",
                            99 * event["done"] / event["total"],
                            f"{_format_elapsed(event['done'])} из "
                            f"{_format_elapsed(event['total'])}",
                        )
                    elif kind in {"model_loaded", "speech_ready"}:
                        progress("parallel_asr", 0, "")
                    continue
                if kind == "speaker_download":
                    progress(kind, 10, "Скачиваем модуль диаризации (~47 МБ)")
                elif kind in {"diarizing", "speaker_progress"}:
                    part = event.get("done", 0) / event.get("total", 1)
                    progress("diarizing", 10 + 18 * part, "Определяем, кто и когда говорит")
                elif kind == "asr":
                    progress("loading_model", loading, "Загружаем модель распознавания")
                elif kind == "model_loaded":
                    device = {"cuda": "GPU", "mps": "Metal", "cpu": "CPU"}.get(
                        event.get("device"), ""
                    )
                    if engine == "gigaam":
                        progress("detecting_speech", loading + 1, "Находим участки речи в записи")
                    else:
                        progress("transcribing", recognition, "Распознаём речь локально")
                elif kind == "speech_ready":
                    progress("transcribing", recognition, "Распознаём речь локально")
                elif kind == "audio_progress":
                    done, total = event["done"], event["total"]
                    percent = recognition + (99 - recognition) * done / total
                    unit = "речи" if engine == "gigaam" else "записи"
                    suffix = f" · {device}" if device else ""
                    progress(
                        "transcribing",
                        percent,
                        f"Обработано {_format_elapsed(done)} из "
                        f"{_format_elapsed(total)} {unit}{suffix}",
                    )
            if parallel:
                _apply_turns(payload, turns)
            return payload
        finally:
            for worker in started:
                if not pending:
                    worker.join(timeout=1)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(timeout=2)
                    if worker.is_alive():
                        worker.kill()
                        worker.join(timeout=1)
            result_queue.close()

    def transcribe(
        self, request: TranscriptionRequest, progress: ProgressCallback
    ) -> TranscriptionResult:
        profile = get_model_profile(request.model_profile)
        self._check_cancelled(request)
        engine = profile.engine(inference_engine())
        package = {"mlx": "mlx_whisper", "ctranslate2": "faster_whisper", "gigaam": "gigaam"}[
            engine
        ]
        if importlib.util.find_spec(package) is None:
            raise RuntimeError(f"{package} не установлен. Переустановите зависимости проекта.")
        progress("preparing", 6, "Подготавливаем аудиодорожку")
        try:
            audio_path = extract_audio(
                request.source,
                request.output_dir / "prepared-audio.wav",
                is_cancelled=lambda: self._cancelled(request),
            )
        except InterruptedError as exc:
            raise TranscriptionCancelled("Подготовка аудио отменена") from exc

        model_path = self._ensure_model(request, progress)
        self._check_cancelled(request)
        raw_result = self._run_inference(request, audio_path, model_path, progress)
        text = raw_result["text"]
        detected_language = raw_result["language"]
        segments = raw_result["segments"]

        progress("exporting", 99, "Формируем файлы результата")
        self._check_cancelled(request)
        files = write_exports(
            output_dir=request.output_dir,
            original_name=request.original_name,
            model=model_repository(profile),
            language=str(detected_language) if detected_language else None,
            text=text,
            segments=segments,
        )
        audio_path.unlink(missing_ok=True)
        progress("completed", 100, "Транскрипция завершена")
        return TranscriptionResult(
            text=text,
            language=str(detected_language) if detected_language else None,
            segments=segments,
            files=files,
        )
