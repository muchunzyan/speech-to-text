from __future__ import annotations

import json
import math
import queue
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

from transcriber.diarization import dialogue
from transcriber.exporters import write_exports
from transcriber.models import default_model_cache_directory
from transcriber.progress import ParallelProgress
from transcriber.transcription import (
    LocalTranscriber,
    TranscriptionCancelled,
    TranscriptionRequest,
    TranscriptionResult,
)


class Transcriber(Protocol):
    def transcribe(self, request: TranscriptionRequest, progress: Any) -> TranscriptionResult: ...


@dataclass(slots=True)
class Job:
    id: str
    original_name: str
    input_path: Path
    output_dir: Path
    model_profile: str
    language: str | None
    initial_prompt: str | None
    offline: bool
    model_cache_dir: Path
    speaker_count: int | None = None
    speakers: dict[int, str] = field(default_factory=dict)
    status: str = "uploading"
    stage: str = "uploading"
    progress: int = 0
    message: str = "Загружаем файл"
    text: str | None = None
    detected_language: str | None = None
    error: str | None = None
    result_files: dict[str, Path] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    started_monotonic: float | None = field(default=None, repr=False)
    finished_monotonic: float | None = field(default=None, repr=False)
    parallel: ParallelProgress = field(default_factory=ParallelProgress, repr=False)
    recognition_start: tuple[float, float] | None = field(default=None, repr=False)
    estimated_finish: float | None = field(default=None, repr=False)
    created_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def public(self) -> dict[str, Any]:
        downloads = {kind: f"/api/jobs/{self.id}/download/{kind}" for kind in self.result_files}
        now = time.monotonic()
        elapsed_seconds = None
        if self.started_monotonic is not None:
            end = self.finished_monotonic if self.finished_monotonic is not None else now
            elapsed_seconds = round(end - self.started_monotonic, 1)
        remaining = None
        if (
            self.status == "processing"
            and self.stage == "transcribing"
            and self.estimated_finish is not None
            and self.estimated_finish > now
        ):
            remaining = math.ceil(self.estimated_finish - now)
        return {
            "id": self.id,
            "original_name": self.original_name,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "text": self.text,
            "speakers": self.speakers,
            "diarize": self.speaker_count is not None,
            "language": self.detected_language,
            "error": self.error,
            "downloads": downloads,
            "can_cancel": self.status in {"queued", "processing", "cancelling"},
            "indeterminate": False,
            "estimated_remaining_seconds": remaining,
            "elapsed_seconds": elapsed_seconds,
            "created_at": self.created_at,
        }


class JobManager:
    def __init__(
        self,
        transcriber: Transcriber | None = None,
        models_dir: Path | None = None,
    ) -> None:
        self.root = Path(tempfile.mkdtemp(prefix="local-transcriber-"))
        self.models_dir = models_dir or default_model_cache_directory()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self._transcriber = transcriber or LocalTranscriber()
        self._jobs: dict[str, Job] = {}
        self._jobs_lock = threading.RLock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._worker, name="transcription-worker", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        with self._jobs_lock:
            for job in self._jobs.values():
                if job.status in {"queued", "processing", "cancelling"}:
                    job.cancel_event.set()
        self._queue.put(None)
        if self._thread:
            self._thread.join(timeout=5)
        if not self._thread or not self._thread.is_alive():
            shutil.rmtree(self.root, ignore_errors=True)

    def reserve(
        self,
        original_name: str,
        model_profile: str,
        language: str | None,
        initial_prompt: str | None,
        offline: bool,
        speaker_count: int | None = None,
    ) -> Job:
        job_id = uuid.uuid4().hex
        job_dir = self.root / job_id
        job_dir.mkdir(parents=True)
        safe_suffix = Path(original_name).suffix.lower()
        input_path = job_dir / f"input{safe_suffix}"
        job = Job(
            id=job_id,
            original_name=original_name,
            input_path=input_path,
            output_dir=job_dir / "results",
            model_profile=model_profile,
            language=language,
            initial_prompt=initial_prompt,
            offline=offline,
            speaker_count=speaker_count,
            model_cache_dir=self.models_dir,
        )
        with self._jobs_lock:
            self._jobs[job_id] = job
        return job

    def rename_speakers(self, job_id: str, names: dict[int, str]) -> Job:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "completed" or not job.speakers:
                raise KeyError(job_id)
            names = {key: value.strip() for key, value in names.items()}
            if names.keys() != job.speakers.keys() or any(
                not value or len(value) > 80 or not value.isprintable() for value in names.values()
            ):
                raise ValueError("Укажите для каждого собеседника имя до 80 символов")
            data = json.loads(job.result_files["json"].read_text(encoding="utf-8"))
            for segment in data["segments"]:
                segment["speaker"] = names[segment["speaker_id"]]
            text = dialogue(data["segments"])
            with tempfile.TemporaryDirectory(dir=job.output_dir) as tmp:
                files = write_exports(
                    Path(tmp),
                    job.original_name,
                    data["model"],
                    job.detected_language,
                    text,
                    data["segments"],
                )
                for kind, file in files.items():
                    file.replace(job.result_files[kind])
            job.text = text
            job.speakers = names
            return job

    def enqueue(self, job_id: str) -> None:
        with self._jobs_lock:
            job = self._jobs[job_id]
            job.status = "queued"
            job.stage = "queued"
            job.progress = 5
            job.message = "Задание добавлено в очередь"
        self._queue.put(job_id)

    def fail_upload(self, job_id: str, message: str) -> None:
        with self._jobs_lock:
            job = self._jobs[job_id]
            job.status = "failed"
            job.stage = "failed"
            job.message = "Не удалось загрузить файл"
            job.error = message

    def cancel(self, job_id: str) -> Job | None:
        with self._jobs_lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status in {"completed", "failed", "cancelled"}:
                return job
            job.cancel_event.set()
            if job.status in {"uploading", "queued"}:
                job.status = "cancelled"
                job.stage = "cancelled"
                job.message = "Задание отменено"
            else:
                job.status = "cancelling"
                job.stage = "cancelling"
                job.message = "Останавливаем обработку…"
            return job

    def get(self, job_id: str) -> Job | None:
        with self._jobs_lock:
            return self._jobs.get(job_id)

    def is_model_active(self, model_profile: str) -> bool:
        with self._jobs_lock:
            return any(
                job.model_profile == model_profile
                and job.status in {"queued", "processing", "cancelling"}
                for job in self._jobs.values()
            )

    def _update(self, job_id: str, stage: str, progress: float, message: str) -> None:
        with self._jobs_lock:
            job = self._jobs[job_id]
            if job.cancel_event.is_set():
                return
            if stage in {"parallel_asr", "parallel_voices"}:
                progress, message, job.estimated_finish = job.parallel.update(
                    stage, progress, message, time.monotonic()
                )
                stage = "transcribing"
            elif stage == "transcribing":
                now = time.monotonic()
                # Use unrounded audio progress. Exclude preparation, downloads and diarization.
                if job.recognition_start is None:
                    job.recognition_start = now, progress
                else:
                    started, baseline = job.recognition_start
                    if baseline < progress < 99:
                        seconds_per_point = (now - started) / (progress - baseline)
                        job.estimated_finish = now + seconds_per_point * (99 - progress)
                    elif progress >= 99:
                        job.estimated_finish = None
            else:
                job.recognition_start = None
                job.estimated_finish = None
            job.stage = stage
            job.progress = max(job.progress, min(int(progress), 99))
            job.message = message

    def _worker(self) -> None:
        while True:
            job_id = self._queue.get()
            if job_id is None:
                self._queue.task_done()
                return
            job = self.get(job_id)
            if job is None:
                self._queue.task_done()
                continue
            if job.cancel_event.is_set():
                job.input_path.unlink(missing_ok=True)
                self._queue.task_done()
                continue
            try:
                with self._jobs_lock:
                    job.status = "processing"
                    job.started_monotonic = time.monotonic()
                request = TranscriptionRequest(
                    source=job.input_path,
                    original_name=job.original_name,
                    output_dir=job.output_dir,
                    model_profile=job.model_profile,
                    language=job.language,
                    initial_prompt=job.initial_prompt,
                    offline=job.offline,
                    speaker_count=job.speaker_count,
                    is_cancelled=job.cancel_event.is_set,
                    model_cache_dir=job.model_cache_dir,
                )
                result = self._transcriber.transcribe(
                    request,
                    lambda stage, percent, message, jid=job_id: self._update(
                        jid, stage, percent, message
                    ),
                )
                with self._jobs_lock:
                    job.finished_monotonic = time.monotonic()
                    job.status = "completed"
                    job.stage = "completed"
                    job.progress = 100
                    job.message = "Транскрипция завершена"
                    job.text = result.text
                    job.speakers = {
                        s["speaker_id"]: s["speaker"] for s in result.segments if "speaker" in s
                    }
                    job.detected_language = result.language
                    job.result_files = result.files
                job.input_path.unlink(missing_ok=True)
            except TranscriptionCancelled:
                with self._jobs_lock:
                    job.finished_monotonic = time.monotonic()
                    job.status = "cancelled"
                    job.stage = "cancelled"
                    job.message = "Задание отменено"
                    job.error = None
                job.input_path.unlink(missing_ok=True)
            except Exception as exc:  # worker boundary: expose a useful message to the local UI
                with self._jobs_lock:
                    job.finished_monotonic = time.monotonic()
                    job.status = "failed"
                    job.stage = "failed"
                    job.message = "Транскрипция завершилась с ошибкой"
                    job.error = str(exc)
            finally:
                self._queue.task_done()
