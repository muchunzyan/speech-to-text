import sys
from queue import Queue
from types import SimpleNamespace

import pytest

from transcriber import jobs
from transcriber.progress import gigaam_batches, mlx_frames
from transcriber.transcription import _transcribe_with_faster_whisper


@pytest.mark.parametrize("baseline", [12, 30])
def test_estimate_counts_down_from_actual_recognition_start(monkeypatch, tmp_path, baseline):
    now = 100.0
    monkeypatch.setattr(jobs, "time", SimpleNamespace(monotonic=lambda: now))
    manager = jobs.JobManager(models_dir=tmp_path)
    try:
        job = manager.reserve("input.wav", "fast", "ru", None, True)
        job.status = "processing"
        job.started_monotonic = 10
        manager._update(job.id, "loading_model", 10, "")
        manager._update(job.id, "transcribing", baseline, "")
        assert job.public()["estimated_remaining_seconds"] is None
        now += 10
        manager._update(job.id, "transcribing", baseline + (99 - baseline) / 4, "")
        assert job.public()["estimated_remaining_seconds"] == 30
        assert job.public()["elapsed_seconds"] == 100
        assert job.public()["indeterminate"] is False
        now += 3
        assert job.public()["estimated_remaining_seconds"] == 27
        now += 8
        manager._update(job.id, "transcribing", baseline + (99 - baseline) / 2, "")
        assert job.public()["estimated_remaining_seconds"] == 21
        now += 22
        assert job.public()["estimated_remaining_seconds"] is None
        previous = job.progress
        manager._update(job.id, "detecting_speech", 11, "")
        assert job.progress == previous
        manager._update(job.id, "exporting", 100, "")
        assert job.public()["progress"] == 99
    finally:
        manager.stop()


def test_mlx_reports_frames_and_restores_module(monkeypatch):
    events = Queue()
    original = object()
    module = SimpleNamespace(tqdm=original)
    monkeypatch.setitem(sys.modules, "mlx_whisper.transcribe", module)
    with mlx_frames(events), module.tqdm.tqdm(total=6000, disable=True, unit="frames") as bar:
        bar.update(2500)
        bar.update(3500)
    assert events.get_nowait() == {"event": "audio_progress", "done": 25, "total": 60}
    assert events.get_nowait()["done"] == 60
    assert module.tqdm is original


def test_gigaam_reports_completed_speech_duration_and_restores_loader():
    import gigaam.model as module
    import torch

    original = module.DataLoader
    dataset = module.AudioDataset([torch.zeros(16000), torch.zeros(48000)])
    events = Queue()
    with gigaam_batches(events):
        batches = iter(module.DataLoader(dataset, batch_size=1, collate_fn=dataset.collate))
        next(batches)
        assert events.get_nowait()["event"] == "speech_ready"
        assert events.empty()
        next(batches)
        assert events.get_nowait() == {"event": "audio_progress", "done": 1, "total": 4}
        assert list(batches) == []
        assert events.get_nowait()["done"] == 4
    assert module.DataLoader is original


def test_faster_whisper_reports_position_in_recording(monkeypatch):
    events = Queue()
    segment = SimpleNamespace(start=2, end=12, text=" Речь")
    info = SimpleNamespace(duration=60, language="ru")
    model = SimpleNamespace(transcribe=lambda *a, **kw: (iter([segment]), info))
    monkeypatch.setitem(
        sys.modules, "ctranslate2", SimpleNamespace(get_cuda_device_count=lambda: 0)
    )
    monkeypatch.setitem(
        sys.modules, "faster_whisper", SimpleNamespace(WhisperModel=lambda *a, **k: model)
    )
    _transcribe_with_faster_whisper("a.wav", "model", "ru", None, events)
    assert events.get_nowait()["event"] == "model_loaded"
    assert events.get_nowait() == {"event": "audio_progress", "done": 12, "total": 60}


@pytest.mark.parametrize("count, midpoint", [(None, 55.5), (2, 64.5)])
def test_overall_progress_includes_optional_diarization(monkeypatch, tmp_path, count, midpoint):
    from transcriber import transcription

    events = Queue()
    if count:
        events.put({"event": "speaker_progress", "done": 5, "total": 10})
        events.put({"event": "asr"})
    events.put({"event": "model_loaded", "device": "cpu"})
    events.put({"event": "speech_ready"})
    events.put({"event": "audio_progress", "done": 60, "total": 120})
    events.put({"event": "result", "ok": True})
    events.close = lambda: None
    process = SimpleNamespace(start=lambda: None, join=lambda timeout: None, is_alive=lambda: False)
    context = SimpleNamespace(Queue=lambda **kw: events, Process=lambda **kw: process)
    monkeypatch.setattr(transcription.multiprocessing, "get_context", lambda method: context)
    request = transcription.TranscriptionRequest(
        tmp_path / "input.wav", "input.wav", tmp_path, speaker_count=count
    )
    updates = []
    transcription.LocalTranscriber()._run_inference(
        request, request.source, tmp_path, lambda *args: updates.append(args)
    )
    if count:
        assert updates[0][:2] == ("diarizing", 19)
    assert updates[-1][:2] == ("transcribing", midpoint)
    assert "01:00 из 02:00" in updates[-1][2]


def test_parallel_eta_waits_for_slower_worker():
    from transcriber.progress import ParallelProgress

    tracker = ParallelProgress()
    tracker.update("parallel_voices", 0, "", 10)
    tracker.update("parallel_asr", 0, "", 12)
    assert tracker.update("parallel_voices", 25, "", 15)[2] is None
    percentage, summary, end = tracker.update("parallel_asr", 50, "00:30 из 01:00", 16)
    assert end == 30
    assert percentage == 10 + 89 * 0.375
    assert "50%" in summary and "25%" in summary
    assert tracker.update("parallel_asr", 100, "", 20)[2] == 30
    assert tracker.update("parallel_voices", 100, "", 30)[0] == 99


@pytest.mark.parametrize(
    "memory,gpu,expected", [(8, True, False), (24, False, False), (24, True, True)]
)
def test_parallel_requires_capacity_and_cached_models(tmp_path, monkeypatch, memory, gpu, expected):
    from transcriber import transcription as t

    audio = tmp_path / "source.wav"
    audio.write_bytes(bytes(1_000_000))
    device = SimpleNamespace(memory_gb=memory, gpu_acceleration=gpu)
    monkeypatch.setattr(t, "detect_device_capabilities", lambda: device)
    monkeypatch.setattr(t.os, "cpu_count", lambda: 8)
    request = t.TranscriptionRequest(
        audio, "source.wav", tmp_path, speaker_count=0, model_cache_dir=tmp_path
    )
    assert not t._can_overlap(request, audio)
    monkeypatch.setattr(t.diarization, "ready", lambda cache: True)
    assert t._can_overlap(request, audio) is expected
    monkeypatch.setattr(t.os, "cpu_count", lambda: 6)
    assert not t._can_overlap(request, audio)
