import time
from queue import Queue

import pytest
from fastapi.testclient import TestClient

from transcriber import diarization, transcription
from transcriber.config import Settings
from transcriber.exporters import normalize_segments
from transcriber.jobs import JobManager
from transcriber.web.app import create_app

TURNS = [(0.0, 1.0, 4), (1.2, 2.0, 7), (2.5, 3.0, 4)]
SEGMENTS = [
    {
        "start": 0.0,
        "end": 2.0,
        "text": "Как дела? Отлично!",
        "words": [
            {"start": 0.0, "end": 0.4, "word": "Как"},
            {"start": 0.4, "end": 0.9, "word": " дела"},
            {"start": 1.3, "end": 1.9, "word": " Отлично!"},
        ],
    },
    {"start": 2.6, "end": 3.0, "text": "Рад."},
]


def test_turns_split_one_segment_and_keep_punctuation():
    result = normalize_segments(diarization.assign(SEGMENTS, TURNS))
    assert [s["speaker_id"] for s in result] == [1, 2, 1]
    assert [s["text"] for s in result] == ["Как дела?", "Отлично!", "Рад."]
    assert result[1]["start"] == 1.3
    assert diarization.assign(SEGMENTS, []) == SEGMENTS


def test_offline_never_downloads_corrupt_bundle(tmp_path, monkeypatch):
    folder = tmp_path / "speakers"
    folder.mkdir()
    (folder / "segmentation.onnx").write_bytes(b"partial")
    monkeypatch.setattr(diarization, "_fetch", lambda *a: pytest.fail("network"))
    with pytest.raises(RuntimeError, match="download speakers"):
        diarization.prepare(tmp_path, offline=True)


@pytest.mark.parametrize("engine", ["gigaam", "ctranslate2", "mlx"])
@pytest.mark.parametrize("count", [None, 0, 2])
def test_child_only_runs_diarization_when_requested(tmp_path, monkeypatch, engine, count):
    calls = []

    def asr(*args, word_timestamps):
        assert word_timestamps == (count is not None)
        return {"text": "Пример", "segments": SEGMENTS}

    monkeypatch.setattr(transcription.giga, "transcribe", asr)
    monkeypatch.setattr(transcription, "_transcribe_with_mlx", asr)
    monkeypatch.setattr(transcription, "_transcribe_with_faster_whisper", asr)
    monkeypatch.setattr(diarization, "ready", lambda cache: True)
    monkeypatch.setattr(diarization, "detect", lambda a, p, n, callback: calls.append(n) or TURNS)
    events = Queue()
    transcription._transcribe_in_child(
        "audio.wav", "model", "ru", None, engine, events, count, tmp_path, True
    )
    while not events.empty():
        result = events.get_nowait()
    assert result["ok"]
    assert calls == ([] if count is None else [count])
    assert ("Собеседник 2" in result["text"]) == (count is not None)


def test_web_speaker_names_update_all_exports(tmp_path, monkeypatch):
    local = transcription.LocalTranscriber()
    monkeypatch.setattr(transcription, "extract_audio", lambda source, target, **kw: target)
    monkeypatch.setattr(local, "_ensure_model", lambda *args: tmp_path)

    def infer(request, *args):
        assert request.speaker_count == 2
        segments = normalize_segments(diarization.assign(SEGMENTS, TURNS))
        return {"language": "ru", "segments": segments, "text": diarization.dialogue(segments)}

    monkeypatch.setattr(local, "_run_inference", infer)
    manager = JobManager(transcriber=local, models_dir=tmp_path)
    with TestClient(create_app(Settings(offline=True), manager)) as client:
        assert 'id="diarize"' in client.get("/").text
        files = {"file": ("meeting.wav", b"sample")}
        assert client.post("/api/jobs", files=files, data={"speaker_count": -1}).status_code == 422
        job = client.post(
            "/api/jobs", files=files, data={"diarize": "on", "speaker_count": 2}
        ).json()
        url = f"/api/jobs/{job['id']}"
        for _ in range(100):
            job = client.get(url).json()
            if job["status"] in ("failed", "completed"):
                break
            time.sleep(0.01)
        assert job["status"] == "completed", job
        assert job["speakers"]["2"] == "Собеседник 2"
        assert client.put(url + "/speakers", json={"1": "Ира"}).status_code == 422
        response = client.put(url + "/speakers", json={"1": "Ира", "2": "Олег"})
        assert response.json()["text"] == "Ира: Как дела?\n\nОлег: Отлично!\n\nИра: Рад."
        for kind, link in job["downloads"].items():
            data = client.get(link)
            assert "Олег: Отлично!" in data.text
            if kind == "json":
                assert data.json()["segments"][1]["speaker"] == "Олег"
