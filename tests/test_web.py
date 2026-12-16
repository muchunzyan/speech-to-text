import time

from fastapi.testclient import TestClient

from transcriber.config import Settings
from transcriber.jobs import JobManager
from transcriber.models import get_model_profile, model_repository
from transcriber.transcription import TranscriptionResult
from transcriber.web.app import create_app


class FakeTranscriber:
    def transcribe(self, request, progress):
        progress("transcribing", 50, "Тестовое распознавание")
        result_file = request.output_dir / "transcript.txt"
        result_file.parent.mkdir(parents=True)
        result_file.write_text("локальный результат", encoding="utf-8")
        return TranscriptionResult(
            text="локальный результат",
            language="ru",
            segments=[],
            files={"txt": result_file},
        )


def test_web_upload_and_result(tmp_path):
    models_dir = tmp_path / "models"
    manager = JobManager(transcriber=FakeTranscriber(), models_dir=models_dir)
    app = create_app(Settings(offline=True, models_dir=models_dir), manager=manager)

    with TestClient(app) as client:
        page = client.get("/")
        assert page.status_code == 200
        assert "Локальный транскрайбер" in page.text
        assert "Помогает точнее распознавать имена" in page.text
        assert 'id="model-picker-name"' in page.text
        assert 'class="model-picker-button"' in page.text
        assert 'id="model-picker-menu"' in page.text
        assert 'class="model-overview"' in page.text
        assert "<select name=\"model_profile\"" not in page.text
        assert 'id="language-picker-button"' in page.text
        assert 'id="language-picker-menu"' in page.text
        assert "<select name=\"language\"" not in page.text

        models = client.get("/api/models")
        assert models.status_code == 200
        assert len(models.json()["models"]) == 3
        assert models.json()["cache_directory"] == str(models_dir)
        assert "device_summary" in models.json()
        assert all("requirements" in model for model in models.json()["models"])
        assert sum(model["recommended"] for model in models.json()["models"]) == 1

        response = client.post(
            "/api/jobs",
            files={"file": ("sample.wav", b"fake audio", "audio/wav")},
            data={"model_profile": "fast", "language": "ru"},
        )
        assert response.status_code == 202
        job_id = response.json()["id"]

        deadline = time.monotonic() + 2
        payload = response.json()
        while payload["status"] not in {"completed", "failed"} and time.monotonic() < deadline:
            payload = client.get(f"/api/jobs/{job_id}").json()
            time.sleep(0.01)

        assert payload["status"] == "completed"
        assert payload["text"] == "локальный результат"
        assert payload["elapsed_seconds"] is not None
        download = client.get(payload["downloads"]["txt"])
        assert download.text == "локальный результат"


def test_web_rejects_unsupported_extension(tmp_path):
    models_dir = tmp_path / "models"
    manager = JobManager(transcriber=FakeTranscriber(), models_dir=models_dir)
    app = create_app(Settings(models_dir=models_dir), manager=manager)
    with TestClient(app) as client:
        response = client.post(
            "/api/jobs",
            files={"file": ("notes.txt", b"text", "text/plain")},
        )
        assert response.status_code == 415


def test_web_deletes_managed_model(tmp_path):
    models_dir = tmp_path / "models"
    repository = model_repository(get_model_profile("fast"))
    repository_dir = models_dir / f"models--{repository.replace('/', '--')}"
    repository_dir.mkdir(parents=True)
    (repository_dir / "weights.npz").write_bytes(b"model")
    manager = JobManager(transcriber=FakeTranscriber(), models_dir=models_dir)
    app = create_app(Settings(models_dir=models_dir), manager=manager)

    with TestClient(app) as client:
        response = client.delete("/api/models/fast")

        assert response.status_code == 200
        assert response.json()["deleted"] is True
        assert not repository_dir.exists()



def test_gigaam_options(tmp_path):
    manager = JobManager(transcriber=FakeTranscriber(), models_dir=tmp_path)
    app = create_app(Settings(models_dir=tmp_path), manager=manager)
    with TestClient(app) as client:
        profiles = client.get("/api/models").json()["models"]
        assert [p["model_name"] for p in profiles] == [
            "Whisper Small", "GigaAM v4", "GigaAM Multilingual v2"
        ]
        for key in ("balanced", "quality"):
            response = client.post(
                "/api/jobs",
                files={"file": ("sample.wav", b"sample")},
                data={"model_profile": key, "initial_prompt": "Термин"},
            )
            assert response.status_code == 422
            assert "Whisper Small" in response.json()["detail"]


def test_speaker_count_manual_range_and_auto(tmp_path):
    manager = JobManager(transcriber=FakeTranscriber(), models_dir=tmp_path)
    with TestClient(create_app(Settings(offline=True), manager)) as client:
        page = client.get("/").text
        assert 'name="speaker_count"' in page and 'min="1" max="16"' in page
        assert "app.css?v=" in page and "app.js?v=" in page

        def submit(**fields):
            return client.post(
                "/api/jobs",
                files={"file": ("sample.wav", b"sample")},
                data={"diarize": "on", **fields},
            )

        for value in (0, 1.5, 17):
            assert submit(speaker_count=value).status_code == 422
        for value in (1, 16):
            response = submit(speaker_count=value)
            assert response.status_code == 202
            assert manager.get(response.json()["id"]).speaker_count == value
        auto = submit()
        assert auto.status_code == 202
        assert manager.get(auto.json()["id"]).speaker_count == 0
