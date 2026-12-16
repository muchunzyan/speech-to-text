import hashlib
import io
from pathlib import Path
from queue import Queue
from types import SimpleNamespace

import pytest

from transcriber import gigaam_backend as giga
from transcriber.models import delete_cached_model, find_cached_model, model_profiles_public
from transcriber.transcription import LocalTranscriber, TranscriptionRequest, _transcribe_in_child


@pytest.fixture
def bundle(monkeypatch, tmp_path):
    data = b"small"
    digest = hashlib.md5(data).hexdigest()
    for name in giga.CHECKPOINTS:
        monkeypatch.setitem(giga.CHECKPOINTS, name, (len(data), digest))
    for name in giga.TOKENIZERS:
        monkeypatch.setitem(giga.TOKENIZERS, name, (len(data), len(data)))
    monkeypatch.setattr(giga.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(data))
    return giga.download(giga.V4, tmp_path / giga.V4, lambda n: None)


def test_gigaam_profiles_and_cache(bundle, tmp_path):
    for engine in ("mlx", "ctranslate2"):
        fast, balanced, quality = model_profiles_public(tmp_path, engine=engine)
        assert fast["engine"] == engine and fast["supports_prompt"]
        assert balanced["engine"] == quality["engine"] == "gigaam"
        assert balanced["downloaded"] and balanced["auto_only"]
        assert not quality["downloaded"] and not quality["auto_only"]
        assert quality["repository"] == giga.MULTILINGUAL
    assert find_cached_model(giga.V4, tmp_path) == bundle
    (bundle / "vad.ckpt").unlink()
    assert find_cached_model(giga.V4, tmp_path) is None
    other = giga.download(giga.MULTILINGUAL, tmp_path / giga.MULTILINGUAL, lambda n: None)
    assert delete_cached_model(giga.V4, tmp_path)
    assert not bundle.exists() and other.exists()


def test_gigaam_invalid_download_and_offline(bundle, tmp_path, monkeypatch):
    (bundle / "vad.ckpt").unlink()
    monkeypatch.setattr(giga.urllib.request, "urlopen", lambda *a, **kw: io.BytesIO(b"wrong"))
    with pytest.raises(RuntimeError, match="целостности"):
        giga.download(giga.V4, bundle, lambda n: None)
    assert not (bundle / "vad.ckpt").exists()
    assert not list(bundle.glob("*.part"))
    request = TranscriptionRequest(
        tmp_path / "a.wav", "a.wav", tmp_path, offline=True, model_cache_dir=tmp_path
    )
    with pytest.raises(RuntimeError, match="download balanced"):
        LocalTranscriber()._ensure_model(request, lambda *args: None)


@pytest.mark.parametrize("name, language", [(giga.V4, None), (giga.MULTILINGUAL, "ru")])
def test_local_recognition_and_cpu_retry(bundle, tmp_path, monkeypatch, name, language):
    import torch

    directory = giga.download(name, tmp_path / name, lambda n: None)
    devices = []

    def recognize(audio, *, vad_model_path, language, **kwargs):
        assert Path(vad_model_path) == directory / "vad.ckpt"
        assert language == (None if name == giga.V4 else "ru")
        segment = SimpleNamespace(text="Привет!", start=0.1, end=2.3)
        return {"e2e": SimpleNamespace(text=segment.text, segments=[segment])}

    def load(path, device):
        devices.append(device)
        if device == "mps":
            raise RuntimeError("unsupported operation")
        return SimpleNamespace(transcribe_longform=recognize)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    monkeypatch.setattr(giga, "_load_asr", load)
    events = Queue()
    _transcribe_in_child("a.wav", str(directory), "ru", None, "gigaam", events)
    assert devices == ["mps", "cpu"]
    assert events.get_nowait()["device"] == "cpu"
    result = events.get_nowait()
    assert result["ok"] and result["language"] == language
    assert result["segments"] == [{"text": "Привет!", "start": 0.1, "end": 2.3}]


def test_connect_retries_timeout(monkeypatch):
    attempts = []

    def connect(url, timeout):
        attempts.append(url)
        if len(attempts) == 1:
            raise TimeoutError
        return "ok"

    monkeypatch.setattr(giga.time, "sleep", lambda delay: None)
    monkeypatch.setattr(giga.urllib.request, "urlopen", connect)
    assert giga._connect("vad.ckpt") == "ok"
    assert attempts == [giga.BASE_URL + "/vad.ckpt"] * 2
