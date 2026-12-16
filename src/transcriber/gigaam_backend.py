"""Local GigaAM bundles. Keep torch out of the web and download processes."""

from __future__ import annotations

import hashlib
import time
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transcriber.progress import gigaam_batches

BASE_URL = "https://cdn.chatwm.opensmodel.sberdevices.ru/GigaAM"
V4 = "v4_rnnt"
MULTILINGUAL = "multilingual_v2_rnnt"
# Checkpoint checksums from the pinned GigaAM release.
CHECKPOINTS = {
    V4: (486368170, "af1027b4fa8b306c7aa1974e4b740fe0"),
    MULTILINGUAL: (1574887968, "4c24acddcf2f81d512563067b40ca36d"),
    "vad": (5417979, "de4f63d34555b07278c7e3022e2b4b7f"),
}
TOKENIZERS = {V4: (15374, 14686), MULTILINGUAL: (26877, 54214)}


def files(name: str) -> dict[str, int]:
    raw, e2e = TOKENIZERS[name]
    return {
        "vad.ckpt": CHECKPOINTS["vad"][0],
        f"{name}_raw_tokenizer.model": raw,
        f"{name}_e2e_tokenizer.model": e2e,
        f"{name}.ckpt": CHECKPOINTS[name][0],
    }


def cached(name: str, directory: Path) -> bool:
    try:
        return all((directory / file).stat().st_size == size for file, size in files(name).items())
    except FileNotFoundError:
        return False


def checksum(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "md5").hexdigest()


def _connect(filename: str) -> Any:
    for delay in (1, 2):
        try:
            return urllib.request.urlopen(f"{BASE_URL}/{filename}", timeout=60)
        except OSError:
            time.sleep(delay)
    return urllib.request.urlopen(f"{BASE_URL}/{filename}", timeout=60)


def download(name: str, directory: Path, progress: Callable[[int], None]) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    received = 0
    for filename, size in files(name).items():
        target = directory / filename
        expected = CHECKPOINTS[target.stem][1] if target.suffix == ".ckpt" else None
        if (
            target.is_file()
            and target.stat().st_size == size
            and (not expected or checksum(target) == expected)
        ):
            continue
        partial = target.with_suffix(target.suffix + ".part")
        try:
            with (
                _connect(filename) as response,
                partial.open("wb") as output,
            ):
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    received += len(chunk)
                    progress(received)
            if partial.stat().st_size != size or (expected and checksum(partial) != expected):
                raise RuntimeError(f"Файл {filename} не прошёл проверку целостности")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    return directory


def _load_asr(directory: Path, device: str) -> Any:
    """Bind both tokenizers explicitly without invoking the network-capable model resolver."""
    import torch
    from gigaam import GigaAMDualASR
    from omegaconf import OmegaConf

    name = directory.name
    checkpoint = torch.load(directory / f"{name}.ckpt", map_location="cpu", weights_only=False)
    cfg = OmegaConf.create(checkpoint["cfg"])
    cfg.model_name = name
    cfg.encoder.flash_attn = False
    for head in ("raw", "e2e"):
        cfg.decodings[head].model_path = str(directory / f"{name}_{head}_tokenizer.model")
    model = GigaAMDualASR(cfg)
    model.load_state_dict(checkpoint["state_dict"])
    if cfg.get("encoder_autocast_dtype") is not None:
        cfg.encoder_autocast_dtype = "float16" if device == "cuda" else "float32"
    if device == "cuda":
        model.encoder.half()
    return model.eval().to(device)


def transcribe(
    audio: str, directory: Path, language: str | None, events: Any, word_timestamps: bool = False
) -> dict[str, Any]:
    import torch

    name = directory.name
    if not cached(name, directory):
        raise RuntimeError("Неполный комплект GigaAM. Скачайте модель заново.")
    if name == V4:
        language = None
    for stem in (name, "vad"):
        if checksum(directory / f"{stem}.ckpt") != CHECKPOINTS[stem][1]:
            raise RuntimeError(f"Повреждён {stem}.ckpt. Удалите модель и скачайте заново.")

    def recognize(device: str) -> Any:
        model = _load_asr(directory, device)
        events.put({"event": "model_loaded", "device": device})
        with gigaam_batches(events):
            return model.transcribe_longform(
                audio,
                vad_model_path=str(directory / "vad.ckpt"),
                language=language,
                word_timestamps=word_timestamps,
                fr_batch_size=1,
                vad_batch_size=4,
            )["e2e"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu" and torch.backends.mps.is_available():
        device = "mps"
    try:
        result = recognize(device)
    except (RuntimeError, OSError):
        if device == "cpu":
            raise
        result = None
    if result is None:
        result = recognize("cpu")
    return {
        "text": result.text,
        "language": language,
        "segments": [
            {
                "start": item.start,
                "end": item.end,
                "text": item.text,
                "words": [
                    {"word": w.text, "start": w.start, "end": w.end} for w in (item.words or [])
                ]
                if word_timestamps
                else [],
            }
            for item in result.segments
        ],
    }
