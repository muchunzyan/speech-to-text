from __future__ import annotations

import argparse
import importlib.util
import platform

from transcriber import diarization
from transcriber import gigaam_backend as giga
from transcriber.config import Settings
from transcriber.media import require_ffmpeg
from transcriber.models import (
    MODEL_PROFILES,
    engine_title,
    get_model_profile,
    inference_engine,
    model_repository,
)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="transcriber", description="Локальная транскрибация")
    subparsers = parser.add_subparsers(dest="command", required=True)

    web = subparsers.add_parser("web", help="Запустить локальный веб-интерфейс")
    web.add_argument("--host", default="127.0.0.1")
    web.add_argument("--port", type=int, default=8000)
    web.add_argument("--offline", action="store_true", help="Запретить скачивание моделей")

    doctor = subparsers.add_parser("doctor", help="Проверить системные зависимости")
    doctor.set_defaults(command="doctor")

    models = subparsers.add_parser("models", help="Управление локальными моделями")
    models_subparsers = models.add_subparsers(dest="models_command", required=True)
    download = models_subparsers.add_parser("download", help="Скачать модель заранее")
    download.add_argument(
        "profile", choices=[*MODEL_PROFILES, "speakers"], nargs="?", default="balanced"
    )
    return parser


def _run_web(args: argparse.Namespace) -> None:
    import uvicorn

    from transcriber.web.app import create_app

    settings = Settings(host=args.host, port=args.port, offline=args.offline)
    app = create_app(settings=settings)
    print(f"Локальный интерфейс: http://{settings.host}:{settings.port}")
    uvicorn.run(app, host=settings.host, port=settings.port)


def _doctor() -> int:
    errors: list[str] = []
    try:
        require_ffmpeg()
        print("✓ FFmpeg и FFprobe найдены")
    except RuntimeError as exc:
        errors.append(str(exc))
        print(f"✗ {exc}")

    try:
        engine = inference_engine()
        print(f"✓ Платформа: {platform.system()} {platform.machine()}")
        print(f"✓ Движок: {engine_title(engine)}")
    except RuntimeError as exc:
        errors.append(str(exc))
        print(f"✗ {exc}")
        return 1

    try:
        import gigaam  # noqa: F401
        import torch

        print(f"✓ GigaAM и PyTorch {torch.__version__} установлены")
    except (ImportError, OSError, RuntimeError) as exc:
        errors.append(str(exc))
        print(f"✗ Не удалось загрузить GigaAM: {exc}")

    try:
        import sherpa_onnx  # noqa: F401

        print("✓ sherpa-onnx установлен")
    except (ImportError, OSError, RuntimeError) as exc:
        errors.append(str(exc))
        print(f"✗ Не удалось загрузить sherpa-onnx: {exc}")

    if engine == "mlx":
        if importlib.util.find_spec("mlx_whisper") is None:
            errors.append("mlx-whisper не установлен")
            print("✗ mlx-whisper не установлен")
            return 1
        try:
            import mlx_whisper  # noqa: F401

            print("✓ mlx-whisper установлен, Metal доступен")
        except ImportError as exc:
            errors.append(f"mlx-whisper установлен, но Metal недоступен: {exc}")
            print(f"✗ mlx-whisper установлен, но не может запустить Metal: {exc}")
    else:
        if importlib.util.find_spec("faster_whisper") is None:
            errors.append("faster-whisper не установлен")
            print("✗ faster-whisper не установлен")
            return 1
        try:
            import ctranslate2

            cuda_devices = ctranslate2.get_cuda_device_count()
            if cuda_devices:
                compute_types = ", ".join(sorted(ctranslate2.get_supported_compute_types("cuda")))
                print(f"✓ Faster Whisper: CUDA, устройств {cuda_devices} ({compute_types})")
            else:
                compute_types = ", ".join(sorted(ctranslate2.get_supported_compute_types("cpu")))
                print(f"✓ Faster Whisper: CPU ({compute_types})")
        except (ImportError, OSError, RuntimeError) as exc:
            errors.append(f"CTranslate2 не удалось запустить: {exc}")
            print(f"✗ CTranslate2 не удалось запустить: {exc}")
    return 1 if errors else 0


def _download_model(profile_key: str) -> None:
    from huggingface_hub import snapshot_download

    models_dir = Settings.from_env().models_dir
    if profile_key == "speakers":
        print("Подготовка диаризации (~47 МБ)")
        print(diarization.prepare(models_dir, offline=False))
        return
    profile = get_model_profile(profile_key)
    models_dir.mkdir(parents=True, exist_ok=True)
    repository = model_repository(profile)
    print(f"Скачиваем {profile.title}: {repository}")
    if profile.gigaam:
        from tqdm import tqdm

        with tqdm(unit="B", unit_scale=True) as bar:
            path = giga.download(
                repository, models_dir / repository, lambda n: bar.update(n - bar.n)
            )
    else:
        path = snapshot_download(repo_id=repository, cache_dir=models_dir)
    print(f"Модель сохранена: {path}")


def main() -> None:
    args = _build_parser().parse_args()
    if args.command == "web":
        _run_web(args)
    elif args.command == "doctor":
        raise SystemExit(_doctor())
    elif args.command == "models" and args.models_command == "download":
        _download_model(args.profile)
