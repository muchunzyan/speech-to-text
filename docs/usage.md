# Установка и команды

## Установка на macOS

Для обычного пользователя предназначена подробная инструкция
[«Установка на macOS»](installation-macos.md). Команды ниже — сокращённый вариант для терминала.

```bash
brew install ffmpeg python@3.11
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

## Установка на Windows

Для обычного пользователя предназначена инструкция
[«Установка на Windows»](installation-windows.md). Самый простой запуск — двойной клик по
`start-windows.bat`.

Требуется 64-битная Windows 10/11 и Python 3.11 x64. В PowerShell:

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\setup-windows.ps1
```

Сценарий устанавливает зависимости в `.venv`. Если FFmpeg отсутствует и доступен `winget`,
он также установит FFmpeg и обновит `PATH` текущего процесса.

Ручная установка:

```powershell
winget install --id Gyan.FFmpeg --exact
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

На Windows Faster Whisper автоматически использует NVIDIA CUDA, если CTranslate2 видит
совместимую видеокарту и в системе установлены требуемые CUDA-библиотеки. В остальных случаях,
в том числе если CUDA не удалось загрузить, приложение продолжает работу на CPU с INT8.

## Диагностика

```bash
transcriber doctor
```

Команда проверяет FFmpeg, совместимость платформы, GigaAM и движок Whisper. На Mac проверяется
`mlx-whisper` и Metal; на Windows — `faster-whisper`, CTranslate2 и доступность CUDA или CPU.

## Скачивание моделей

```bash
transcriber models download fast
transcriber models download balanced
transcriber models download quality
```

Выберите одну команду для нужной модели. Профиль `fast` загружает Whisper Small,
`balanced` — GigaAM v4, `quality` — GigaAM Multilingual v2. При переходе со старой
версии скрипты запуска установят новые зависимости. Для ручной установки
повторите `python -m pip install -e .` в активированном окружении.

У GigaAM v4 выбор языка автоматический. В Multilingual v2 можно указать русский,
английский или выбрать автоопределение для остальных языков. Контекстные подсказки
доступны в Whisper Small.

## Диаризация

Отметьте «Разделять по собеседникам» и оставьте автоматическое определение или
переключитесь на «Вручную» и введите от 1 до 16 участников. После обработки заполните имена и нажмите
«Применить имена», затем скачайте файлы. Ранее сохранённые копии не меняются.
В JSON сегменты получают поля `speaker_id` и `speaker`. Номера действуют в пределах
одной записи. Если модуль не обнаружил голосов, сохраняется обычная расшифровка.

Для предварительной загрузки без токена используйте `transcriber models download speakers`.
Оба компонента хранятся в `models/speakers/` отдельно от трёх моделей распознавания.

## Запуск веб-интерфейса

Файлы запуска для обычного использования:

```text
start-windows.bat    Windows
start-macos.command  macOS
```

Ручной запуск из активированного виртуального окружения:

```bash
transcriber web
```

В PowerShell без активации виртуального окружения:

```powershell
.\.venv\Scripts\transcriber.exe web
```

Другой порт:

```bash
transcriber web --port 8080
```

Строгий офлайн-режим:

```bash
transcriber web --offline
```

В офлайн-режиме приложение не скачивает отсутствующую модель. Поэтому сначала выполните
`transcriber models download balanced` при доступном интернете.

## Переменные окружения

При программном создании приложения поддерживаются:

| Переменная | Значение по умолчанию | Назначение |
|---|---:|---|
| `TRANSCRIBER_HOST` | `127.0.0.1` | Адрес локального сервера |
| `TRANSCRIBER_PORT` | `8000` | Порт |
| `TRANSCRIBER_OFFLINE` | `false` | Запрет сетевого скачивания моделей |
| `TRANSCRIBER_MODELS_DIR` | `<проект>/models` | Каталог весов моделей |

Параметры команды `transcriber web` задаются непосредственно флагами `--host`, `--port` и
`--offline`.

## Тесты

```bash
pytest
ruff check .
```

