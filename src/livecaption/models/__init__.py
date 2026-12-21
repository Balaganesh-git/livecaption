"""Locate or fetch a faster-whisper model."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Callable, Optional

from livecaption.models.openai_convert import canonical_name, convert_openai_model, is_supported

Log = Callable[[str], None]


def default_cache_dir() -> Path:
    env = os.environ.get("LIVECAPTION_MODEL_DIR")
    if env:
        return Path(env)
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return base / "livecaption" / "models"
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "livecaption" / "models"


def converted_model_dir(name: str, cache_dir: Optional[Path] = None) -> Path:
    return Path(cache_dir or default_cache_dir()) / f"openai-{canonical_name(name)}"


def resolve_model(
    name: str,
    source: str = "auto",
    cache_dir: Optional[str] = None,
    log: Log = print,
) -> str:
    """Return a local CTranslate2 model directory for ``name``.

    ``name`` may be a directory, a faster-whisper size (``small``) or a Hugging
    Face repo id. ``source`` is ``auto`` (Hugging Face, then OpenAI checkpoint),
    ``huggingface`` or ``openai``.
    """
    if source not in ("auto", "huggingface", "openai"):
        raise ValueError(f"Unknown model source {source!r}")
    path = Path(name).expanduser()
    if path.is_dir():
        return str(path)

    cache = Path(cache_dir) if cache_dir else default_cache_dir()
    converted = converted_model_dir(name, cache)
    if source != "huggingface" and (converted / "model.bin").is_file():
        return str(converted)

    hf_error: Optional[Exception] = None
    if source != "openai":
        from faster_whisper.utils import download_model

        try:
            return download_model(name)
        except Exception as exc:  # network blocked, unknown repo, ...
            hf_error = exc
            if source == "huggingface" or not is_supported(name):
                raise
            log(f"Hugging Face download failed ({type(exc).__name__}); "
                "using OpenAI's official checkpoint instead.")

    if not is_supported(name):
        raise ValueError(f"Model {name!r} is not available from OpenAI's CDN") from hf_error
    return str(convert_openai_model(name, converted, log=log))
