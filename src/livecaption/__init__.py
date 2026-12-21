"""Live, YouTube-style captions for any audio playing on the PC."""

from livecaption._winfix import ensure_msvc_runtime

ensure_msvc_runtime()

__version__ = "0.1.0"

SAMPLE_RATE = 16000
