from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import List, Optional, Protocol, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Word:
    start: float
    end: float
    # Raw Whisper text, including its leading space (none for e.g. Chinese/Japanese).
    text: str
    probability: float = 1.0

    def shifted(self, seconds: float) -> "Word":
        return replace(self, start=self.start + seconds, end=self.end + seconds)


@dataclass
class Transcription:
    words: List[Word] = field(default_factory=list)
    language: Optional[str] = None
    language_probability: float = 0.0


class ASREngine(Protocol):
    def transcribe(
        self, audio: np.ndarray, *, language: Optional[str] = None, prompt: Optional[str] = None
    ) -> Transcription:
        """Transcribe 16 kHz mono float32 audio; word times are relative to ``audio``."""
        ...


class VoiceActivityDetector(Protocol):
    def speech_segments(self, audio: np.ndarray) -> Sequence[Tuple[float, float]]:
        """Return ``(start, end)`` speech regions in seconds, relative to ``audio``."""
        ...
