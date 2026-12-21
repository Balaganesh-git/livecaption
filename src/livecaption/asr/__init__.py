"""Speech recognition: engine interface, faster-whisper backend and streaming logic."""

from livecaption.asr.base import ASREngine, Transcription, Word
from livecaption.asr.streaming import LocalAgreement, StepResult, StreamingTranscriber

__all__ = [
    "ASREngine",
    "LocalAgreement",
    "StepResult",
    "StreamingTranscriber",
    "Transcription",
    "Word",
]
