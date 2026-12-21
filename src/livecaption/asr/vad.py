"""Silero voice activity detection (the ONNX model bundled with faster-whisper)."""

from __future__ import annotations

from typing import List, Tuple

import numpy as np

from livecaption import SAMPLE_RATE


class SileroVAD:
    def __init__(
        self,
        threshold: float = 0.5,
        min_silence_ms: int = 300,
        min_speech_ms: int = 250,
        speech_pad_ms: int = 100,
    ):
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        self._get_speech_timestamps = get_speech_timestamps
        self._options = VadOptions(
            threshold=threshold,
            min_silence_duration_ms=min_silence_ms,
            min_speech_duration_ms=min_speech_ms,
            speech_pad_ms=speech_pad_ms,
        )

    def speech_segments(self, audio: np.ndarray) -> List[Tuple[float, float]]:
        if len(audio) < 512:
            return []
        chunks = self._get_speech_timestamps(audio, self._options, sampling_rate=SAMPLE_RATE)
        return [(c["start"] / SAMPLE_RATE, c["end"] / SAMPLE_RATE) for c in chunks]
