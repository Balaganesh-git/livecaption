"""faster-whisper (CTranslate2) implementation of :class:`ASREngine`."""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from livecaption.asr.base import Transcription, Word
from livecaption.config import ASRConfig, ModelConfig


class FasterWhisperEngine:
    def __init__(self, model: ModelConfig, asr: ASRConfig, log: Callable[[str], None] = print):
        from faster_whisper import WhisperModel

        from livecaption.models import resolve_model

        path = resolve_model(model.name, model.source, model.cache_dir, log=log)
        self.model = WhisperModel(
            path,
            device=model.device,
            compute_type=model.compute_type,
            cpu_threads=model.cpu_threads,
        )
        self.task = asr.task
        self.beam_size = asr.beam_size

    @property
    def is_multilingual(self) -> bool:
        return self.model.model.is_multilingual

    def transcribe(
        self, audio: np.ndarray, *, language: Optional[str] = None, prompt: Optional[str] = None
    ) -> Transcription:
        segments, info = self.model.transcribe(
            audio,
            language=language,
            task=self.task,
            beam_size=self.beam_size,
            temperature=0.0,
            word_timestamps=True,
            initial_prompt=prompt or None,
            condition_on_previous_text=False,
            vad_filter=False,
        )
        words = []
        for seg in segments:
            # Repetitive output is the classic Whisper hallucination pattern.
            if seg.compression_ratio > 2.4:
                continue
            words.extend(Word(w.start, w.end, w.word, w.probability) for w in seg.words or ())
        return Transcription(words, info.language, info.language_probability)
