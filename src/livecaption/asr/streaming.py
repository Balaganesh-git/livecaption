"""Streaming transcription on top of a batch Whisper engine.

The recogniser is re-run on a sliding window of recent audio every ``step_s``
seconds. Words are only *committed* once two consecutive hypotheses agree on
them (the "LocalAgreement-2" policy); the rest is shown as tentative text that
may still change. Silero VAD skips silence/music, detects the end of an
utterance (a short pause) so its words can be committed right away, and lets
the window be trimmed.
"""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from typing import Deque, List, Optional, Tuple

import numpy as np

from livecaption import SAMPLE_RATE
from livecaption.asr.base import ASREngine, VoiceActivityDetector, Word
from livecaption.config import ASRConfig


def normalize(text: str) -> str:
    """Comparison key for a word: lowercase, without spaces and punctuation."""
    return "".join(ch for ch in text.lower() if ch.isalnum())


class LocalAgreement:
    """Commits the longest common prefix of two consecutive hypotheses.

    Each hypothesis covers the whole audio window, so it repeats words that were
    already committed. Those are skipped by aligning the hypothesis text with the
    committed words still inside the window; word timestamps are only a fallback
    because they are unreliable when translating.
    """

    # A word is considered new if it starts after the last committed word ends,
    # minus this tolerance for timestamp jitter between runs.
    TOLERANCE_S = 0.1
    MAX_OVERLAP_WORDS = 5
    ANCHOR_WORDS = 3

    def __init__(self) -> None:
        self.pending: List[Word] = []
        self.last_end = 0.0
        self._recent: Deque[Word] = collections.deque(maxlen=self.MAX_OVERLAP_WORDS)
        self._in_window: List[str] = []  # committed words whose audio is still in the window

    def insert(self, words: List[Word]) -> List[Word]:
        """Add a new hypothesis (absolute times); return the newly committed words."""
        new = self._skip_committed(words)
        n = 0
        while n < min(len(new), len(self.pending)) and normalize(new[n].text) == normalize(
            self.pending[n].text
        ):
            n += 1
        committed, self.pending = new[:n], new[n:]
        self._mark_committed(committed)
        return committed

    def flush(self) -> List[Word]:
        """Commit everything that is still pending."""
        committed, self.pending = self.pending, []
        self._mark_committed(committed)
        return committed

    def window_cleared(self, keep_last: int = 0) -> None:
        """The audio of committed words has been dropped from the window, except
        possibly the last ``keep_last`` words."""
        self._in_window = self._in_window[-keep_last:] if keep_last else []

    @property
    def words_in_window(self) -> int:
        return len(self._in_window)

    def _mark_committed(self, words: List[Word]) -> None:
        if words:
            self.last_end = max(self.last_end, words[-1].end)
            self._recent.extend(words)
            self._in_window.extend(normalize(w.text) for w in words)

    def _skip_committed(self, words: List[Word]) -> List[Word]:
        done = self._in_window
        if done:
            hyp = [normalize(w.text) for w in words]
            # Usually the hypothesis starts with (the tail of) the committed words.
            for k in range(min(len(done), len(hyp)), 0, -1):
                if hyp[:k] == done[-k:]:
                    return words[k:]
            # The start of the window was re-phrased: anchor on the last 2-3 committed
            # words, preferring the match closest to where they are expected.
            for m in range(min(self.ANCHOR_WORDS, len(done)), 1, -1):
                matches = [j for j in range(len(hyp) - m + 1) if hyp[j : j + m] == done[-m:]]
                if matches:
                    j = min(matches, key=lambda j: abs(j + m - len(done)))
                    return words[j + m :]
        new = [w for w in words if w.start > self.last_end - self.TOLERANCE_S]
        return self._drop_repeated_tail(new)

    def _drop_repeated_tail(self, new: List[Word]) -> List[Word]:
        # Whisper sometimes re-emits the last committed words with shifted timestamps.
        if not new or not self._recent or new[0].start - self.last_end > 1.0:
            return new
        recent = [normalize(w.text) for w in self._recent]
        for n in range(min(len(recent), len(new)), 0, -1):
            if recent[-n:] == [normalize(w.text) for w in new[:n]]:
                return new[n:]
        return new


@dataclass
class StepResult:
    committed: List[Word] = field(default_factory=list)
    tentative: List[Word] = field(default_factory=list)
    language: Optional[str] = None
    utterance_end: bool = False
    asr_seconds: float = 0.0


class StreamingTranscriber:
    """Turns a stream of 16 kHz audio into committed and tentative words.

    Not thread-safe: call :meth:`feed` and :meth:`process` from one thread.
    """

    MIN_AUDIO_S = 0.3
    # Minimum speech before the first pass of an utterance.
    MIN_SPEECH_S = 1.0
    PROMPT_CHARS = 200
    # Lock the utterance language once detected this confidently on enough audio.
    LANGUAGE_LOCK_PROBABILITY = 0.5
    LANGUAGE_LOCK_MIN_S = 2.0
    # More pending words per second of audio than this means bad timestamps
    # (generous enough for character-level CJK "words").
    MAX_WORDS_PER_S = 8.0

    def __init__(self, engine: ASREngine, vad: VoiceActivityDetector, config: ASRConfig):
        self.engine = engine
        self.vad = vad
        self.config = config
        self.audio = np.zeros(0, dtype=np.float32)
        self.offset = 0.0  # stream time (s) of self.audio[0]
        self.agreement = LocalAgreement()
        self._new_samples = 0
        self._history: Deque[Word] = collections.deque(maxlen=200)
        self._utterance_language: Optional[str] = None
        self.language: Optional[str] = config.language

    # ------------------------------------------------------------------ state

    @property
    def buffered_s(self) -> float:
        return len(self.audio) / SAMPLE_RATE

    @property
    def unprocessed_s(self) -> float:
        """Audio fed since the last :meth:`process` call."""
        return self._new_samples / SAMPLE_RATE

    @property
    def has_pending_text(self) -> bool:
        return bool(self.agreement.pending)

    def feed(self, chunk: np.ndarray) -> None:
        if chunk.size:
            self.audio = np.concatenate([self.audio, chunk.astype(np.float32, copy=False)])
            self._new_samples += len(chunk)

    # ------------------------------------------------------------------ processing

    def process(self, final: bool = False) -> StepResult:
        """Run one recognition step. ``final`` forces the current utterance to end."""
        self._new_samples = 0
        if self.buffered_s < self.MIN_AUDIO_S:
            return self._end_of_speech() if final else StepResult(language=self.language)

        segments = self.vad.speech_segments(self.audio)
        if not segments:
            return self._end_of_speech()

        # Drop leading non-speech (VAD regions are already padded).
        if segments[0][0] > 0.5 and not self.agreement.words_in_window:
            self._trim(segments[0][0])
            segments = [(s - segments[0][0], e - segments[0][0]) for s, e in segments]

        speech_end = segments[-1][1]
        if final or self.buffered_s - speech_end >= self.config.endpoint_silence_s:
            cut = min(self.buffered_s, speech_end + 0.1)
            words, elapsed = self._recognise(self.audio[: int(cut * SAMPLE_RATE)])
            committed = self.agreement.insert(words) + self.agreement.flush()
            self._trim(cut)
            self.agreement.window_cleared()
            self._start_new_utterance()
            return self._finish(
                StepResult(committed, [], self.language, utterance_end=True, asr_seconds=elapsed)
            )

        if not self.agreement.pending and speech_end - segments[0][0] < self.MIN_SPEECH_S:
            # Too little speech for a useful first hypothesis; wait for more audio.
            return StepResult(language=self.language)

        words, elapsed = self._recognise(self.audio)
        result = StepResult(self.agreement.insert(words), [], self.language, asr_seconds=elapsed)
        result.tentative = list(self.agreement.pending)
        if self.buffered_s > self.config.max_buffer_s:
            self._bound_window(result)
        return self._finish(result)

    def _end_of_speech(self) -> StepResult:
        """No speech in the window: commit leftovers and drop old audio."""
        result = StepResult(committed=self.agreement.flush(), language=self.language)
        result.utterance_end = bool(result.committed)
        keep = int(0.5 * SAMPLE_RATE)
        if len(self.audio) > keep:
            self._trim((len(self.audio) - keep) / SAMPLE_RATE)
        self.agreement.window_cleared()
        self._start_new_utterance()
        return self._finish(result)

    def _recognise(self, audio: np.ndarray) -> Tuple[List[Word], float]:
        language = self.config.language or self._utterance_language
        started = time.perf_counter()
        transcription = self.engine.transcribe(audio, language=language, prompt=self._prompt())
        elapsed = time.perf_counter() - started
        if transcription.language:
            self.language = transcription.language
            if (
                self._utterance_language is None
                and transcription.language_probability >= self.LANGUAGE_LOCK_PROBABILITY
                and len(audio) >= self.LANGUAGE_LOCK_MIN_S * SAMPLE_RATE
            ):
                # Keep the language stable for the rest of the utterance so that
                # consecutive hypotheses are comparable.
                self._utterance_language = transcription.language
        return [w.shifted(self.offset) for w in transcription.words], elapsed

    def _bound_window(self, result: StepResult) -> None:
        """Keep the window bounded once it exceeds ``max_buffer_s``."""
        cut = self.agreement.last_end - self.offset
        remaining = self.buffered_s - cut
        plausible = len(self.agreement.pending) <= max(3, self.MAX_WORDS_PER_S * remaining)
        if self.config.task != "translate" and cut > 1.0 and plausible:
            # Normal case: drop the audio of words that are already committed.
            self._trim(cut)
            self.agreement.window_cleared()
            return
        # The hypothesis has not settled over a whole window, or its timestamps
        # cannot be trusted (translation): commit it rather than risk losing it.
        result.committed += self.agreement.flush()
        result.tentative = []
        if self.config.task == "translate":
            # Keep a short tail of audio; the last committed words may still be
            # heard in it, so keep them as text anchors to avoid repeating them.
            self._trim(self.buffered_s - 0.5)
            self.agreement.window_cleared(keep_last=LocalAgreement.ANCHOR_WORDS)
        else:
            self._trim(min(self.buffered_s, max(0.0, self.agreement.last_end - self.offset)))
            self.agreement.window_cleared()

    def _trim(self, seconds: float) -> None:
        samples = min(len(self.audio), max(0, int(seconds * SAMPLE_RATE)))
        self.audio = self.audio[samples:]
        self.offset += samples / SAMPLE_RATE

    def _start_new_utterance(self) -> None:
        self._utterance_language = None

    def _finish(self, result: StepResult) -> StepResult:
        self._history.extend(result.committed)
        return result

    def _prompt(self) -> Optional[str]:
        # Context = committed text that is no longer inside the audio window.
        history = list(self._history)
        if self.agreement.words_in_window:
            history = history[: -self.agreement.words_in_window]
        text = "".join(w.text for w in history).strip()
        if len(text) > self.PROMPT_CHARS:
            text = text[-self.PROMPT_CHARS:]
            text = text.split(" ", 1)[-1] if " " in text else text
        return text or None
