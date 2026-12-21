"""Wires an audio source to the streaming transcriber on a worker thread.

    audio thread --queue--> ASR worker thread --callback--> UI (Qt signal) / console
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, List, Optional

import numpy as np

from livecaption import SAMPLE_RATE
from livecaption.asr.base import Word
from livecaption.asr.streaming import StepResult, StreamingTranscriber
from livecaption.audio.base import AudioSource
from livecaption.config import ASRConfig

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Caption:
    committed: str  # confirmed text (recent tail)
    tentative: str  # unconfirmed text that may still change
    language: Optional[str] = None

    @property
    def empty(self) -> bool:
        return not (self.committed or self.tentative)


class CaptionText:
    """Rolling caption text: committed words since the last clear, plus tentative words."""

    MAX_CHARS = 400

    def __init__(self) -> None:
        self.committed = ""
        self.tentative = ""

    def update(self, committed: List[Word], tentative: List[Word]) -> bool:
        before = (self.committed, self.tentative)
        if committed:
            self.committed += "".join(w.text for w in committed)
            if not before[0]:
                self.committed = self.committed.lstrip()
            if len(self.committed) > self.MAX_CHARS:
                tail = self.committed[-self.MAX_CHARS :]
                self.committed = tail[tail.find(" ") + 1 :] if " " in tail else tail
        self.tentative = "".join(w.text for w in tentative)
        if not self.committed:
            self.tentative = self.tentative.lstrip()
        return (self.committed, self.tentative) != before

    def clear(self) -> bool:
        changed = bool(self.committed or self.tentative)
        self.committed = self.tentative = ""
        return changed


class CaptionPipeline:
    # Feed at most this much backlog per recognition step so a slow pass is
    # followed by one catch-up pass rather than many small ones.
    MAX_FEED_S = 8.0

    def __init__(
        self,
        source: AudioSource,
        transcriber: StreamingTranscriber,
        config: ASRConfig,
        on_caption: Callable[[Caption], None],
        on_words: Optional[Callable[[List[Word], bool], None]] = None,
        on_finished: Optional[Callable[[], None]] = None,
        max_feed_s: float = MAX_FEED_S,
    ):
        self.source = source
        self.transcriber = transcriber
        self.config = config
        self.on_caption = on_caption
        self.on_words = on_words
        self.on_finished = on_finished
        self.max_feed_s = max_feed_s
        self.error: Optional[BaseException] = None
        self._queue: "queue.Queue[np.ndarray]" = queue.Queue()
        self._stop = threading.Event()
        self._done = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._text = CaptionText()

    # ------------------------------------------------------------------ control

    def start(self) -> None:
        self._thread = threading.Thread(target=self._run, daemon=True, name="asr-worker")
        self._thread.start()
        try:
            self.source.start(self._queue.put)
        except BaseException:
            self._stop.set()
            self._thread.join(timeout=5)
            raise

    def stop(self) -> None:
        self._stop.set()
        self.source.stop()
        if self._thread is not None:
            self._thread.join(timeout=10)

    def wait(self, timeout: Optional[float] = None) -> bool:
        """Wait until a finite source has been fully transcribed."""
        return self._done.wait(timeout)

    @property
    def done(self) -> bool:
        return self._done.is_set()

    # ------------------------------------------------------------------ worker

    def _run(self) -> None:
        backlog = np.zeros(0, dtype=np.float32)
        now = time.monotonic()
        last_audio = last_words = now
        flushed = True
        try:
            while not self._stop.is_set():
                backlog = self._drain(backlog, block=len(backlog) == 0)
                now = time.monotonic()
                if len(backlog):
                    take = int(self.max_feed_s * SAMPLE_RATE)
                    self.transcriber.feed(backlog[:take])
                    backlog = backlog[take:]
                    last_audio = now
                    flushed = False

                source_done = self.source.finished and self._queue.empty() and not len(backlog)
                result: Optional[StepResult] = None
                if self.transcriber.unprocessed_s >= self.config.step_s:
                    result = self.transcriber.process()
                elif not flushed and (source_done or now - last_audio >= self.config.idle_flush_s):
                    # Source ended or went quiet (e.g. playback paused): finish the utterance.
                    result = self.transcriber.process(final=True)
                    flushed = True

                if result is not None:
                    self._report(result)
                    if result.committed or result.tentative:
                        last_words = time.monotonic()
                if (
                    time.monotonic() - last_words >= self.config.clear_after_s
                    and not self.transcriber.has_pending_text
                    and self._text.clear()
                ):
                    self._emit()
                if source_done and flushed:
                    break
        except BaseException as exc:
            self.error = exc
            log.exception("Transcription worker failed")
        finally:
            if getattr(self.source, "error", None) is not None and self.error is None:
                self.error = self.source.error
            self._done.set()
            if self.on_finished is not None:
                self.on_finished()

    def _drain(self, backlog: np.ndarray, block: bool) -> np.ndarray:
        chunks = [backlog] if len(backlog) else []
        try:
            chunks.append(self._queue.get(timeout=0.1) if block else self._queue.get_nowait())
            while True:
                chunks.append(self._queue.get_nowait())
        except queue.Empty:
            pass
        return np.concatenate(chunks) if chunks else backlog

    def _report(self, result: StepResult) -> None:
        if self.on_words is not None and (result.committed or result.utterance_end):
            self.on_words(result.committed, result.utterance_end)
        if self._text.update(result.committed, result.tentative):
            self._emit(result.language)
        if result.asr_seconds:
            log.debug(
                "asr %.2fs window %.1fs lang=%s +%d words, %d tentative",
                result.asr_seconds,
                self.transcriber.buffered_s,
                result.language,
                len(result.committed),
                len(result.tentative),
            )

    def _emit(self, language: Optional[str] = None) -> None:
        self.on_caption(Caption(self._text.committed, self._text.tentative, language))
