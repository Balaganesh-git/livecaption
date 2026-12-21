"""Audio/video file source (decoded with PyAV, which faster-whisper already uses)."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Iterator, Optional

import numpy as np

from livecaption import SAMPLE_RATE
from livecaption.audio.base import AudioCallback, AudioSource


def _open_container(path: str):
    import av

    try:
        return av.open(path, metadata_errors="ignore")
    except TypeError:  # PyAV >= 19 no longer accepts this option
        return av.open(path)


def iter_file_audio(path: str, chunk_s: float = 0.1) -> Iterator[np.ndarray]:
    """Yield 16 kHz mono float32 chunks of the first audio stream of ``path``."""
    from av.audio.resampler import AudioResampler

    chunk = int(chunk_s * SAMPLE_RATE)
    pending = np.zeros(0, dtype=np.float32)
    with _open_container(str(path)) as container:
        stream = next((s for s in container.streams if s.type == "audio"), None)
        if stream is None:
            raise ValueError(f"{path} has no audio stream")
        resampler = AudioResampler(format="flt", layout="mono", rate=SAMPLE_RATE)
        frames = container.decode(stream)
        for frame in _with_flush(frames):
            for out in resampler.resample(frame):
                data = out.to_ndarray().reshape(-1).astype(np.float32, copy=False)
                pending = np.concatenate([pending, data])
                while len(pending) >= chunk:
                    yield pending[:chunk]
                    pending = pending[chunk:]
    if len(pending):
        yield pending


def _with_flush(frames):
    yield from frames
    yield None  # flushes the resampler


class FileSource(AudioSource):
    """Plays a file's audio into the pipeline, optionally at real-time speed."""

    def __init__(self, path: str, realtime: bool = True, chunk_s: float = 0.1):
        super().__init__()
        if not Path(path).is_file():
            raise FileNotFoundError(f"File not found: {path}")
        self.path = path
        self.realtime = realtime
        self.chunk_s = chunk_s
        self.description = f"file {Path(path).name}" + ("" if realtime else " (fast)")
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.error: Optional[BaseException] = None

    def start(self, on_audio: AudioCallback) -> None:
        self._thread = threading.Thread(target=self._run, args=(on_audio,), daemon=True, name="file-audio")
        self._thread.start()

    def _run(self, on_audio: AudioCallback) -> None:
        started = time.monotonic()
        sent = 0
        try:
            for chunk in iter_file_audio(self.path, self.chunk_s):
                if self._stop.is_set():
                    break
                if self.realtime:
                    delay = started + sent / SAMPLE_RATE - time.monotonic()
                    if delay > 0 and self._stop.wait(delay):
                        break
                on_audio(chunk)
                sent += len(chunk)
        except BaseException as exc:  # surfaced by the pipeline
            self.error = exc
        finally:
            self._finished.set()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(timeout=2)
