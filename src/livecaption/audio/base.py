from __future__ import annotations

import abc
import threading
from typing import Callable, Optional

import numpy as np

from livecaption import SAMPLE_RATE

AudioCallback = Callable[[np.ndarray], None]


class AudioSource(abc.ABC):
    """Produces 16 kHz mono float32 audio and passes it to a callback.

    The callback is invoked from a background thread owned by the source.
    """

    description = "audio"

    def __init__(self) -> None:
        self._finished = threading.Event()

    @abc.abstractmethod
    def start(self, on_audio: AudioCallback) -> None: ...

    @abc.abstractmethod
    def stop(self) -> None: ...

    @property
    def finished(self) -> bool:
        """True once a finite source (e.g. a file) has delivered all its audio."""
        return self._finished.is_set()


class Downmixer:
    """Converts interleaved multi-channel float32 audio at any rate to 16 kHz mono."""

    def __init__(self, in_rate: int, channels: int):
        self.channels = max(1, channels)
        self._resampler: Optional[object] = None
        if int(in_rate) != SAMPLE_RATE:
            import soxr

            self._resampler = soxr.ResampleStream(in_rate, SAMPLE_RATE, 1, dtype="float32")

    def __call__(self, interleaved: np.ndarray) -> np.ndarray:
        frames = interleaved.reshape(-1, self.channels)
        mono = frames.mean(axis=1, dtype=np.float32) if self.channels > 1 else frames[:, 0]
        mono = np.ascontiguousarray(mono, dtype=np.float32)
        if self._resampler is not None:
            mono = self._resampler.resample_chunk(mono)
        return mono
