"""Fakes for testing the streaming logic without a real model."""

import numpy as np

from livecaption import SAMPLE_RATE
from livecaption.asr.base import Transcription, Word


class EnergyVAD:
    """Test VAD: speech wherever the synthetic signal is non-zero."""

    def speech_segments(self, audio):
        active = np.abs(audio) > 1e-3
        segments, start = [], None
        for i in range(0, len(audio), 160):  # 10 ms frames
            on = bool(active[i : i + 160].any())
            if on and start is None:
                start = i
            elif not on and start is not None:
                segments.append((start / SAMPLE_RATE, i / SAMPLE_RATE))
                start = None
        if start is not None:
            segments.append((start / SAMPLE_RATE, len(audio) / SAMPLE_RATE))
        return segments


class ScriptedEngine:
    """Fake ASR engine that 'hears' words from a script with absolute timestamps.

    Words fully contained in the audio window are returned exactly; a word cut
    off at the window edge is returned misheard (``<text>?``) to mimic Whisper's
    unstable last word. With ``squeeze=True`` all word timestamps are crammed
    into the last half second of the window, like Whisper's unreliable
    alignment when translating.
    """

    def __init__(self, script, transcriber_ref, squeeze=False):
        self.script = script
        self.ref = transcriber_ref
        self.squeeze = squeeze
        self.calls = []

    def transcribe(self, audio, *, language=None, prompt=None):
        start = self.ref().offset
        end = start + len(audio) / SAMPLE_RATE
        self.calls.append((start, end, prompt))
        words = []
        for w in self.script:
            if w.start >= start and w.end <= end:
                words.append(Word(w.start - start, w.end - start, w.text))
            elif w.start >= start and w.start < end:
                words.append(Word(w.start - start, end - start, w.text + "?"))
        if self.squeeze and words:
            duration = end - start
            step = 0.5 / len(words)
            words = [
                Word(duration - 0.5 + i * step, duration - 0.5 + (i + 1) * step, w.text)
                for i, w in enumerate(words)
            ]
        return Transcription(words, "en", 0.99)


def make_script(sentences, word_s=0.4, pause_s=1.5, lead_s=0.5):
    """Build (script, audio): words of each sentence back-to-back, sentences separated by pauses."""
    script, t = [], lead_s
    for sentence in sentences:
        for word in sentence.split():
            script.append(Word(t, t + word_s, " " + word))
            t += word_s
        t += pause_s
    audio = np.zeros(int(t * SAMPLE_RATE), dtype=np.float32)
    for w in script:
        audio[int(w.start * SAMPLE_RATE) : int(w.end * SAMPLE_RATE)] = 0.5
    return script, audio
