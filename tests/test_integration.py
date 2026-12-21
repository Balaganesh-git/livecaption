"""End-to-end tests with a real Whisper model (downloaded/converted on first use)."""

import difflib
import os
import re

import pytest

from livecaption.config import ASRConfig, ModelConfig

pytestmark = pytest.mark.slow

MODEL = os.environ.get("LIVECAPTION_TEST_MODEL", "base")
EXPECTED = (
    "The quick brown fox jumps over the lazy dog. Live captions make videos much easier "
    "to follow. Today the weather is sunny and warm, so we are going to the beach."
)


def similarity(a: str, b: str) -> float:
    def norm(s):
        return re.sub(r"[^\w\s]", "", s.lower()).split()

    return difflib.SequenceMatcher(None, norm(a), norm(b)).ratio()


@pytest.fixture(scope="module")
def engine():
    from livecaption.asr.faster_whisper_engine import FasterWhisperEngine

    return FasterWhisperEngine(ModelConfig(name=MODEL), ASRConfig())


def test_engine_detects_language_and_word_times(engine, speech_wav):
    import numpy as np

    from livecaption.audio.file import iter_file_audio

    audio = np.concatenate(list(iter_file_audio(str(speech_wav))))
    result = engine.transcribe(audio)
    assert result.language == "en" and result.language_probability > 0.9
    assert similarity("".join(w.text for w in result.words), EXPECTED) > 0.9
    starts = [w.start for w in result.words]
    assert starts == sorted(starts) and result.words[-1].end <= len(audio) / 16000 + 0.5


def test_streaming_pipeline_on_file(engine, speech_wav):
    from livecaption.asr.streaming import StreamingTranscriber
    from livecaption.asr.vad import SileroVAD
    from livecaption.audio.file import FileSource
    from livecaption.pipeline import CaptionPipeline

    config = ASRConfig()
    captions, committed, ends = [], [], []

    def on_words(words, utterance_end):
        committed.extend(words)
        ends.append(utterance_end)

    pipeline = CaptionPipeline(
        FileSource(str(speech_wav), realtime=False),
        StreamingTranscriber(engine, SileroVAD(), config),
        config,
        on_caption=captions.append,
        on_words=on_words,
        max_feed_s=config.step_s,  # simulate live 1 s steps, without waiting
    )
    pipeline.start()
    assert pipeline.wait(timeout=180)
    pipeline.stop()

    assert pipeline.error is None
    text = "".join(w.text for w in committed)
    assert similarity(text, EXPECTED) > 0.9, text
    assert sum(ends) >= 3  # one utterance per sentence (pauses between them)
    assert any(c.tentative for c in captions)  # partial results were shown before being confirmed
    assert captions[-1].committed.endswith("beach.")


def test_cli_prints_captions(capsys, speech_wav):
    from livecaption.cli import main

    assert main(["--file", str(speech_wav), "--fast", "--no-overlay", "--model", MODEL]) == 0
    out = capsys.readouterr().out
    assert similarity(out, EXPECTED) > 0.9, out
    assert out.endswith("\n")
