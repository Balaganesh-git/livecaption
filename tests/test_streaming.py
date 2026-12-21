import numpy as np

from livecaption import SAMPLE_RATE
from livecaption.asr.streaming import StreamingTranscriber, normalize
from livecaption.config import ASRConfig
from helpers import EnergyVAD, ScriptedEngine, make_script


def stream(audio, transcriber, step_s=1.0):
    """Feed audio in real-time-sized steps; return all step results."""
    step = int(step_s * SAMPLE_RATE)
    results = []
    for i in range(0, len(audio), step):
        transcriber.feed(audio[i : i + step])
        results.append(transcriber.process())
    results.append(transcriber.process(final=True))
    return results


def make_transcriber(script, squeeze=False, **config):
    holder = {}
    engine = ScriptedEngine(script, lambda: holder["t"], squeeze=squeeze)
    holder["t"] = StreamingTranscriber(engine, EnergyVAD(), ASRConfig(**config))
    return holder["t"], engine


def committed_text(results):
    return "".join(w.text for r in results for w in r.committed).strip()


def test_streams_two_sentences_into_committed_words_exactly_once():
    script, audio = make_script(["the quick brown fox jumps", "live captions are useful"])
    transcriber, _ = make_transcriber(script)
    results = stream(audio, transcriber)
    assert committed_text(results) == "the quick brown fox jumps live captions are useful"
    # Each sentence is closed by a pause, which ends the utterance.
    assert sum(r.utterance_end for r in results) == 2


def test_unstable_last_word_is_tentative_until_confirmed():
    # 0.4 s words so that the 1 s steps cut words in half.
    script, audio = make_script(["one two three four five six"], word_s=0.4)
    transcriber, _ = make_transcriber(script)
    results = stream(audio, transcriber)
    for r in results:
        assert all(not w.text.endswith("?") for w in r.committed)
    assert any(w.text.endswith("?") for r in results for w in r.tentative)
    assert committed_text(results) == "one two three four five six"


def test_words_are_committed_before_the_utterance_ends():
    script, audio = make_script([" ".join(f"w{i}" for i in range(20))], word_s=0.4)
    transcriber, _ = make_transcriber(script)
    results = stream(audio, transcriber)
    first_end = next(i for i, r in enumerate(results) if r.utterance_end)
    assert len([w for r in results[:first_end] for w in r.committed]) >= 10


def test_silence_does_not_call_the_engine():
    transcriber, engine = make_transcriber([])
    stream(np.zeros(5 * SAMPLE_RATE, dtype=np.float32), transcriber)
    assert engine.calls == []
    assert transcriber.buffered_s <= 0.5


def test_long_continuous_speech_keeps_the_window_bounded():
    script, audio = make_script([" ".join(f"w{i}" for i in range(100))], word_s=0.3)
    transcriber, engine = make_transcriber(script, max_buffer_s=8.0)
    results = stream(audio, transcriber)
    assert committed_text(results) == " ".join(f"w{i}" for i in range(100))
    assert max(end - start for start, end, _ in engine.calls) <= 8.0 + 1.0 + 1e-6


def test_prompt_carries_text_that_scrolled_out_of_the_window():
    script, audio = make_script(["alpha beta gamma", "delta epsilon"])
    transcriber, engine = make_transcriber(script)
    stream(audio, transcriber)
    last_prompt = engine.calls[-1][2]
    assert last_prompt is not None and last_prompt.endswith("alpha beta gamma")


def test_unreliable_timestamps_neither_lose_nor_repeat_words():
    # Long continuous speech overflows the window; timestamps are useless, as when translating.
    script, audio = make_script([" ".join(f"w{i}" for i in range(80))], word_s=0.3)
    transcriber, _ = make_transcriber(script, squeeze=True, max_buffer_s=8.0, task="translate")
    results = stream(audio, transcriber)
    assert [normalize(w.text) for r in results for w in r.committed] == [f"w{i}" for i in range(80)]
