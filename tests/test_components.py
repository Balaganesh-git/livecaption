import os
import pickle
import zipfile

import pytest

from livecaption.asr.base import Word
from livecaption.models.openai_convert import load_checkpoint
from livecaption.pipeline import CaptionText


def test_caption_text_rolls_and_strips():
    text = CaptionText()
    assert text.update([Word(0, 1, " Hello")], [Word(1, 2, " wor")])
    assert (text.committed, text.tentative) == ("Hello", " wor")
    assert text.update([Word(1, 2, " world.")], [])
    assert (text.committed, text.tentative) == ("Hello world.", "")
    assert not text.update([], [])
    text.update([Word(0, 1, " word")] * 200, [])
    assert len(text.committed) <= CaptionText.MAX_CHARS
    assert not text.committed.startswith(" ")
    assert text.clear() and text.committed == ""


class _Evil:
    def __reduce__(self):
        return (os.system, ("echo pwned",))


def test_checkpoint_loader_refuses_arbitrary_globals(tmp_path):
    path = tmp_path / "evil.pt"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", pickle.dumps({"dims": {}, "model_state_dict": _Evil()}))
    with pytest.raises(pickle.UnpicklingError, match="Refusing"):
        load_checkpoint(path)


def test_overlay_renders_caption_box(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    from livecaption.config import OverlayConfig
    from livecaption.overlay.qt_overlay import CaptionOverlay

    app = QApplication.instance() or QApplication([])
    overlay = CaptionOverlay(OverlayConfig(max_lines=2))
    flags = overlay.windowFlags()
    assert flags & Qt.WindowType.WindowTransparentForInput
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert flags & Qt.WindowType.FramelessWindowHint

    # (The offscreen platform's dummy font is ~32 px per character.)
    overlay.set_caption("Hi", " there")
    image = overlay.grab().toImage()
    x = image.width() // 2
    assert image.pixelColor(x, image.height() - 5).alpha() > 100  # one line: bottom row
    assert image.pixelColor(x, 5).alpha() == 0  # top row stays transparent

    overlay.set_caption("word " * 60, "")
    image = overlay.grab().toImage()
    assert len(overlay._lines) == 2
    assert image.pixelColor(x, 5).alpha() > 100
    overlay.close()
    app.processEvents()


def test_file_source_decodes_wav_to_16k(speech_wav):
    from livecaption.audio.file import iter_file_audio

    chunks = list(iter_file_audio(str(speech_wav), chunk_s=0.5))
    total = sum(len(c) for c in chunks)
    assert 15 < total / 16000 < 16
    assert all(c.dtype.name == "float32" for c in chunks)
