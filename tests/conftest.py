from pathlib import Path

import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture
def speech_wav():
    return DATA / "speech_en.wav"
