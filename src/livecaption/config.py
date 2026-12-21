"""Configuration dataclasses shared by the CLI, pipeline, engine and overlay."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional


def default_cpu_threads() -> int:
    # CTranslate2 defaults to 4 threads; use more on bigger CPUs but leave headroom
    # for the video player and the UI.
    return max(1, min(8, (os.cpu_count() or 4) - 2))


@dataclass
class ModelConfig:
    # "base" keeps captions ~2-3 s behind speech on a laptop CPU; "small" is more
    # accurate (especially for non-English) but roughly twice as slow.
    name: str = "base"
    device: str = "cpu"
    compute_type: str = "int8"
    cpu_threads: int = field(default_factory=default_cpu_threads)
    # Where to get weights: "auto" tries Hugging Face first, then OpenAI's checkpoint.
    source: str = "auto"
    cache_dir: Optional[str] = None


@dataclass
class ASRConfig:
    language: Optional[str] = None  # None = auto-detect
    task: str = "transcribe"  # or "translate" (to English)
    beam_size: int = 1
    # Run the recogniser whenever this much new audio has arrived.
    step_s: float = 1.0
    # Trim the audio window once it grows past this length.
    max_buffer_s: float = 15.0
    # Silence after speech that ends an utterance (commits all pending words).
    endpoint_silence_s: float = 0.6
    vad_threshold: float = 0.5
    # Commit pending words when no audio has arrived for this long (e.g. video paused).
    idle_flush_s: float = 1.0
    # Clear the captions after this many seconds without new words.
    clear_after_s: float = 4.0


@dataclass
class AudioConfig:
    source: str = "loopback"  # loopback | mic | file
    path: Optional[str] = None  # for source == "file"
    device: Optional[str] = None  # device name substring or index
    realtime: bool = True  # file source: pace audio at playback speed


@dataclass
class OverlayConfig:
    enabled: bool = True
    font_family: str = "Segoe UI"
    font_size: int = 24  # points
    position: str = "bottom"  # bottom | top
    margin: int = 70  # distance from the screen edge, in logical pixels
    max_lines: int = 2
    max_width: float = 0.8  # fraction of the screen width
    bg_opacity: float = 0.75
    screen: Optional[int] = None  # None = primary screen


@dataclass
class AppConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    audio: AudioConfig = field(default_factory=AudioConfig)
    overlay: OverlayConfig = field(default_factory=OverlayConfig)
    console: bool = False
    verbose: bool = False
