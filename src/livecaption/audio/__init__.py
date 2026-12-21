"""Audio sources. Every source delivers 16 kHz mono float32 chunks to a callback."""

from __future__ import annotations

from livecaption.audio.base import AudioSource
from livecaption.config import AudioConfig


def create_source(config: AudioConfig) -> AudioSource:
    if config.source == "loopback":
        from livecaption.audio.devices import LoopbackSource

        return LoopbackSource(config.device)
    if config.source == "mic":
        from livecaption.audio.devices import MicrophoneSource

        return MicrophoneSource(config.device)
    if config.source == "file":
        from livecaption.audio.file import FileSource

        if not config.path:
            raise ValueError("--source file needs a file path (--file PATH)")
        return FileSource(config.path, realtime=config.realtime)
    raise ValueError(f"Unknown audio source {config.source!r}")


def list_devices() -> str:
    from livecaption.audio.devices import describe_devices

    return describe_devices()


__all__ = ["AudioSource", "create_source", "list_devices"]
