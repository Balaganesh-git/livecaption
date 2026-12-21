"""Sound-card sources via PortAudio (PyAudioWPatch adds WASAPI loopback on Windows)."""

from __future__ import annotations

from typing import Iterator, Optional

import numpy as np

from livecaption.audio.base import AudioCallback, AudioSource, Downmixer


def _pyaudio():
    try:
        import pyaudiowpatch as pyaudio
    except ImportError:  # other platforms: plain PyAudio has the same API (no loopback)
        try:
            import pyaudio  # type: ignore[no-redef]
        except ImportError as exc:
            raise RuntimeError(
                "Audio capture needs PyAudioWPatch (Windows): pip install PyAudioWPatch"
            ) from exc
    return pyaudio


def _matches(info: dict, wanted: str) -> bool:
    if wanted.isdigit():
        return int(wanted) == info["index"]
    return wanted.lower() in info["name"].lower()


class _PortAudioSource(AudioSource):
    BLOCK_S = 0.05

    def __init__(self, device: Optional[str] = None):
        super().__init__()
        self.device = device
        self._pa = None
        self._stream = None

    def _select_device(self, pa, pyaudio) -> dict:
        raise NotImplementedError

    def start(self, on_audio: AudioCallback) -> None:
        pyaudio = _pyaudio()
        self._pa = pa = pyaudio.PyAudio()
        try:
            info = self._select_device(pa, pyaudio)
            rate = int(info["defaultSampleRate"])
            channels = max(1, min(int(info["maxInputChannels"]), 8))
            mixer = Downmixer(rate, channels)

            def callback(in_data, frame_count, time_info, status):
                chunk = mixer(np.frombuffer(in_data, dtype=np.float32))
                if chunk.size:
                    on_audio(chunk)
                return None, pyaudio.paContinue

            self._stream = pa.open(
                format=pyaudio.paFloat32,
                channels=channels,
                rate=rate,
                input=True,
                input_device_index=info["index"],
                frames_per_buffer=int(rate * self.BLOCK_S),
                stream_callback=callback,
            )
            self.description = f"{info['name']} ({rate} Hz, {channels} ch)"
            self._stream.start_stream()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.stop_stream()
                stream.close()
            except Exception:
                pass
        pa, self._pa = self._pa, None
        if pa is not None:
            pa.terminate()


class LoopbackSource(_PortAudioSource):
    """Captures what is playing on an output device (WASAPI loopback)."""

    description = "system audio (loopback)"

    def _select_device(self, pa, pyaudio) -> dict:
        if not hasattr(pa, "get_loopback_device_info_generator"):
            raise RuntimeError("System-audio capture is only supported on Windows (WASAPI loopback)")
        if self.device is None:
            try:
                return pa.get_default_wasapi_loopback()
            except Exception as exc:
                raise RuntimeError("No default output device found for loopback capture") from exc
        for info in pa.get_loopback_device_info_generator():
            if _matches(info, self.device):
                return info
        raise RuntimeError(f"No loopback device matches {self.device!r}; see --list-devices")


class MicrophoneSource(_PortAudioSource):
    description = "microphone"

    def _select_device(self, pa, pyaudio) -> dict:
        if self.device is None:
            return pa.get_default_input_device_info()
        for info in _input_devices(pa):
            if _matches(info, self.device):
                return info
        raise RuntimeError(f"No input device matches {self.device!r}; see --list-devices")


def _input_devices(pa) -> Iterator[dict]:
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["maxInputChannels"] > 0 and not info.get("isLoopbackDevice", False):
            yield info


def describe_devices() -> str:
    pyaudio = _pyaudio()
    pa = pyaudio.PyAudio()
    try:
        lines = []
        if hasattr(pa, "get_loopback_device_info_generator"):
            try:
                default = pa.get_default_wasapi_loopback()["index"]
            except Exception:
                default = None
            lines.append("Loopback (system audio) devices, use with --source loopback:")
            for info in pa.get_loopback_device_info_generator():
                mark = "*" if info["index"] == default else " "
                lines.append(f" {mark} [{info['index']}] {info['name']}")
        try:
            default = pa.get_default_input_device_info()["index"]
        except Exception:
            default = None
        lines.append("Input devices, use with --source mic:")
        for info in _input_devices(pa):
            host = pa.get_host_api_info_by_index(info["hostApi"])["name"]
            mark = "*" if info["index"] == default else " "
            lines.append(f" {mark} [{info['index']}] {info['name']} ({host})")
        lines.append("(* = default; pass an index or part of a name to --audio-device)")
        return "\n".join(lines)
    finally:
        pa.terminate()
