"""Command-line entry point: ``livecaption``."""

from __future__ import annotations

import argparse
import logging
import os
import signal
import sys
import threading
from typing import List, Optional

from livecaption import __version__
from livecaption.config import (
    AppConfig,
    ASRConfig,
    AudioConfig,
    ModelConfig,
    OverlayConfig,
    default_cpu_threads,
)


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    def _get_help_string(self, action):
        if action.default in (None, False):
            return action.help
        return super()._get_help_string(action)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="livecaption",
        description="Live, YouTube-style subtitles for any audio playing on this PC "
        "(offline speech recognition with faster-whisper).",
        formatter_class=_HelpFormatter,
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")

    g = p.add_argument_group("audio input")
    g.add_argument("--source", choices=["loopback", "mic", "file"], default="loopback",
                   help="loopback = whatever is playing on the speakers/headphones")
    g.add_argument("--file", metavar="PATH", help="audio/video file to caption (implies --source file)")
    g.add_argument("--fast", action="store_true",
                   help="with --file: process as fast as possible instead of in real time")
    g.add_argument("--audio-device", metavar="NAME|INDEX",
                   help="capture device; defaults to the system's default output (loopback) "
                   "or input (mic) device")
    g.add_argument("--list-devices", action="store_true", help="list audio devices and exit")

    g = p.add_argument_group("speech recognition")
    g.add_argument("--model", default=ModelConfig.name,
                   help="Whisper model size (tiny, base, small, medium, large-v3, ...), "
                   "Hugging Face repo id or local CTranslate2 model directory")
    g.add_argument("--model-source", choices=["auto", "huggingface", "openai"], default="auto",
                   help="where to download models from; auto tries Hugging Face, then OpenAI")
    g.add_argument("--lang", default="auto", help="spoken language code (en, de, hi, ...) or auto")
    g.add_argument("--translate", action="store_true", help="translate speech to English captions")
    g.add_argument("--device", default="cpu", choices=["cpu", "cuda", "auto"], help="inference device")
    g.add_argument("--compute-type", default="int8",
                   help="CTranslate2 compute type (int8, int8_float16, float16, float32, ...)")
    g.add_argument("--threads", type=int, default=default_cpu_threads(), help="CPU threads for inference")
    g.add_argument("--beam-size", type=int, default=ASRConfig.beam_size,
                   help="1 = greedy (fastest); 5 = more accurate but slower")
    g.add_argument("--step", type=float, default=ASRConfig.step_s,
                   help="seconds of new audio between recognition passes")
    g.add_argument("--download-model", action="store_true",
                   help="download/prepare the model and exit")

    g = p.add_argument_group("captions")
    g.add_argument("--font-size", type=int, default=OverlayConfig.font_size, help="caption font size (pt)")
    g.add_argument("--font", default=OverlayConfig.font_family, help="caption font family")
    g.add_argument("--position", choices=["bottom", "top"], default=OverlayConfig.position)
    g.add_argument("--margin", type=int, default=OverlayConfig.margin,
                   help="distance from the screen edge in pixels")
    g.add_argument("--lines", type=int, default=OverlayConfig.max_lines, help="maximum caption lines")
    g.add_argument("--width", type=float, default=OverlayConfig.max_width,
                   help="maximum caption width as a fraction of the screen width")
    g.add_argument("--opacity", type=float, default=OverlayConfig.bg_opacity,
                   help="caption background opacity (0-1)")
    g.add_argument("--screen", type=int, help="screen index for the captions (default: primary)")
    g.add_argument("--clear-after", type=float, default=ASRConfig.clear_after_s,
                   help="hide captions after this many seconds without speech")
    g.add_argument("--no-overlay", action="store_true", help="do not show the caption window")
    g.add_argument("--console", action="store_true", help="also print captions to the terminal")
    p.add_argument("-v", "--verbose", action="store_true", help="log recognition timing")
    return p


def config_from_args(args: argparse.Namespace) -> AppConfig:
    language = None if args.lang.lower() == "auto" else args.lang.lower()
    if language is not None:
        from faster_whisper.tokenizer import _LANGUAGE_CODES

        if language not in _LANGUAGE_CODES:
            raise SystemExit(f"livecaption: unknown language code {args.lang!r}")
    source = "file" if args.file else args.source
    return AppConfig(
        model=ModelConfig(
            name=args.model,
            device=args.device,
            compute_type=args.compute_type,
            cpu_threads=max(1, args.threads),
            source=args.model_source,
        ),
        asr=ASRConfig(
            language=language,
            task="translate" if args.translate else "transcribe",
            beam_size=max(1, args.beam_size),
            step_s=max(0.2, args.step),
            clear_after_s=args.clear_after,
        ),
        audio=AudioConfig(source=source, path=args.file, device=args.audio_device, realtime=not args.fast),
        overlay=OverlayConfig(
            enabled=not args.no_overlay,
            font_family=args.font,
            font_size=args.font_size,
            position=args.position,
            margin=args.margin,
            max_lines=max(1, args.lines),
            max_width=args.width,
            bg_opacity=args.opacity,
            screen=args.screen,
        ),
        console=args.console or args.no_overlay,
        verbose=args.verbose,
    )


class ConsolePrinter:
    """Prints committed words as they arrive, one line per utterance."""

    def __init__(self, stream=None):
        self.stream = stream
        self._line_open = False
        self._lock = threading.Lock()

    def __call__(self, words, utterance_end: bool) -> None:
        stream = self.stream or sys.stdout
        with self._lock:
            text = "".join(w.text for w in words)
            if not self._line_open:
                text = text.lstrip()
            if text:
                stream.write(text)
                self._line_open = True
            if utterance_end and self._line_open:
                stream.write("\n")
                self._line_open = False
            stream.flush()


def _status(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        # Captions may contain characters the console/pipe encoding cannot represent.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    if args.file and args.source not in ("loopback", "file"):
        raise SystemExit("livecaption: --file cannot be combined with --source mic")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    logging.getLogger("faster_whisper").setLevel(logging.WARNING)
    if args.list_devices:
        from livecaption.audio import list_devices

        print(list_devices())
        return 0

    config = config_from_args(args)
    if config.audio.source == "file" and not config.audio.path:
        raise SystemExit("livecaption: --source file needs --file PATH")

    try:
        if args.download_model:
            from livecaption.models import resolve_model

            path = resolve_model(config.model.name, config.model.source, log=_status)
            _status(f"Model ready at {path}")
            return 0
        return run(config)
    except KeyboardInterrupt:
        return 130
    except Exception as exc:  # missing device, model download failure, ...
        if config.verbose:
            raise
        _status(f"livecaption: error: {exc}")
        return 1


def run(config: AppConfig) -> int:
    from livecaption.asr.faster_whisper_engine import FasterWhisperEngine
    from livecaption.asr.streaming import StreamingTranscriber
    from livecaption.asr.vad import SileroVAD
    from livecaption.audio import create_source
    from livecaption.pipeline import CaptionPipeline

    source = create_source(config.audio)
    _status(f"Loading Whisper model '{config.model.name}' ({config.model.device}, {config.model.compute_type})...")
    engine = FasterWhisperEngine(config.model, config.asr, log=_status)
    if not engine.is_multilingual and (config.asr.task == "translate" or config.asr.language not in (None, "en")):
        _status("Note: this is an English-only model; use a multilingual model for other languages.")
    if config.asr.task == "translate" and config.model.name in ("tiny", "base"):
        _status("Tip: translation is much better with --model small (or larger), at the cost of more delay.")
    transcriber = StreamingTranscriber(engine, SileroVAD(threshold=config.asr.vad_threshold), config.asr)
    printer = ConsolePrinter() if config.console else None

    if not config.overlay.enabled:
        pipeline = CaptionPipeline(source, transcriber, config.asr, on_caption=lambda c: None, on_words=printer)
        return _run_headless(pipeline, source)
    return _run_with_overlay(config, pipeline_factory=lambda on_caption, on_finished: CaptionPipeline(
        source, transcriber, config.asr, on_caption=on_caption, on_words=printer, on_finished=on_finished
    ), source=source)


def _install_stop_handler(handler) -> None:
    signal.signal(signal.SIGINT, handler)
    if hasattr(signal, "SIGBREAK"):  # Ctrl+Break on Windows
        signal.signal(signal.SIGBREAK, handler)


def _run_headless(pipeline, source) -> int:
    stop = threading.Event()
    _install_stop_handler(lambda *_: stop.set())
    pipeline.start()
    _status(f"Captioning {source.description}. Press Ctrl+C to stop.")
    try:
        while not stop.is_set() and not pipeline.wait(0.2):
            pass
    finally:
        pipeline.stop()
    return _report_error(pipeline)


def _run_with_overlay(config: AppConfig, pipeline_factory, source) -> int:
    # Some monitors ship ICC profiles Qt cannot parse; the warning is harmless.
    os.environ.setdefault("QT_LOGGING_RULES", "qt.gui.icc=false")
    from PySide6.QtCore import QObject, QTimer, Signal, Slot
    from PySide6.QtWidgets import QApplication

    from livecaption.overlay.qt_overlay import CaptionOverlay

    class Bridge(QObject):
        finished = Signal()

        @Slot()
        def quit_later(self) -> None:
            # Keep the last caption visible briefly after a file ends.
            QTimer.singleShot(int(config.asr.clear_after_s * 1000), app.quit)

    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setQuitOnLastWindowClosed(False)
    overlay = CaptionOverlay(config.overlay)
    overlay.show()
    bridge = Bridge()
    bridge.finished.connect(bridge.quit_later)  # queued: emitted from the worker thread

    pipeline = pipeline_factory(
        lambda c: overlay.caption_changed.emit(c.committed, c.tentative), bridge.finished.emit
    )
    _install_stop_handler(lambda *_: app.quit())
    heartbeat = QTimer()  # lets Python handle Ctrl+C while Qt's event loop runs
    heartbeat.timeout.connect(lambda: None)
    heartbeat.start(200)

    pipeline.start()
    _status(f"Captioning {source.description}. Press Ctrl+C to stop.")
    try:
        app.exec()
    finally:
        pipeline.stop()
        overlay.close()
    return _report_error(pipeline)


def _report_error(pipeline) -> int:
    if pipeline.error is not None:
        _status(f"livecaption: error: {pipeline.error}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
