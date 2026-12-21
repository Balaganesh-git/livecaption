# livecaption

Live, YouTube-style subtitles for **any audio playing on your Windows PC**, such as a
video in VLC, mpv, the Films & TV app or a browser. Speech recognition runs
offline on the CPU with [faster-whisper](https://github.com/SYSTRAN/faster-whisper),
so no audio leaves your machine.

```
system audio ──► 16 kHz mono ──► Silero VAD ──► Whisper (sliding window) ──► caption overlay
(WASAPI loopback)  (soxr)          (skips silence,   (words confirmed by two     (always on top,
                                    ends utterances)  consecutive passes)          click-through)
```

* Captures what the speakers/headphones are playing (WASAPI loopback), so it works
  with every player. A microphone or a media file can be used as the source instead.
* Recognises about 100 languages with auto-detection, and can translate them to English.
* Shows up to two caption lines at the bottom of the screen: white text on a
  translucent black box. Words that may still change are shown dimmer until they are
  confirmed.
* Capture, recognition and the UI run on separate threads, so the overlay never freezes.

## Requirements

* Windows 10/11, Python 3.9+, a few hundred MB of disk space for a model.
* No GPU is needed. With an NVIDIA GPU (CUDA 12 and cuDNN 9 installed),
  `--device cuda --compute-type float16` should allow larger models; this path is untested.

## Install

```powershell
cd livecaption
python -m venv .venv
.\.venv\Scripts\activate
pip install -e .            # add ".[dev]" for the test dependencies
```

If your pip is configured for a private package index, add `--index-url https://pypi.org/simple`.

## Usage

Start a video in any player, then run:

```powershell
livecaption                       # caption whatever is playing (auto-detects the language)
```

Stop with **Ctrl+C** in the terminal. The overlay ignores the mouse, so you can keep using
the player underneath it.

More examples:

```powershell
livecaption --lang de             # spoken language is known: faster and more reliable
livecaption --translate --model small   # any language -> English captions
livecaption --model small         # more accurate but slower (see the table below)
livecaption --font-size 30 --position top --lines 3
livecaption --console             # also print the captions in the terminal
livecaption --no-overlay          # terminal only
livecaption --file movie.mp4      # caption a media file's audio track (in real time)
livecaption --source mic          # caption the microphone
livecaption --list-devices        # show capture devices; choose one with --audio-device
livecaption --help                # all options
```

### Models

The first run downloads the model (`base` by default) and caches it. Times below were
measured on an Intel Core Ultra 5 235U laptop CPU (8 threads, int8):

| `--model`  | download | caption delay¹ (shown / confirmed) | notes |
|------------|----------|------------------------------------|-------|
| `tiny`     | 75 MB    | ~1 s / ~2 s                        | noticeably less accurate |
| `base`     | 145 MB   | ~1.5 s / ~2.5 s                    | **default**, good English, fair for other languages |
| `small`    | 480 MB   | ~4 s / ~6 s                        | much better for other languages and for `--translate` |
| `medium`, `large-v3` | 1.5–3 GB | not measured; expected too slow for live use on a CPU | use with a GPU |

¹ Time from a word being spoken until it appears on screen, and until it is confirmed.

Models are normally downloaded from Hugging Face (stored in the Hugging Face cache). If that is
blocked (as on some corporate networks), livecaption downloads OpenAI's official checkpoint from
`openaipublic.azureedge.net` instead and converts it locally (one-time, a few seconds) into
`%LOCALAPPDATA%\livecaption\models` (override with the `LIVECAPTION_MODEL_DIR` environment
variable). Use `--model-source` to choose, and `livecaption --download-model --model small` to
fetch a model in advance. `--model` also accepts a path to any faster-whisper/CTranslate2 model
directory.

## Known limitations

* **Captions lag the speech by a few seconds.** Whisper needs some context and each word is
  confirmed by two recognition passes. Choosing `--lang` and a smaller model reduces the delay.
* **Background music, sound effects and overlapping speakers reduce accuracy.** Whisper may
  also invent text during music or noise. Songs with vocals are captioned like speech.
* **Everything that plays is captioned**, including notification sounds and other apps,
  because the system output mix is captured rather than one player.
* Translation is only into English, and quality depends heavily on the model size (use `small`
  or larger). `large-v3-turbo` cannot translate.
* Players in *exclusive* full-screen mode can cover the overlay. Borderless/windowed full
  screen, which most modern players and browsers use, works.
* The capture device is chosen at start-up. Restart livecaption after switching speakers or
  headphones.
* Not implemented yet (planned): hotkeys and tray menu, saving subtitles (SRT/VTT), a settings
  file, and pre-transcribed captions synchronised with mpv/VLC playback.

## Troubleshooting

* **No captions:** make sure the audio plays on the default output device, or pick the
  device with `--list-devices` / `--audio-device`. Run with `-v` to see recognition timings.
* **Crash on start with Conda/Miniforge Python:** these distributions ship an old
  `msvcp140.dll` that crashes CTranslate2. livecaption works around this automatically by
  loading the newer system copy. If you still see crashes, install the latest
  [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).

## Development

```powershell
pip install -e ".[dev]"
pytest -m "not slow"   # fast unit tests (streaming logic, layout, overlay rendering, ...)
pytest                 # also end-to-end tests with a real model (LIVECAPTION_TEST_MODEL, default base)
```

Layout:

```
src/livecaption/
  cli.py                 command line and app wiring
  config.py              settings dataclasses
  pipeline.py            audio queue -> ASR worker thread -> caption callbacks
  audio/                 loopback + microphone (PyAudioWPatch), file (PyAV) sources
  asr/streaming.py       sliding window, local-agreement commits, VAD endpointing
  asr/faster_whisper_engine.py, asr/vad.py
  overlay/qt_overlay.py  PySide6 caption window; overlay/layout.py line wrapping
  models/                model lookup/download and the OpenAI checkpoint converter
```

`tests/data/speech_en.wav` was generated with the Windows text-to-speech voice
"Microsoft David".
