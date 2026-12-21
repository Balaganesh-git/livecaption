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

## Quick start (Windows)

These steps take about 10 minutes the first time. You type the commands into
**PowerShell**: press the Windows key, type `PowerShell`, and press Enter.

### 1. What you need

* **Windows 10 or 11, 64-bit**, on an Intel or AMD PC. Windows on ARM is not supported,
  because the speech engine has no ARM build.
* **Python 3.14, 64-bit** (3.10, 3.11, 3.12 and 3.13 also work).
  > ⚠️ **Do not install Python 3.15** (the newest version on python.org). One of the required
  > packages (onnxruntime) is not available for it yet, so installation fails. Python 3.9
  > might work but is no longer maintained and is untested.

  1. Open the [Python 3.14.11 download page](https://www.python.org/downloads/release/python-31411/)
     and click **Windows installer (64-bit)**.
  2. Run the installer, tick **"Add python.exe to PATH"** at the bottom of the first screen, and
     click **Install Now**.
  3. Close PowerShell and open a new one, then check the version:
     ```powershell
     python --version
     ```
     It must print `Python 3.10` to `Python 3.14`. If it prints another version, says the command
     is not recognised, or opens the Microsoft Store, see
     [Troubleshooting](#troubleshooting).
* **Git**, to download the code: [git-scm.com/download/win](https://git-scm.com/download/win)
  (the default options are fine). Without Git, you can use **Download ZIP** instead (step 2).
* **About 1 GB of free disk space**, and **internet access during installation and the first
  run**. After that, livecaption works offline.

### 2. Download the code

```powershell
cd $HOME
git clone https://github.com/Balaganesh-git/livecaption
cd livecaption
```

This creates the folder `livecaption` in your user folder (for example `C:\Users\you\livecaption`).

*Without Git:* open https://github.com/Balaganesh-git/livecaption, click the green **Code**
button, then **Download ZIP**. Right-click the ZIP and choose **Extract All**. In PowerShell,
`cd` into the extracted folder that contains `README.md`. It is called `livecaption-main`, and
Windows may nest it one level deeper. Tip: type `cd `, then drag the folder from File Explorer
into the PowerShell window and press Enter. Use that folder wherever this guide says
`$HOME\livecaption`.

### 3. Install (one time)

> 🏢 **Work computer?** If your company configures pip to use its own package server (for
> example Artifactory), the install stops with `User for <server>:` or `EOFError`. Prevent this
> by first running the following line in the **same** PowerShell window. It only affects that
> window.
> ```powershell
> $env:PIP_INDEX_URL = "https://pypi.org/simple"
> ```

In the `livecaption` folder, run these three commands one after another:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e .
```

1. The first command creates a private Python environment in the `.venv` subfolder, so nothing is
   installed system-wide.
2. The second updates pip, Python's installer.
3. The third installs livecaption and its components. This downloads a few hundred MB and takes a
   few minutes.

Check that it worked:

```powershell
.\.venv\Scripts\livecaption.exe --help
```

### 4. Test it (recommended)

```powershell
.\.venv\Scripts\livecaption.exe --file tests\data\speech_en.wav --console
```

* **Model download:** the first run downloads the speech model (about 145 MB, a minute or two).
* **What you should see:** captions at the bottom of the screen. The terminal prints:
  ```
  The quick brown fox jumps over the lazy dog.
  Live captions make videos much easier to follow.
  Today the weather is sunny and warm, so we are going to the beach.
  ```
* **When it finishes:** the captions disappear and livecaption exits by itself a few seconds after
  the clip ends.

### 5. Caption a video

1. In PowerShell, in the `livecaption` folder, run:
   ```powershell
   .\.venv\Scripts\livecaption.exe
   ```
2. Wait for `Captioning ... Press Ctrl+C to stop.`
3. Play a video in any player (VLC, Media Player, a browser, ...). Captions appear at the bottom of
   the screen, about two seconds behind the speech. Windowed and normal full-screen playback both
   work. The captions ignore the mouse, so you can keep using the player underneath.
4. **To stop**, click the PowerShell window and press **Ctrl+C**.

### Starting it again later

Open PowerShell and run:

```powershell
cd $HOME\livecaption
.\.venv\Scripts\livecaption.exe
```

You can add options such as `--lang de` or `--translate` (see [Usage](#usage)).

*Optional:* after running `.\.venv\Scripts\Activate.ps1`, you can type just `livecaption` in that
window. If PowerShell says *"running scripts is disabled on this system"*, either keep using the
full `.\.venv\Scripts\livecaption.exe` path, or first run
`Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, which affects only the current
window.

### Updating

```powershell
cd $HOME\livecaption
git pull
.\.venv\Scripts\python.exe -m pip install -e .
```

On a work computer, set `$env:PIP_INDEX_URL` first, as in step 3. If you used the ZIP download,
download and extract the new ZIP, then repeat step 3.

### Uninstalling

Delete the `livecaption` folder. Downloaded models are stored in
`%LOCALAPPDATA%\livecaption` and, if Hugging Face was used, in `%USERPROFILE%\.cache\huggingface`.

### GPU

No GPU is needed. With an NVIDIA GPU (CUDA 12 and cuDNN 9 installed),
`--device cuda --compute-type float16` should allow larger models; this path is untested.

## Usage

The examples below assume the environment is activated (see
[Starting it again later](#starting-it-again-later)). Otherwise, write
`.\.venv\Scripts\livecaption.exe` instead of `livecaption`.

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

### `pip install` asks `User for artifactory-…:` or fails with `EOFError` (company package server)

```
  Installing build dependencies: finished with status 'error'
  ...
  User for artifactory-ehv.ta.philips.com: ERROR: Exception:
  ...
  EOFError: EOF when reading a line
```

Your computer's pip is configured (for example through the `PIP_CONFIG_FILE` environment
variable or a `pip.ini` file) to download packages from a company server that requires a login.
In the **same** PowerShell window, tell pip to use the public Python Package Index, then run the
failed command again:

```powershell
$env:PIP_INDEX_URL = "https://pypi.org/simple"
.\.venv\Scripts\python.exe -m pip install -e .
```

This lasts only until the window is closed and does not change your company settings. In
Command Prompt (cmd), use `set PIP_INDEX_URL=https://pypi.org/simple` instead. If pypi.org
itself is blocked on your network, ask your IT department.

### `python` is not recognised, opens the Microsoft Store, or shows the wrong version

* Python is missing, or "Add python.exe to PATH" was not ticked. Re-run the Python installer:
  choose **Modify**, then tick **Add Python to environment variables**. Then open a **new**
  PowerShell window.
* If another Python (for example Anaconda) comes first, create the environment with the full path
  of Python 3.14. For a default install, that is:
  ```powershell
  & "$env:LOCALAPPDATA\Programs\Python\Python314\python.exe" -m venv .venv
  ```
  Then continue with the other commands of step 3. They use `.venv`, so they are not affected.

### `requires a different Python: 3.15...` or `ResolutionImpossible` during install

The environment was created with an unsupported Python version, such as 3.15. Install Python 3.14
(see step 1). Then delete the `.venv` folder and repeat step 3, creating the environment with
Python 3.14 as described in the previous item.

### `DLL load failed while importing ...` when starting

Install the latest
[Microsoft Visual C++ Redistributable (x64)](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).

### Other problems

* **No captions:** make sure the audio plays on the default output device, or pick the
  device with `--list-devices` / `--audio-device`. Run with `-v` to see recognition timings.
* **The model download fails:** livecaption tries Hugging Face first and then OpenAI's
  server. Both need internet access the first time. On a restricted network, check the error
  message and see [Models](#models).
* **Crash on start with Conda/Miniforge Python:** these distributions ship an old
  `msvcp140.dll` that crashes CTranslate2. livecaption works around this automatically by
  loading the newer system copy. If you still see crashes, install the latest
  [Microsoft Visual C++ Redistributable](https://learn.microsoft.com/cpp/windows/latest-supported-vc-redist).

## Development

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pytest -m "not slow"   # fast unit tests (streaming logic, layout, overlay rendering, ...)
.\.venv\Scripts\python.exe -m pytest                 # also end-to-end tests with a real model (LIVECAPTION_TEST_MODEL, default base)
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
