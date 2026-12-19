# VanishCam

Real-time local webcam disappearance effects for Windows desktop, live calls, and OBS Virtual Camera.

![Python](https://img.shields.io/badge/Python-3.10%E2%80%933.12-3776AB?style=flat-square&logo=python&logoColor=white)
![Platform](https://img.shields.io/badge/Platform-Windows%2010%2F11-0078D4?style=flat-square&logo=windows&logoColor=white)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks-0097A7?style=flat-square)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-5C3EE8?style=flat-square&logo=opencv&logoColor=white)
![OBS Virtual Camera](https://img.shields.io/badge/Output-OBS%20Virtual%20Camera-302E31?style=flat-square&logo=obsstudio&logoColor=white)
![Processing](https://img.shields.io/badge/Processing-100%25%20Local-16A34A?style=flat-square)
![Live Demo](https://img.shields.io/badge/Browser%20Demo-GitHub%20Pages-1677D2?style=flat-square&logo=github&logoColor=white)

**[Try Live in Your Browser →](https://wani-amaan.github.io/Vanish-CAM/)**

[Try Live](#try-it-live-in-your-browser) · [Features](#key-features) · [Project Structure](#project-structure) · [How to Run](#how-to-run) · [OBS Setup](#obs-virtual-camera-setup-zoom--meet--discord--teams) · [Effects](#effects--gesture-reference) · [Privacy](#privacy--security) · [Troubleshooting](#troubleshooting)

VanishCam runs **100% locally** on your device using MediaPipe Tasks for person segmentation, hand tracking, and face landmarks. The preview window and virtual camera stream remain completely clean—no menus, labels, or watermark overlays are ever drawn onto your video feed.

---

## Try It Live in Your Browser

No installation required: **[wani-amaan.github.io/Vanish-CAM](https://wani-amaan.github.io/Vanish-CAM/)**

- **Desktop & mobile support** — Works on Chrome, Edge, Firefox, and Safari with a responsive Light/Dark interface.
- **No webcam? No problem** — Switch to **Demo Subject** to preview all six effects immediately.
- **Mobile controls** — Defaults to the front camera on phones/tablets with a **Flip** button to toggle between front and rear lenses without reloading models.
- **Use the Windows app** below if you want `OBS Virtual Camera` output for Zoom, Discord, Meet, or Teams.

---

## Key Features

- **Six distinct disappearance modes** — Smooth crossfade, stippled particle scatter, Goku warp teleport, Thanos diagonal ash sweep, horizontal RGB glitch tear, and top-to-bottom Beam Up scan.
- **Hands-free gesture triggers** — Each effect has its own dedicated hand (or face-relative) sign, plus `Space` for manual toggling.
- **OBS Virtual Camera & Unity Capture output** — Automatically streams to `OBS Virtual Camera` or `Unity Capture` for Zoom, Discord, Google Meet, and Microsoft Teams.
- **Clean video output** — Separate desktop launcher UI (`CustomTkinter`) keeps controls off the live camera and virtual camera feeds.
- **Local procedural sound effects** — Synthesizes WAV audio cues locally on first run (`winsound` async playback on Windows).

---

## Project Structure

    Vanish-CAM/
    ├── vanish_cam.py        # Main desktop UI launcher, webcam capture, effects engine, gesture detection & virtual cam output
    ├── sound_fx.py          # Procedural WAV synthesizer and non-blocking local audio player
    ├── setup_models.py      # Downloads official MediaPipe Tasks models on first run
    ├── run3.py              # Standalone hand & face landmark diagnostic demo
    ├── run_windows.bat      # One-click Windows setup & launcher (creates .venv, installs packages, runs app)
    ├── requirements.txt     # Python dependencies
    ├── docs/
    │   └── index.html       # Standalone browser demo hosted on GitHub Pages (100% client-side)
    ├── .gitignore           # Excludes .venv/, downloaded models/, generated WAVs, and __pycache__/
    ├── README.md            # Project documentation
    │
    │   # Created automatically on first run (ignored by Git):
    ├── .venv/               # Local Python virtual environment
    ├── models/              # Downloaded MediaPipe models (selfie_segmenter.tflite, hand_landmarker.task, face_landmarker.task)
    └── assets/
        └── sounds/          # Locally generated WAV sound cues (vanish, beam, particles, snap, teleport, glitch, ready)

### File Roles

| File | Responsibility |
| --- | --- |
| `vanish_cam.py` | Launches the Fluent-style desktop control window, probes webcams, captures the clean background, runs MediaPipe inference, renders the 6 effects, and sends frames to OBS/preview. |
| `sound_fx.py` | Generates crisp mono 16-bit WAV sound effects into `assets/sounds/` and plays them asynchronously without stalling video frames. |
| `setup_models.py` | Fetches `selfie_segmenter.tflite`, `hand_landmarker.task`, and `face_landmarker.task` into `models/` if missing. |
| `run3.py` | Lightweight test utility for verifying MediaPipe face and hand landmark tracking independently of VanishCam effects. |
| `run_windows.bat` | Automates virtual environment setup, `pip install`, model download, and launching `vanish_cam.py`. |
| `docs/index.html` | Self-contained browser experience with all 6 effects, gesture tracking, synthesized Web Audio cues, Demo Subject mode, and mobile front/rear camera support. |

---

## Requirements

- **OS:** Windows 10 or Windows 11 (recommended for `OBS Virtual Camera`, `CAP_DSHOW`, and `winsound`; macOS/Linux supported in preview mode)
- **Python:** Python `3.10` – `3.12` with **Add Python to PATH** enabled
- **Hardware:** Connected webcam and good room lighting (improves clean-background segmentation)
- **Virtual Camera (Optional):** [OBS Studio](https://obsproject.com/) installed for `OBS Virtual Camera` output

### Core Python Dependencies

- `opencv-python>=4.9.0`
- `mediapipe>=0.10.14`
- `numpy>=1.26.0`
- `pyvirtualcam>=0.11.1`
- `customtkinter>=5.2.2`

---

## How to Run

### Option 1: One-Click Launcher (Windows)

1. Install **Python 3.10–3.12** from [python.org](https://www.python.org/downloads/) (check **Add Python to PATH**).
2. Double-click **`run_windows.bat`**.
3. Wait for it to create `.venv`, install `requirements.txt`, download the MediaPipe models, and open the **VanishCam** launcher.

### Option 2: Manual Setup via PowerShell

    git clone https://github.com/wani-amaan/Vanish-CAM.git
    cd Vanish-CAM
    python -m venv .venv
    .\.venv\Scripts\Activate.ps1
    pip install -r requirements.txt
    python setup_models.py
    python vanish_cam.py

If PowerShell blocks activation scripts, run `.\.venv\Scripts\python.exe vanish_cam.py` directly or use Command Prompt (`cmd.exe`):

    python -m venv .venv
    .venv\Scripts\activate.bat
    pip install -r requirements.txt
    python setup_models.py
    python vanish_cam.py

### Using VanishCam Step-by-Step

1. **Select an Effect** — Choose one of the 6 effect cards (or press keys `1`–`6`).
2. **Adjust Options (Optional)** — Click **Options** to pick your webcam index, resolution (`640x480`, `1280x720`, `1920x1080`), frame rate (`30` / `60 fps`), virtual camera output, gesture triggers, or sound cues.
3. **Start & Step Out of Frame** — Click **Start VanishCam**. Step completely out of the camera view during the 3-second countdown so VanishCam captures a clean empty-room background.
4. **Trigger Effects** — Step back in and perform the selected hand gesture (or press `Space`) to vanish and reappear.

---

## OBS Virtual Camera Setup (Zoom / Meet / Discord / Teams)

1. Install [OBS Studio](https://obsproject.com/).
2. Open OBS Studio **once**, click **Start Virtual Camera**, then **Stop Virtual Camera**, and close OBS (this registers the `OBS Virtual Camera` device with Windows).
3. Launch VanishCam with **Virtual Camera Output** set to **Auto (OBS)**.
4. In Zoom, Google Meet, Discord, or Microsoft Teams, choose **OBS Virtual Camera** as your video input.

*Note: You do not need to keep OBS Studio open while running VanishCam.*

---

## Effects & Gesture Reference

| Key | Mode | Gesture Trigger | How It Works |
| --- | --- | --- | --- |
| `1` | **Normal Vanish** | Peace / `V` sign (index & middle up) | Smooth S-curve alpha crossfade evenly dissolves your silhouette into the captured room; repeat to return. |
| `2` | **Particles** | Open palm (all 5 fingers spread) | Stippled pixel noise erodes your body while up to 1,500 body-colored `1–2 px` motes drift upward. |
| `3` | **Goku Teleport** | Two fingers near forehead / temple | Instantly cuts to the room while compressing your silhouette into a horizontal warp streak with a subtle shockwave ring. |
| `4` | **Thanos Snap** | Snap / pinch (thumb + middle tip together, ring & pinky curled) | Right-to-left diagonal spatial erosion peels off 1,400 wind-blown charcoal and warm amber ash motes along the moving edge. |
| `5` | **Glitch Out** | Rock / horns sign (index & pinky up, middle & ring curled) | Cuts to the room and tears a silhouette snapshot into 14 horizontal bands with sideways jitter, RGB channel split, and staggered block dropout. |
| `6` | **Beam Up** | Point up (index straight up above wrist, other fingers curled) | A translucent horizontal scan bar sweeps top-to-bottom (`0.68s`), erasing your silhouette slice by slice (and reverses bottom-to-top to reappear). |

---

## Controls & Command-Line Options

### Keyboard Shortcuts

- **Launcher Window:** `1`–`6` select effect, `Enter` starts VanishCam.
- **Live Preview Window:**
  - `1` – `6` : Switch active effect mode on the fly
  - `Space` : Manually trigger vanish / reappear
  - `R` : Recapture clean background (step out of frame)
  - `F` : Toggle fullscreen preview
  - `Q` or `Esc` : Quit

### CLI Flags

Skip the launcher or override defaults directly from the terminal:

    python vanish_cam.py --mode 4 --width 1280 --height 720 --fps 30 --vcam auto --no-gui

- `--mode {1..6}` — Starting effect mode (default: `1`)
- `--camera INT` — Webcam index (default: `0`)
- `--width INT` / `--height INT` — Capture resolution (default: `640x480`)
- `--fps INT` — Target frame rate (default: `30`)
- `--vcam {auto,obs,unitycapture,off}` — Virtual camera target (default: `auto`)
- `--no-gestures` — Disable automatic hand/face gesture triggering
- `--no-sound` — Mute local WAV sound cues
- `--no-gui` — Skip the desktop launcher and start capture immediately

---

## Privacy & Security

- **On-device processing:** Camera frames are never uploaded, recorded, or sent to any server in either the browser demo or the Windows desktop app.
- **Minimal browser permissions:** Requests video only (`audio: false`), stores only your Light/Dark theme preference (`vc-theme`) in `localStorage`, and uses zero analytics or tracking cookies.
- **External assets (browser demo):** Downloads Google Fonts, the MediaPipe Tasks WebAssembly runtime (`cdn.jsdelivr.net`), and MediaPipe `.tflite`/`.task` model files (`storage.googleapis.com`). None of those services receive your camera feed.

---

## Troubleshooting

- **Camera shows Disconnected / fails to open:** Close other apps using your webcam (Zoom, Discord, browser tabs, OBS) and restart VanishCam, or select a different device index under **Options**.
- **Video looks soft or pixelated:** Default capture is `640x480`. Open **Options** and switch **Resolution** to `1280x720` or `1920x1080`, and ensure good front lighting.
- **Ghosting or background artifacts:** Press `R` while standing completely out of frame to recapture a clean room plate, and avoid moving curtains or flickering lights behind you.
- **Phone camera moves during effect:** Prop your phone on a desk or stand so the captured empty-room background stays aligned.
- **`OBS Virtual Camera` not found:** Open OBS Studio once, toggle **Start Virtual Camera** on and off, close OBS, and relaunch VanishCam.
