# VanishCam — Local Webcam Vanish Effects (Windows + OBS Virtual Camera)

All computer vision, background segmentation, gesture tracking, sound effects, and virtual camera streaming run **100% locally** on your machine. The preview window and virtual camera output contain **zero overlaid menus or text**.

## Windows Quick Start

1. **Install Python 3.10–3.12** from [python.org](https://www.python.org/downloads/) (check **"Add Python to PATH"**).
2. **Install OBS Studio** (for Virtual Camera support) from [obsproject.com](https://obsproject.com/).
   - *First-time OBS driver tip*: Open OBS Studio once, click **Start Virtual Camera** then **Stop Virtual Camera**, and close OBS so Windows registers the `OBS Virtual Camera` device. You do not need to keep OBS open while running VanishCam.
3. Double-click **`run_windows.bat`** (or run the commands below in Command Prompt):

       python -m venv .venv
       .venv\Scripts\activate
       pip install -r requirements.txt
       python setup_models.py
       python vanish_cam.py

4. Select **OBS Virtual Camera** inside Zoom, Discord, Google Meet, Microsoft Teams, or OBS Studio.

## Six Vanish Modes & Gestures

| Key | Mode | Hand Gesture | How It Works |
| --- | --- | --- | --- |
| `1` | Normal Vanish | Peace / `V` sign | Smooth S-curve crossfade dissolves your silhouette evenly into your room; repeat to return. |
| `2` | Particles | Open palm | Stippled pixel breakup scatters your silhouette into 1,500 fine drifting motes. |
| `3` | Goku Teleport | Two fingers to forehead | Compresses your silhouette into a horizontal warp streak with a brief shockwave ring. |
| `4` | Thanos Snap | Snap / pinch | Erosion sweeps right-to-left across your silhouette, peeling off wind-blown ash along the edge. |
| `5` | Glitch Out | Rock / horns sign | Horizontal bands tear sideways with RGB offset and staggered block dropout. |
| `6` | Beam Up | Point up | Top-to-bottom horizontal scan bar erases your silhouette slice by slice. |

## Preview Window Shortcuts

- `1` – `6` : Switch active vanish mode
- `Space` : Manually toggle vanish / reappear
- `R` : Recapture clean background (step out for 2.5 seconds)
- `F` : Toggle fullscreen preview
- `Q` or `Esc` : Quit

## Files

- `vanish_cam.py` — Start screen launcher, MediaPipe Tasks segmentation & gesture recognition, clean preview window, and automatic OBS Virtual Camera / Unity Capture output.
- `sound_fx.py` — Procedural local WAV sound synthesizer and non-blocking Windows `winsound` playback.
- `run3.py` — Standalone Face & Hand tracking demo (`python run3.py`).
- `setup_models.py` — Downloads official MediaPipe `.tflite` and `.task` models into `models/`.
