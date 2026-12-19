"""VanishCam — Local webcam disappearance effects & OBS Virtual Camera output."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import math
import platform
import random
import sys
import threading
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
import numpy as np

from setup_models import ensure_models
from sound_fx import SoundFX

try:
    import pyvirtualcam
except ImportError:
    pyvirtualcam = None

MODE_NAMES = {
    1: "Normal Vanish",
    2: "Particles",
    3: "Goku Teleport",
    4: "Thanos Snap",
    5: "Glitch Out",
    6: "Beam Up",
}

MODE_GESTURES = {
    1: "Peace / V sign",
    2: "Open palm",
    3: "Two fingers to forehead",
    4: "Snap / pinch",
    5: "Rock / horns sign",
    6: "Point up",
}

GESTURE_DETECTED_LABELS = {
    1: "Peace sign detected",
    2: "Open palm detected",
    3: "Two-finger gesture detected",
    4: "Snap / pinch detected",
    5: "Rock sign detected",
    6: "Point-up gesture detected",
}

MODE_SHORT_LABELS = {
    1: "Normal",
    2: "Particles",
    3: "Goku",
    4: "Snap",
    5: "Glitch",
    6: "Beam",
}


MODE_META = [
    (
        1,
        "Normal Vanish",
        "Peace / V sign",
        "Smooth alpha crossfade dissolves your silhouette evenly into the room.",
        "◌",
    ),
    (
        2,
        "Particles",
        "Open palm",
        "Stippled pixel breakup scatters your body into drifting motes.",
        "✦",
    ),
    (
        3,
        "Goku Teleport",
        "Two fingers to forehead",
        "Compresses silhouette into a warp streak with a shockwave ring.",
        "◎",
    ),
    (
        4,
        "Thanos Snap",
        "Snap / pinch",
        "Erosion sweeps right-to-left across your body, crumbling into ash.",
        "◈",
    ),
    (
        5,
        "Glitch Out",
        "Rock / horns sign",
        "Horizontal bands tear sideways with RGB split and block dropout.",
        "▤",
    ),
    (
        6,
        "Beam Up",
        "Point up",
        "Top-to-bottom scan beam erases your silhouette slice by slice.",
        "⇕",
    ),
]


@dataclass
class LaunchConfig:
    mode: int = 1
    camera_index: int = 0
    width: int = 640
    height: int = 480
    fps: int = 30
    vcam_mode: str = "auto"  # auto | obs | unitycapture | off
    gestures_enabled: bool = True
    sound_enabled: bool = True
    precaptured_bg: np.ndarray | None = None


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    color: tuple[int, int, int]
    size: int
    age: float
    lifetime: float


class ParticleDissolveEffect:
    """Samples foreground person pixels and scatters them as fine drifting motes."""

    def __init__(self, sound_fx: SoundFX | None = None) -> None:
        self.sound_fx = sound_fx
        self.particles: list[Particle] = []
        self.rng = random.Random()

    def trigger(self, frame_bgr: np.ndarray, mask: np.ndarray, vanishing: bool) -> None:
        if self.sound_fx is not None:
            self.sound_fx.play("particles")
        self.particles.clear()
        if not vanishing:
            return

        ys, xs = np.where(mask > 0.5)
        if len(xs) == 0:
            return

        count = min(1500, len(xs))
        indices = np.random.choice(len(xs), size=count, replace=False)
        for idx in indices:
            x = int(xs[idx])
            y = int(ys[idx])
            b, g, r = frame_bgr[y, x]
            angle = self.rng.uniform(-math.pi * 0.88, -math.pi * 0.12)
            speed = self.rng.uniform(40.0, 190.0)
            self.particles.append(
                Particle(
                    x=float(x),
                    y=float(y),
                    vx=math.cos(angle) * speed + self.rng.uniform(-45.0, 45.0),
                    vy=math.sin(angle) * speed,
                    color=(int(b), int(g), int(r)),
                    size=self.rng.choice([1, 2, 2]),
                    age=0.0,
                    lifetime=self.rng.uniform(0.65, 1.35),
                )
            )

    def reset(self) -> None:
        self.particles.clear()

    def update_and_render(self, frame_bgr: np.ndarray, dt: float) -> np.ndarray:
        if not self.particles:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        out = frame_bgr.copy()
        alive: list[Particle] = []
        for p in self.particles:
            p.age += dt
            if p.age >= p.lifetime:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx *= 0.96
            p.vy -= 22.0 * dt
            ix, iy = int(p.x), int(p.y)
            if 0 <= ix < w and 0 <= iy < h:
                fade = 1.0 - (p.age / p.lifetime)
                r = 2 if (p.size > 1 and fade > 0.45) else 1
                cv2.circle(out, (ix, iy), r, p.color, -1)
            alive.append(p)
        self.particles = alive
        return out


class GokuTeleportEffect:
    """Horizontal compression warp into a brief vertical streak with a subtle shockwave."""

    def __init__(self, sound_fx: SoundFX | None = None) -> None:
        self.sound_fx = sound_fx
        self.active = False
        self.age = 0.0
        self.duration = 0.36
        self.cx = 0
        self.cy = 0
        self.vanishing = True
        self.afterimage: np.ndarray | None = None
        self.afterimage_mask: np.ndarray | None = None

    def trigger(
        self,
        frame_bgr: np.ndarray,
        mask: np.ndarray,
        cx: int,
        cy: int,
        vanishing: bool,
    ) -> None:
        if self.sound_fx is not None:
            self.sound_fx.play("goku_teleport")
        self.active = True
        self.age = 0.0
        self.cx = cx
        self.cy = cy
        self.vanishing = vanishing
        if vanishing:
            self.afterimage = frame_bgr.copy()
            self.afterimage_mask = mask.copy()
        else:
            self.afterimage = None
            self.afterimage_mask = None

    def reset(self) -> None:
        self.active = False
        self.afterimage = None
        self.afterimage_mask = None

    def update_and_render(self, frame_bgr: np.ndarray, dt: float) -> np.ndarray:
        if not self.active:
            return frame_bgr
        self.age += dt
        if self.age >= self.duration:
            self.reset()
            return frame_bgr

        t = self.age / self.duration
        h, w = frame_bgr.shape[:2]
        out_u8 = frame_bgr.copy()

        if self.afterimage is not None and self.afterimage_mask is not None and t < 0.55:
            lt = t / 0.55
            scale_x = max(0.03, 1.0 - (lt ** 0.7) * 0.97)
            scale_y = 1.0 + lt * 0.65
            mat = cv2.getRotationMatrix2D((self.cx, self.cy), 0, 1.0)
            mat[0, 0] = scale_x
            mat[0, 2] = self.cx * (1.0 - scale_x)
            mat[1, 1] = scale_y
            mat[1, 2] = self.cy * (1.0 - scale_y)
            warped_img = cv2.warpAffine(self.afterimage, mat, (w, h))
            warped_mask = cv2.warpAffine(self.afterimage_mask, mat, (w, h))
            a_u16 = (np.clip(warped_mask * (1.0 - lt * 0.85), 0.0, 1.0) * 256.0).astype(np.uint16)[:, :, None]
            inv_u16 = 256 - a_u16
            out_u8 = ((warped_img.astype(np.uint16) * a_u16 + out_u8.astype(np.uint16) * inv_u16) >> 8).astype(np.uint8)

        overlay = out_u8.copy()
        max_r = int(min(w, h) * 0.34)
        ring_r = max(6, int(max_r * (t ** 0.55)))
        thickness = max(1, int(4 * (1.0 - t)))
        cv2.circle(overlay, (self.cx, self.cy), ring_r, (235, 240, 248), thickness)
        if 0.25 < t < 0.65:
            streak_alpha = 1.0 - abs(t - 0.45) / 0.2
            cv2.line(
                overlay,
                (self.cx, max(0, self.cy - int(h * 0.38))),
                (self.cx, min(h, self.cy + int(h * 0.38))),
                (248, 250, 255),
                max(1, int(3 * streak_alpha)),
            )
        blend = max(0.0, 1.0 - t) * 0.55
        return cv2.addWeighted(overlay, blend, out_u8, 1.0 - blend, 0)


class ThanosSnapEffect:
    """Right-to-left directional erosion shedding fine charcoal ash along the active edge."""

    def __init__(self, sound_fx: SoundFX | None = None) -> None:
        self.sound_fx = sound_fx
        self.particles: list[Particle] = []
        self.rng = random.Random()

    def trigger(self, frame_bgr: np.ndarray, mask: np.ndarray, vanishing: bool) -> None:
        if self.sound_fx is not None:
            self.sound_fx.play("snap")
        self.particles.clear()
        if not vanishing:
            return

        ys, xs = np.where(mask > 0.5)
        if len(xs) == 0:
            return

        min_x = int(np.min(xs))
        max_x = max(min_x + 1, int(np.max(xs)))
        span_x = float(max_x - min_x)

        count = min(1400, len(xs))
        indices = np.random.choice(len(xs), size=count, replace=False)
        for idx in indices:
            x = int(xs[idx])
            y = int(ys[idx])
            right_progress = (max_x - x) / span_x
            delay = right_progress * 0.62 + self.rng.uniform(0.0, 0.08)
            if self.rng.random() < 0.12:
                color = (42, self.rng.randint(95, 138), 210)
            else:
                b, g, r = frame_bgr[y, x]
                luma = int(0.114 * b + 0.587 * g + 0.299 * r)
                ash = max(34, min(110, int(luma * 0.48) + self.rng.randint(-12, 12)))
                color = (ash, ash, ash + 3)
            self.particles.append(
                Particle(
                    x=float(x),
                    y=float(y),
                    vx=self.rng.uniform(55.0, 185.0),
                    vy=self.rng.uniform(-75.0, 12.0),
                    color=color,
                    size=self.rng.choice([1, 1, 2]),
                    age=-delay,
                    lifetime=self.rng.uniform(0.55, 1.05),
                )
            )

    def reset(self) -> None:
        self.particles.clear()

    def update_and_render(self, frame_bgr: np.ndarray, dt: float) -> np.ndarray:
        if not self.particles:
            return frame_bgr
        h, w = frame_bgr.shape[:2]
        out = frame_bgr.copy()
        alive: list[Particle] = []
        for p in self.particles:
            p.age += dt
            if p.age < 0:
                alive.append(p)
                continue
            if p.age >= p.lifetime:
                continue
            p.x += p.vx * dt
            p.y += p.vy * dt
            p.vx += 32.0 * dt
            p.vy -= 20.0 * dt
            ix, iy = int(p.x), int(p.y)
            if 0 <= ix < w and 0 <= iy < h:
                fade = 1.0 - (p.age / p.lifetime)
                r = 2 if (p.size > 1 and fade > 0.5) else 1
                cv2.circle(out, (ix, iy), r, p.color, -1)
            alive.append(p)
        self.particles = alive
        return out


class GlitchOutEffect:
    """Horizontal band tearing, subtle RGB offset, and staggered block signal dropout."""

    def __init__(self, sound_fx: SoundFX | None = None) -> None:
        self.sound_fx = sound_fx
        self.active = False
        self.age = 0.0
        self.duration = 0.48
        self.afterimage: np.ndarray | None = None
        self.afterimage_mask: np.ndarray | None = None
        self.band_order: list[int] = []
        self.rng = random.Random()

    def trigger(self, frame_bgr: np.ndarray, mask: np.ndarray, vanishing: bool) -> None:
        if self.sound_fx is not None:
            self.sound_fx.play("glitch")
        self.active = True
        self.age = 0.0
        self.band_order = list(range(14))
        self.rng.shuffle(self.band_order)
        if vanishing:
            self.afterimage = frame_bgr.copy()
            self.afterimage_mask = mask.copy()
        else:
            self.afterimage = None
            self.afterimage_mask = None

    def reset(self) -> None:
        self.active = False
        self.afterimage = None
        self.afterimage_mask = None

    def update_and_render(self, frame_bgr: np.ndarray, dt: float) -> np.ndarray:
        if not self.active:
            return frame_bgr
        self.age += dt
        if self.age >= self.duration:
            self.reset()
            return frame_bgr

        t = self.age / self.duration
        h, w = frame_bgr.shape[:2]
        out = frame_bgr.copy()

        if self.afterimage is not None and self.afterimage_mask is not None and t < 0.85:
            src = self.afterimage.copy()
            msk = self.afterimage_mask.copy()
            num_bands = 14
            bh = max(1, h // num_bands)
            drop_cutoff = int((t / 0.85) * num_bands)
            for idx, b_id in enumerate(self.band_order):
                y0 = b_id * bh
                y1 = h if b_id == num_bands - 1 else min(h, y0 + bh)
                if idx < drop_cutoff:
                    msk[y0:y1] = 0.0
                elif self.rng.random() < 0.55:
                    shift = self.rng.randint(-38, 38)
                    src[y0:y1] = np.roll(src[y0:y1], shift, axis=1)
                    msk[y0:y1] = np.roll(msk[y0:y1], shift, axis=1)

            split = int(6 + 16 * t)
            src[:, :, 2] = np.roll(src[:, :, 2], split, axis=1)
            src[:, :, 0] = np.roll(src[:, :, 0], -split, axis=1)

            a_u16 = (np.clip(msk, 0.0, 1.0) * 256.0).astype(np.uint16)[:, :, None]
            inv_u16 = 256 - a_u16
            out = ((src.astype(np.uint16) * a_u16 + out.astype(np.uint16) * inv_u16) >> 8).astype(np.uint8)

        for _ in range(3):
            ly = self.rng.randint(0, max(0, h - 2))
            cv2.rectangle(out, (0, ly), (w, min(h, ly + 2)), (225, 232, 240), -1)

        return out


class BeamUpEffect:
    """Restrained horizontal scan bar tracking the top-to-bottom silhouette erase plane."""

    def __init__(self, sound_fx: SoundFX | None = None) -> None:
        self.sound_fx = sound_fx
        self.active = False
        self.age = 0.0
        self.duration = 0.68
        self.cx = 0
        self.beam_w = 180
        self.vanishing = True

    def trigger(self, cx: int, pw: int, vanishing: bool) -> None:
        if self.sound_fx is not None:
            self.sound_fx.play("beam")
        self.active = True
        self.age = 0.0
        self.cx = cx
        self.beam_w = max(130, min(320, int(pw * 1.15)))
        self.vanishing = vanishing

    def reset(self) -> None:
        self.active = False

    def progress(self) -> float:
        return min(1.0, self.age / self.duration)

    def update_and_render(self, frame_bgr: np.ndarray, dt: float) -> np.ndarray:
        if not self.active:
            return frame_bgr
        self.age += dt
        if self.age >= self.duration:
            self.reset()
            return frame_bgr

        t = self.age / self.duration
        h, w = frame_bgr.shape[:2]
        scan_t = t if self.vanishing else (1.0 - t)
        scan_y = int(scan_t * h)
        x1 = max(0, self.cx - self.beam_w // 2)
        x2 = min(w, self.cx + self.beam_w // 2)

        overlay = frame_bgr.copy()
        y_top = max(0, scan_y - 16)
        y_bot = min(h, scan_y + 16)
        if y_bot > y_top and x2 > x1:
            cv2.rectangle(overlay, (x1, y_top), (x2, y_bot), (245, 220, 175), -1)
        out = cv2.addWeighted(overlay, 0.24 * (1.0 - abs(t - 0.5) * 0.5), frame_bgr, 1.0 - 0.24 * (1.0 - abs(t - 0.5) * 0.5), 0)
        if 0 <= scan_y < h and x2 > x1:
            cv2.line(out, (x1, scan_y), (x2, scan_y), (255, 250, 240), 2)
        return out


class CameraStream:
    """Non-blocking threaded webcam reader so capture never stalls rendering."""

    def __init__(self, index: int, width: int, height: int, fps: int) -> None:
        backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, backend)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(index)

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.opened = self.cap.isOpened()
        self.lock = threading.Lock()
        self.frame: np.ndarray | None = None
        self.frame_seq = 0
        self.running = False
        self.thread: threading.Thread | None = None

        if self.opened:
            ok, first = self.cap.read()
            if ok:
                self.frame = first
                self.frame_seq = 1
            self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or width
            self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or height
        else:
            self.width = width
            self.height = height

    def start(self) -> None:
        if not self.opened or self.running:
            return
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self) -> None:
        while self.running and self.cap.isOpened():
            ok, frm = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frm
                    self.frame_seq += 1
            else:
                time.sleep(0.005)

    def read_latest(self) -> tuple[bool, np.ndarray | None, int]:
        with self.lock:
            if self.frame is None:
                return False, None, self.frame_seq
            return True, self.frame.copy(), self.frame_seq

    def stop(self) -> None:
        self.running = False
        if self.thread is not None:
            self.thread.join(timeout=1.0)
        if self.cap.isOpened():
            self.cap.release()


def scan_cameras(max_check: int = 3) -> tuple[list[tuple[int, str]], bool]:
    found: list[tuple[int, str]] = []
    backend = cv2.CAP_DSHOW if platform.system() == "Windows" else cv2.CAP_ANY
    for idx in range(max_check):
        cap = cv2.VideoCapture(idx, backend)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                found.append((idx, f"Camera {idx}"))
            cap.release()
    if found:
        return found, True
    return [(0, "Camera 0 (Unavailable)")], False


def open_virtual_camera(width: int, height: int, fps: int, mode: str):
    if mode == "off" or pyvirtualcam is None:
        if pyvirtualcam is None and mode != "off":
            print("[VanishCam] pyvirtualcam not installed; running preview-only.")
        return None

    backends = ["obs", "unitycapture", None] if mode == "auto" else [mode]
    for backend in backends:
        try:
            kwargs = {
                "width": width,
                "height": height,
                "fps": fps,
                "fmt": pyvirtualcam.PixelFormat.BGR,
            }
            if backend is not None:
                kwargs["backend"] = backend
            cam = pyvirtualcam.Camera(**kwargs)
            print(f"[VanishCam] Virtual Camera active: {cam.device} (backend={cam.backend})")
            return cam
        except Exception:
            continue

    print(
        "[VanishCam] No virtual camera driver found (OBS Virtual Camera or Unity Capture). "
        "Continuing with clean preview window only."
    )
    return None


UI_TOKENS = {
    "bg": "#F7F8FA",
    "card": "#FFFFFF",
    "card_hover": "#F8FAFC",
    "subtle": "#F1F5F9",
    "accent": "#1677D2",
    "accent_hover": "#1263B0",
    "selected_bg": "#EFF6FF",
    "selected_border": "#93C5FD",
    "text_primary": "#172033",
    "text_secondary": "#64748B",
    "border": "#E5E7EB",
    "border_hover": "#CBD5E1",
    "success": "#16A34A",
    "warning": "#D97706",
    "error": "#DC2626",
    "font": "Segoe UI",
}


def show_start_screen(initial: LaunchConfig) -> LaunchConfig | None:
    """Fluent & Linear-inspired Windows launcher with modular layout and live status."""
    try:
        import customtkinter as ctk
    except ImportError:
        print("[VanishCam] customtkinter not installed; launching with defaults.")
        return initial

    ctk.set_appearance_mode("light")

    cameras, camera_connected = scan_cameras()
    result: dict[str, LaunchConfig | None] = {"cfg": None}

    app = ctk.CTk()
    app.title("VanishCam")
    app.geometry("780x668")
    app.minsize(480, 560)
    app.resizable(True, True)
    app.configure(fg_color=UI_TOKENS["bg"])

    selected_mode = ctk.IntVar(value=initial.mode)
    hovered_mode: dict[str, int | None] = {"id": None}

    root_pad = ctk.CTkFrame(app, fg_color="transparent")
    root_pad.pack(fill="both", expand=True, padx=24, pady=(18, 16))

    # ApplicationHeader
    header_wrap = ctk.CTkFrame(root_pad, fg_color="transparent")
    header_wrap.pack(fill="x")

    header_row = ctk.CTkFrame(header_wrap, fg_color="transparent")
    header_row.pack(fill="x", pady=(0, 10))

    brand_group = ctk.CTkFrame(header_row, fg_color="transparent")
    brand_group.pack(side="left")

    mark = ctk.CTkFrame(
        brand_group,
        width=32,
        height=32,
        corner_radius=8,
        fg_color=UI_TOKENS["accent"],
    )
    mark.pack(side="left", padx=(0, 10))
    mark.pack_propagate(False)
    ctk.CTkLabel(
        mark,
        text="VC",
        height=20,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12, weight="bold"),
        text_color="#FFFFFF",
    ).pack(expand=True)

    title_stack = ctk.CTkFrame(brand_group, fg_color="transparent")
    title_stack.pack(side="left")
    ctk.CTkLabel(
        title_stack,
        text="VanishCam",
        height=24,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=21, weight="bold"),
        text_color=UI_TOKENS["text_primary"],
        anchor="w",
    ).pack(anchor="w")
    ctk.CTkLabel(
        title_stack,
        text="Real-time camera effects",
        height=16,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12),
        text_color=UI_TOKENS["text_secondary"],
        anchor="w",
    ).pack(anchor="w")

    shortcut_pill = ctk.CTkFrame(
        header_row,
        fg_color=UI_TOKENS["card"],
        border_color=UI_TOKENS["border"],
        border_width=1,
        corner_radius=6,
    )
    shortcut_pill.pack(side="right", pady=2)
    ctk.CTkLabel(
        shortcut_pill,
        text="Shortcuts: Keys 1-6",
        height=18,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=11),
        text_color=UI_TOKENS["text_secondary"],
    ).pack(padx=10, pady=4)

    ctk.CTkFrame(header_wrap, height=1, fg_color=UI_TOKENS["border"]).pack(fill="x", pady=(0, 12))

    # Scroll-safe workspace
    workspace = ctk.CTkScrollableFrame(
        root_pad,
        fg_color="transparent",
        scrollbar_button_color="#CBD5E1",
        scrollbar_button_hover_color="#94A3B8",
    )
    workspace.pack(fill="both", expand=True, pady=(0, 12))

    # WorkflowSteps
    steps_panel = ctk.CTkFrame(
        workspace,
        fg_color=UI_TOKENS["card"],
        border_color=UI_TOKENS["border"],
        border_width=1,
        corner_radius=8,
    )
    steps_panel.pack(fill="x", pady=(0, 14))
    steps_panel.columnconfigure((0, 1, 2), weight=1, uniform="workflow")

    workflow_items = [
        ("01", "Select Effect", "Choose the disappearance effect."),
        ("02", "Start Camera", "Start the app and step out of frame when prompted."),
        ("03", "Perform Gesture", "Show the matching hand gesture to trigger."),
    ]
    step_desc_labels: list[ctk.CTkLabel] = []

    for s_idx, (num, s_title, s_desc) in enumerate(workflow_items):
        cell = ctk.CTkFrame(steps_panel, fg_color="transparent")
        cell.grid(row=0, column=s_idx, sticky="nsew", padx=(12 if s_idx == 0 else 8, 12 if s_idx == 2 else 8), pady=10)

        top = ctk.CTkFrame(cell, fg_color="transparent")
        top.pack(fill="x")

        num_tag = ctk.CTkFrame(top, width=22, height=18, corner_radius=4, fg_color=UI_TOKENS["selected_bg"])
        num_tag.pack(side="left", padx=(0, 6))
        num_tag.pack_propagate(False)
        ctk.CTkLabel(
            num_tag,
            text=num,
            height=14,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=10, weight="bold"),
            text_color=UI_TOKENS["accent"],
        ).pack(expand=True)

        ctk.CTkLabel(
            top,
            text=s_title,
            height=18,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=12, weight="bold"),
            text_color=UI_TOKENS["text_primary"],
            anchor="w",
        ).pack(side="left")

        desc_lbl = ctk.CTkLabel(
            cell,
            text=s_desc,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=11),
            text_color=UI_TOKENS["text_secondary"],
            justify="left",
            wraplength=200,
            anchor="w",
        )
        desc_lbl.pack(fill="x", pady=(4, 0))
        step_desc_labels.append(desc_lbl)

    # EffectGrid & EffectCards
    grid_hdr = ctk.CTkFrame(workspace, fg_color="transparent")
    grid_hdr.pack(fill="x", pady=(0, 8))
    ctk.CTkLabel(
        grid_hdr,
        text="Effects",
        height=20,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=14, weight="bold"),
        text_color=UI_TOKENS["text_primary"],
        anchor="w",
    ).pack(side="left")
    ctk.CTkLabel(
        grid_hdr,
        text="Single active mode · switch anytime with keys 1-6",
        height=18,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=11),
        text_color=UI_TOKENS["text_secondary"],
        anchor="e",
    ).pack(side="right")

    effect_grid = ctk.CTkFrame(workspace, fg_color="transparent")
    effect_grid.pack(fill="x")

    title_font = ctk.CTkFont(family=UI_TOKENS["font"], size=15, weight="bold")
    desc_font = ctk.CTkFont(family=UI_TOKENS["font"], size=12)
    gesture_font = ctk.CTkFont(family=UI_TOKENS["font"], size=11)

    card_refs: dict[int, dict[str, object]] = {}

    def apply_card_visuals(m_id: int) -> None:
        refs = card_refs[m_id]
        is_selected = selected_mode.get() == m_id
        is_hovered = hovered_mode["id"] == m_id

        card: ctk.CTkFrame = refs["card"]  # type: ignore[assignment]
        icon_box: ctk.CTkFrame = refs["icon_box"]  # type: ignore[assignment]
        icon_lbl: ctk.CTkLabel = refs["icon_lbl"]  # type: ignore[assignment]
        num_lbl: ctk.CTkLabel = refs["num_lbl"]  # type: ignore[assignment]
        state_lbl: ctk.CTkLabel = refs["state_lbl"]  # type: ignore[assignment]
        title_lbl: ctk.CTkLabel = refs["title_lbl"]  # type: ignore[assignment]
        desc_lbl: ctk.CTkLabel = refs["desc_lbl"]  # type: ignore[assignment]
        g_badge: ctk.CTkFrame = refs["g_badge"]  # type: ignore[assignment]
        g_lbl: ctk.CTkLabel = refs["g_lbl"]  # type: ignore[assignment]

        if is_selected:
            card.configure(
                fg_color=UI_TOKENS["selected_bg"],
                border_color=UI_TOKENS["selected_border"],
                border_width=2,
            )
            icon_box.configure(fg_color=UI_TOKENS["accent"])
            icon_lbl.configure(text_color="#FFFFFF")
            num_lbl.configure(text_color=UI_TOKENS["accent"])
            state_lbl.configure(text="Selected", text_color=UI_TOKENS["accent"])
            title_lbl.configure(text_color=UI_TOKENS["text_primary"])
            desc_lbl.configure(text_color="#334155")
            g_badge.configure(fg_color="#DBEAFE", border_color=UI_TOKENS["selected_border"])
            g_lbl.configure(text_color=UI_TOKENS["accent"])
        elif is_hovered:
            card.configure(
                fg_color=UI_TOKENS["card_hover"],
                border_color=UI_TOKENS["border_hover"],
                border_width=1,
            )
            icon_box.configure(fg_color=UI_TOKENS["subtle"])
            icon_lbl.configure(text_color=UI_TOKENS["text_primary"])
            num_lbl.configure(text_color=UI_TOKENS["text_secondary"])
            state_lbl.configure(text="", text_color=UI_TOKENS["text_secondary"])
            title_lbl.configure(text_color=UI_TOKENS["text_primary"])
            desc_lbl.configure(text_color=UI_TOKENS["text_secondary"])
            g_badge.configure(fg_color=UI_TOKENS["subtle"], border_color=UI_TOKENS["border"])
            g_lbl.configure(text_color="#334155")
        else:
            card.configure(
                fg_color=UI_TOKENS["card"],
                border_color=UI_TOKENS["border"],
                border_width=1,
            )
            icon_box.configure(fg_color=UI_TOKENS["subtle"])
            icon_lbl.configure(text_color="#475569")
            num_lbl.configure(text_color=UI_TOKENS["text_secondary"])
            state_lbl.configure(text="", text_color=UI_TOKENS["text_secondary"])
            title_lbl.configure(text_color=UI_TOKENS["text_primary"])
            desc_lbl.configure(text_color=UI_TOKENS["text_secondary"])
            g_badge.configure(fg_color=UI_TOKENS["card_hover"], border_color=UI_TOKENS["border"])
            g_lbl.configure(text_color="#475569")

    def select_mode(m_id: int) -> None:
        selected_mode.set(m_id)
        for cid in card_refs:
            apply_card_visuals(cid)

    def bind_card_hover(widget, m_id: int, card_frame: ctk.CTkFrame) -> None:
        def on_enter(_e) -> None:
            if hovered_mode["id"] != m_id:
                hovered_mode["id"] = m_id
                apply_card_visuals(m_id)

        def on_leave(_e) -> None:
            def check_pointer() -> None:
                try:
                    px, py = app.winfo_pointerxy()
                    wx = card_frame.winfo_rootx()
                    wy = card_frame.winfo_rooty()
                    inside = (wx <= px <= wx + card_frame.winfo_width()) and (
                        wy <= py <= wy + card_frame.winfo_height()
                    )
                    if not inside and hovered_mode["id"] == m_id:
                        hovered_mode["id"] = None
                        apply_card_visuals(m_id)
                except Exception:
                    pass

            app.after(18, check_pointer)

        widget.bind("<Enter>", on_enter)
        widget.bind("<Leave>", on_leave)

    for m_id, name, gesture, desc, glyph in MODE_META:
        card = ctk.CTkFrame(
            effect_grid,
            fg_color=UI_TOKENS["card"],
            border_color=UI_TOKENS["border"],
            border_width=1,
            corner_radius=8,
            cursor="hand2",
        )

        inner = ctk.CTkFrame(card, fg_color="transparent")
        inner.pack(fill="both", expand=True, padx=14, pady=12)

        top_row = ctk.CTkFrame(inner, fg_color="transparent")
        top_row.pack(fill="x")

        icon_box = ctk.CTkFrame(top_row, width=26, height=26, corner_radius=6, fg_color=UI_TOKENS["subtle"])
        icon_box.pack(side="left", padx=(0, 8))
        icon_box.pack_propagate(False)
        icon_lbl = ctk.CTkLabel(
            icon_box,
            text=glyph,
            height=18,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=13, weight="bold"),
            text_color="#475569",
        )
        icon_lbl.pack(expand=True)

        num_lbl = ctk.CTkLabel(
            top_row,
            text=f"0{m_id}",
            height=18,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=11, weight="bold"),
            text_color=UI_TOKENS["text_secondary"],
        )
        num_lbl.pack(side="left", padx=(0, 6))

        title_lbl = ctk.CTkLabel(
            top_row,
            text=name,
            height=20,
            font=title_font,
            text_color=UI_TOKENS["text_primary"],
            anchor="w",
        )
        title_lbl.pack(side="left")

        state_lbl = ctk.CTkLabel(
            top_row,
            text="",
            height=16,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=11, weight="bold"),
            text_color=UI_TOKENS["accent"],
            anchor="e",
        )
        state_lbl.pack(side="right")

        desc_lbl = ctk.CTkLabel(
            inner,
            text=desc,
            font=desc_font,
            text_color=UI_TOKENS["text_secondary"],
            justify="left",
            wraplength=310,
            anchor="w",
        )
        desc_lbl.pack(fill="x", pady=(8, 10))

        bottom_row = ctk.CTkFrame(inner, fg_color="transparent")
        bottom_row.pack(fill="x")

        g_badge = ctk.CTkFrame(
            bottom_row,
            fg_color=UI_TOKENS["card_hover"],
            border_color=UI_TOKENS["border"],
            border_width=1,
            corner_radius=5,
        )
        g_badge.pack(side="left")
        g_lbl = ctk.CTkLabel(
            g_badge,
            text=f"Gesture: {gesture}",
            height=18,
            font=gesture_font,
            text_color="#475569",
        )
        g_lbl.pack(padx=8, pady=2)

        card_refs[m_id] = {
            "card": card,
            "icon_box": icon_box,
            "icon_lbl": icon_lbl,
            "num_lbl": num_lbl,
            "state_lbl": state_lbl,
            "title_lbl": title_lbl,
            "desc_lbl": desc_lbl,
            "g_badge": g_badge,
            "g_lbl": g_lbl,
        }

        for w in (card, inner, top_row, icon_box, icon_lbl, num_lbl, title_lbl, state_lbl, desc_lbl, bottom_row, g_badge, g_lbl):
            w.bind("<Button-1>", lambda _e, mid=m_id: select_mode(mid))
            bind_card_hover(w, m_id, card)

    layout_state = {"cols": 2}

    def layout_effect_grid(cols: int, width_hint: int = 732) -> None:
        layout_state["cols"] = cols
        for m_id in card_refs:
            card_refs[m_id]["card"].grid_forget()  # type: ignore[attr-defined]

        effect_grid.columnconfigure(0, weight=1, uniform="cards")
        if cols == 2:
            effect_grid.columnconfigure(1, weight=1, uniform="cards")
            wrap_w = max(210, int((width_hint - 90) / 2))
        else:
            effect_grid.columnconfigure(1, weight=0, uniform="")
            wrap_w = max(260, width_hint - 70)

        for idx, (m_id, *_rest) in enumerate(MODE_META):
            r = idx // cols
            c = idx % cols
            padx = (0, 5) if (cols == 2 and c == 0) else ((5, 0) if (cols == 2 and c == 1) else (0, 0))
            card_refs[m_id]["card"].grid(row=r, column=c, sticky="nsew", padx=padx, pady=(0, 10))  # type: ignore[attr-defined]
            card_refs[m_id]["desc_lbl"].configure(wraplength=wrap_w)  # type: ignore[attr-defined]

        step_wrap = max(120, int((width_hint - 72) / 3))
        for dl in step_desc_labels:
            dl.configure(wraplength=step_wrap)

    layout_effect_grid(2, 732)
    select_mode(initial.mode)

    cam_labels = [f"{idx}: {name}" for idx, name in cameras]
    cam_var = ctk.StringVar(value=cam_labels[0])
    res_map = {
        "640x480": (640, 480),
        "1280x720": (1280, 720),
        "1920x1080": (1920, 1080),
    }
    res_var = ctk.StringVar(value=f"{initial.width}x{initial.height}")
    fps_var = ctk.StringVar(value=f"{initial.fps} fps")
    vcam_var = ctk.StringVar(value="Auto (OBS)" if initial.vcam_mode == "auto" else "Preview Only")
    gestures_var = ctk.BooleanVar(value=initial.gestures_enabled)
    sound_var = ctk.BooleanVar(value=initial.sound_enabled)

    # Collapsible Options Panel
    options_open = {"open": False}
    options_panel = ctk.CTkFrame(
        workspace,
        fg_color=UI_TOKENS["card"],
        border_color=UI_TOKENS["border"],
        border_width=1,
        corner_radius=8,
    )

    opt_hdr = ctk.CTkFrame(options_panel, fg_color="transparent")
    opt_hdr.pack(fill="x", padx=16, pady=(12, 8))
    ctk.CTkLabel(
        opt_hdr,
        text="Options",
        height=18,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=13, weight="bold"),
        text_color=UI_TOKENS["text_primary"],
        anchor="w",
    ).pack(side="left")
    ctk.CTkLabel(
        opt_hdr,
        text="Applies when you start VanishCam",
        height=16,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=11),
        text_color=UI_TOKENS["text_secondary"],
        anchor="e",
    ).pack(side="right")

    ctk.CTkFrame(options_panel, height=1, fg_color=UI_TOKENS["border"]).pack(fill="x", padx=16)

    opt_cols = ctk.CTkFrame(options_panel, fg_color="transparent")
    opt_cols.pack(fill="x", padx=16, pady=(12, 12))

    cam_group = ctk.CTkFrame(opt_cols, fg_color="transparent")
    perf_group = ctk.CTkFrame(opt_cols, fg_color="transparent")

    def build_section_overline(parent, title: str) -> None:
        ctk.CTkLabel(
            parent,
            text=title.upper(),
            height=14,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=10, weight="bold"),
            text_color=UI_TOKENS["text_secondary"],
            anchor="w",
        ).pack(fill="x", pady=(0, 8))

    def build_field_label(parent, text: str) -> None:
        ctk.CTkLabel(
            parent,
            text=text,
            height=16,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=11),
            text_color="#475569",
            anchor="w",
        ).pack(fill="x", pady=(0, 4))

    def build_segmented(parent, var: ctk.StringVar, values: list[str]) -> None:
        seg = ctk.CTkSegmentedButton(
            parent,
            values=values,
            variable=var,
            command=lambda _v: refresh_camera_status(),
            height=30,
            corner_radius=6,
            border_width=2,
            fg_color="#F1F5F9",
            selected_color="#FFFFFF",
            selected_hover_color="#FFFFFF",
            unselected_color="#F1F5F9",
            unselected_hover_color="#E2E8F0",
            text_color=UI_TOKENS["text_primary"],
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=11, weight="bold"),
        )
        seg.pack(fill="x", pady=(0, 10))

    build_section_overline(cam_group, "Camera")
    build_field_label(cam_group, "Webcam Device")
    cam_select_wrap = ctk.CTkFrame(
        cam_group,
        fg_color=UI_TOKENS["bg"],
        border_color="#CBD5E1",
        border_width=1,
        corner_radius=6,
        height=32,
    )
    cam_select_wrap.pack(fill="x", pady=(0, 10))
    cam_select_wrap.pack_propagate(False)
    ctk.CTkOptionMenu(
        cam_select_wrap,
        variable=cam_var,
        values=cam_labels,
        command=lambda _v: refresh_camera_status(),
        height=28,
        corner_radius=5,
        fg_color=UI_TOKENS["bg"],
        button_color=UI_TOKENS["bg"],
        button_hover_color="#E2E8F0",
        dropdown_fg_color=UI_TOKENS["card"],
        dropdown_hover_color=UI_TOKENS["selected_bg"],
        dropdown_text_color=UI_TOKENS["text_primary"],
        text_color=UI_TOKENS["text_primary"],
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12),
    ).pack(fill="both", expand=True, padx=2, pady=2)

    build_field_label(cam_group, "Virtual Camera Output")
    build_segmented(cam_group, vcam_var, ["Auto (OBS)", "Preview Only"])

    build_section_overline(perf_group, "Performance")
    build_field_label(perf_group, "Resolution")
    build_segmented(perf_group, res_var, list(res_map.keys()))
    build_field_label(perf_group, "Frame Rate")
    build_segmented(perf_group, fps_var, ["30 fps", "60 fps"])

    def layout_options_cols(cols: int) -> None:
        cam_group.grid_forget()
        perf_group.grid_forget()
        opt_cols.columnconfigure(0, weight=1, uniform="opts")
        if cols == 2:
            opt_cols.columnconfigure(1, weight=1, uniform="opts")
            cam_group.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
            perf_group.grid(row=0, column=1, sticky="nsew", padx=(12, 0))
        else:
            opt_cols.columnconfigure(1, weight=0, uniform="")
            cam_group.grid(row=0, column=0, sticky="ew", pady=(0, 6))
            perf_group.grid(row=1, column=0, sticky="ew")

    layout_options_cols(2)

    ctk.CTkFrame(options_panel, height=1, fg_color=UI_TOKENS["border"]).pack(fill="x", padx=16)

    toggles_row = ctk.CTkFrame(options_panel, fg_color="transparent")
    toggles_row.pack(fill="x", padx=16, pady=(10, 12))
    toggles_row.columnconfigure((0, 1), weight=1, uniform="toggles")

    det_col = ctk.CTkFrame(toggles_row, fg_color="transparent")
    det_col.grid(row=0, column=0, sticky="w", padx=(0, 12))
    ctk.CTkLabel(
        det_col,
        text="DETECTION",
        height=14,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=10, weight="bold"),
        text_color=UI_TOKENS["text_secondary"],
        anchor="w",
    ).pack(anchor="w", pady=(0, 6))
    ctk.CTkCheckBox(
        det_col,
        text="Hand & face gesture triggers",
        variable=gestures_var,
        checkbox_width=16,
        checkbox_height=16,
        corner_radius=4,
        border_width=1,
        fg_color=UI_TOKENS["accent"],
        hover_color=UI_TOKENS["accent_hover"],
        checkmark_color="#FFFFFF",
        border_color="#94A3B8",
        text_color=UI_TOKENS["text_primary"],
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12),
    ).pack(anchor="w")

    fx_col = ctk.CTkFrame(toggles_row, fg_color="transparent")
    fx_col.grid(row=0, column=1, sticky="w", padx=(12, 0))
    ctk.CTkLabel(
        fx_col,
        text="AUDIO",
        height=14,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=10, weight="bold"),
        text_color=UI_TOKENS["text_secondary"],
        anchor="w",
    ).pack(anchor="w", pady=(0, 6))
    ctk.CTkCheckBox(
        fx_col,
        text="Synthesized effect sound cues",
        variable=sound_var,
        checkbox_width=16,
        checkbox_height=16,
        corner_radius=4,
        border_width=1,
        fg_color=UI_TOKENS["accent"],
        hover_color=UI_TOKENS["accent_hover"],
        checkmark_color="#FFFFFF",
        border_color="#94A3B8",
        text_color=UI_TOKENS["text_primary"],
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12),
    ).pack(anchor="w")

    # Bottom Docked Area: CameraStatus + PrimaryActionButton + KeyboardShortcutFooter
    bottom_dock = ctk.CTkFrame(root_pad, fg_color="transparent")
    bottom_dock.pack(side="bottom", fill="x")

    cam_bar = ctk.CTkFrame(
        bottom_dock,
        fg_color=UI_TOKENS["card"],
        border_color=UI_TOKENS["border"],
        border_width=1,
        corner_radius=8,
    )
    cam_bar.pack(fill="x", pady=(0, 12))

    cam_bar_inner = ctk.CTkFrame(cam_bar, fg_color="transparent")
    cam_bar_inner.pack(fill="x", padx=12, pady=8)

    status_dot = ctk.CTkFrame(
        cam_bar_inner,
        width=9,
        height=9,
        corner_radius=5,
        fg_color=UI_TOKENS["success"] if camera_connected else UI_TOKENS["error"],
    )
    status_dot.pack(side="left", padx=(0, 8))

    status_state_lbl = ctk.CTkLabel(
        cam_bar_inner,
        text="Connected" if camera_connected else "Disconnected",
        height=18,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12, weight="bold"),
        text_color=UI_TOKENS["success"] if camera_connected else UI_TOKENS["error"],
        anchor="w",
    )
    status_state_lbl.pack(side="left", padx=(0, 8))

    cam_info_lbl = ctk.CTkLabel(
        cam_bar_inner,
        text="",
        height=18,
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12),
        text_color=UI_TOKENS["text_secondary"],
        anchor="w",
    )
    cam_info_lbl.pack(side="left", fill="x", expand=True)

    def refresh_camera_status() -> None:
        cam_part = cam_var.get()
        idx_str = cam_part.split(":", 1)[0].strip() if ":" in cam_part else "0"
        name_part = cam_part.split(": ", 1)[1] if ": " in cam_part else cam_part
        cam_info_lbl.configure(
            text=f"·  {name_part} (Index {idx_str})  ·  {res_var.get()}  ·  {fps_var.get()}  ·  {vcam_var.get()}"
        )

    refresh_camera_status()

    def toggle_options() -> None:
        options_open["open"] = not options_open["open"]
        cur_w = max(480, app.winfo_width())
        cur_h = max(560, app.winfo_height())
        if options_open["open"]:
            options_panel.pack(fill="x", pady=(10, 4))
            toggle_btn.configure(text="Hide Options")
            if cur_h < 800:
                app.geometry(f"{cur_w}x{min(880, cur_h + 230)}")
        else:
            options_panel.pack_forget()
            toggle_btn.configure(text="Options")
            if cur_h > 680:
                app.geometry(f"{cur_w}x{max(640, cur_h - 230)}")

    toggle_btn = ctk.CTkButton(
        cam_bar_inner,
        text="Options",
        command=toggle_options,
        width=92,
        height=28,
        corner_radius=6,
        fg_color=UI_TOKENS["card"],
        hover_color=UI_TOKENS["subtle"],
        border_width=1,
        border_color=UI_TOKENS["border"],
        text_color=UI_TOKENS["text_primary"],
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=12),
    )
    toggle_btn.pack(side="right")

    footer = ctk.CTkFrame(bottom_dock, fg_color="transparent")
    footer.pack(fill="x")

    keys_wrap = ctk.CTkFrame(footer, fg_color="transparent")
    keys_wrap.pack(side="left")

    for k_idx, (keycap, k_action) in enumerate([("Space", "Trigger"), ("R", "Reset room"), ("Q", "Quit")]):
        cap = ctk.CTkFrame(
            keys_wrap,
            fg_color=UI_TOKENS["card"],
            border_color=UI_TOKENS["border"],
            border_width=1,
            corner_radius=5,
        )
        cap.pack(side="left", padx=(0, 5))
        ctk.CTkLabel(
            cap,
            text=keycap,
            height=16,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=11, weight="bold"),
            text_color=UI_TOKENS["text_primary"],
        ).pack(padx=7, pady=2)

        ctk.CTkLabel(
            keys_wrap,
            text=k_action,
            height=18,
            font=ctk.CTkFont(family=UI_TOKENS["font"], size=11),
            text_color=UI_TOKENS["text_secondary"],
        ).pack(side="left", padx=(0, 14 if k_idx < 2 else 0))

    launching = {"active": False}

    def start_pressed() -> None:
        if launching["active"]:
            return
        if not camera_connected:
            status_dot.configure(fg_color=UI_TOKENS["error"])
            status_state_lbl.configure(text="Disconnected", text_color=UI_TOKENS["error"])
            cam_info_lbl.configure(text="·  No active webcam detected — connect a camera and restart")
            return

        launching["active"] = True
        start_btn.configure(
            state="disabled",
            fg_color=UI_TOKENS["warning"],
            text_color="#FFFFFF",
        )
        toggle_btn.configure(state="disabled")
        status_dot.configure(fg_color=UI_TOKENS["warning"])
        status_state_lbl.configure(text="Initializing", text_color=UI_TOKENS["warning"])

        cam_idx = int(cam_var.get().split(":")[0])
        w_val, h_val = res_map.get(res_var.get(), (640, 480))
        fps_val = int(fps_var.get().split()[0])
        vcam_val = "auto" if vcam_var.get().startswith("Auto") else "off"

        def countdown(sec: int) -> None:
            if sec > 0:
                cam_info_lbl.configure(text=f"·  Step out of camera frame for background capture ({sec}s)")
                start_btn.configure(text=f"Initializing ({sec}s)...")
                app.after(850, lambda: countdown(sec - 1))
            else:
                result["cfg"] = LaunchConfig(
                    mode=selected_mode.get(),
                    camera_index=cam_idx,
                    width=w_val,
                    height=h_val,
                    fps=fps_val,
                    vcam_mode=vcam_val,
                    gestures_enabled=gestures_var.get(),
                    sound_enabled=sound_var.get(),
                )
                app.destroy()

        countdown(3)

    start_btn = ctk.CTkButton(
        footer,
        text="Start VanishCam" if camera_connected else "Camera Disconnected",
        command=start_pressed,
        width=168,
        height=38,
        corner_radius=8,
        fg_color=UI_TOKENS["accent"] if camera_connected else UI_TOKENS["error"],
        hover_color=UI_TOKENS["accent_hover"] if camera_connected else "#B91C1C",
        text_color="#FFFFFF",
        text_color_disabled="#F8FAFC",
        font=ctk.CTkFont(family=UI_TOKENS["font"], size=13, weight="bold"),
    )
    start_btn.pack(side="right")

    last_width = {"w": 780}

    def on_window_resize(event) -> None:
        if event.widget is not app:
            return
        w = event.width
        if abs(w - last_width["w"]) < 12:
            return
        last_width["w"] = w
        target_cols = 2 if w >= 640 else 1
        if target_cols != layout_state["cols"]:
            layout_effect_grid(target_cols, max(440, w - 64))
            layout_options_cols(target_cols)
        else:
            wrap_w = max(210, int((max(440, w - 64) - 90) / 2)) if target_cols == 2 else max(260, w - 110)
            for cid in card_refs:
                card_refs[cid]["desc_lbl"].configure(wraplength=wrap_w)  # type: ignore[attr-defined]
            step_w = max(110, int((max(440, w - 64) - 72) / 3))
            for dl in step_desc_labels:
                dl.configure(wraplength=step_w)

    app.bind("<Configure>", on_window_resize)
    app.bind("1", lambda _e: select_mode(1))
    app.bind("2", lambda _e: select_mode(2))
    app.bind("3", lambda _e: select_mode(3))
    app.bind("4", lambda _e: select_mode(4))
    app.bind("5", lambda _e: select_mode(5))
    app.bind("6", lambda _e: select_mode(6))
    app.bind("<Return>", lambda _e: start_pressed())
    app.mainloop()
    return result["cfg"]


def _finger_extended(lm, tip_idx: int, pip_idx: int) -> bool:
    wx, wy = lm[0].x, lm[0].y
    tx, ty = lm[tip_idx].x, lm[tip_idx].y
    px, py = lm[pip_idx].x, lm[pip_idx].y
    return math.hypot(tx - wx, ty - wy) > math.hypot(px - wx, py - wy) * 1.12


def _finger_curled(lm, tip_idx: int, pip_idx: int) -> bool:
    wx, wy = lm[0].x, lm[0].y
    tx, ty = lm[tip_idx].x, lm[tip_idx].y
    px, py = lm[pip_idx].x, lm[pip_idx].y
    return math.hypot(tx - wx, ty - wy) < math.hypot(px - wx, py - wy) * 1.06


def detect_gesture(mode: int, hand_results, face_results) -> bool:
    hands = hand_results.hand_landmarks if hand_results else []
    if not hands:
        return False

    if mode == 1:
        for lm in hands:
            if (
                _finger_extended(lm, 8, 6)
                and _finger_extended(lm, 12, 10)
                and _finger_curled(lm, 16, 14)
                and _finger_curled(lm, 20, 18)
            ):
                return True
        return False

    if mode == 2:
        for lm in hands:
            all_four = (
                _finger_extended(lm, 8, 6)
                and _finger_extended(lm, 12, 10)
                and _finger_extended(lm, 16, 14)
                and _finger_extended(lm, 20, 18)
            )
            thumb_spread = math.hypot(lm[4].x - lm[9].x, lm[4].y - lm[9].y) > 0.11
            if all_four and thumb_spread:
                return True
        return False

    if mode == 3:
        faces = face_results.face_landmarks if face_results else []
        if not faces:
            return False
        anchors = [faces[0][10], faces[0][21], faces[0][251]]
        for lm in hands:
            if _finger_extended(lm, 8, 6) and _finger_extended(lm, 12, 10):
                for anchor in anchors:
                    if math.hypot(lm[8].x - anchor.x, lm[8].y - anchor.y) < 0.22:
                        return True
        return False

    if mode == 4:
        for lm in hands:
            pinch = math.hypot(lm[4].x - lm[12].x, lm[4].y - lm[12].y) < 0.06
            if pinch and _finger_curled(lm, 16, 14) and _finger_curled(lm, 20, 18):
                return True
        return False

    if mode == 5:
        for lm in hands:
            if (
                _finger_extended(lm, 8, 6)
                and _finger_curled(lm, 12, 10)
                and _finger_curled(lm, 16, 14)
                and _finger_extended(lm, 20, 18)
            ):
                return True
        return False

    if mode == 6:
        for lm in hands:
            if (
                _finger_extended(lm, 8, 6)
                and _finger_curled(lm, 12, 10)
                and _finger_curled(lm, 16, 14)
                and _finger_curled(lm, 20, 18)
                and lm[8].y < lm[0].y - 0.12
            ):
                return True
        return False

    return False


def capture_clean_background(
    stream: CameraStream,
    sound_fx: SoundFX | None = None,
    wait_seconds: float = 0.25,
    samples: int = 10,
) -> np.ndarray | None:
    if wait_seconds > 0.5:
        print(f"[VanishCam] Capturing clean background in {wait_seconds:.1f}s — step out of frame...")
        time.sleep(wait_seconds)

    frames = []
    last_seq = -1
    attempts = 0
    while len(frames) < samples and attempts < samples * 5:
        attempts += 1
        ok, frame, seq = stream.read_latest()
        if ok and frame is not None and seq != last_seq:
            last_seq = seq
            frames.append(cv2.flip(frame, 1))
        else:
            time.sleep(0.015)

    if not frames:
        return None
    bg = np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)
    print("[VanishCam] Clean background captured.")
    if sound_fx is not None:
        sound_fx.play("ready")
    return bg


def draw_feedback_toast(frame_bgr: np.ndarray, text: str, tone: str = "info") -> np.ndarray:
    """Draws a clean, subtle bottom-centered status pill on the preview copy only."""
    if not text:
        return frame_bgr
    h, w = frame_bgr.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.46, min(0.68, w / 1180.0))
    thickness = 1 if font_scale < 0.6 else 2

    max_box_w = max(80, w - 24)
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad_x = max(12, int(round(16 * (font_scale / 0.52))))
    pad_y = max(8, int(round(9 * (font_scale / 0.52))))
    dot_r = max(4, int(round(4.5 * (font_scale / 0.52))))
    dot_gap = max(8, int(round(9 * (font_scale / 0.52))))

    box_w = tw + pad_x * 2 + dot_r * 2 + dot_gap
    if box_w > max_box_w:
        avail_tw = max(40, max_box_w - (pad_x * 2 + dot_r * 2 + dot_gap))
        font_scale = max(0.32, font_scale * (avail_tw / max(1, tw)))
        thickness = 1
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        box_w = min(max_box_w, tw + pad_x * 2 + dot_r * 2 + dot_gap)

    box_h = th + baseline + pad_y * 2
    x1 = max(12, (w - box_w) // 2)
    y2 = h - max(16, int(h * 0.035))
    y1 = max(12, y2 - box_h)
    x2 = min(w - 12, x1 + box_w)
    radius = max(8, min((y2 - y1) // 2, (x2 - x1) // 2))

    out = frame_bgr.copy()
    overlay = out.copy()

    # Smooth rounded dark pill background
    bg_color = (20, 13, 9)  # BGR for #090D14
    cv2.rectangle(overlay, (x1 + radius, y1), (x2 - radius, y2), bg_color, -1)
    cv2.rectangle(overlay, (x1, y1 + radius), (x2, y2 - radius), bg_color, -1)
    cv2.circle(overlay, (x1 + radius, y1 + radius), radius, bg_color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (x2 - radius, y1 + radius), radius, bg_color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (x1 + radius, y2 - radius), radius, bg_color, -1, cv2.LINE_AA)
    cv2.circle(overlay, (x2 - radius, y2 - radius), radius, bg_color, -1, cv2.LINE_AA)

    cv2.addWeighted(overlay, 0.78, out, 0.22, 0, out)

    # Subtle 1px light pill border
    border_col = (115, 108, 100)
    cv2.line(out, (x1 + radius, y1), (x2 - radius, y1), border_col, 1, cv2.LINE_AA)
    cv2.line(out, (x1 + radius, y2), (x2 - radius, y2), border_col, 1, cv2.LINE_AA)
    cv2.ellipse(out, (x1 + radius, y1 + radius), (radius, radius), 0, 180, 270, border_col, 1, cv2.LINE_AA)
    cv2.ellipse(out, (x2 - radius, y1 + radius), (radius, radius), 0, 270, 360, border_col, 1, cv2.LINE_AA)
    cv2.ellipse(out, (x1 + radius, y2 - radius), (radius, radius), 0, 90, 180, border_col, 1, cv2.LINE_AA)
    cv2.ellipse(out, (x2 - radius, y2 - radius), (radius, radius), 0, 0, 90, border_col, 1, cv2.LINE_AA)

    # Status indicator dot (BGR)
    if tone == "ok":
        dot_color = (94, 197, 34)      # green
    elif tone == "warn":
        dot_color = (11, 158, 245)     # amber
    else:
        dot_color = (246, 130, 59)     # blue

    dot_cx = x1 + pad_x + dot_r
    dot_cy = (y1 + y2) // 2
    cv2.circle(out, (dot_cx, dot_cy), dot_r, dot_color, -1, cv2.LINE_AA)

    text_x = dot_cx + dot_r + dot_gap
    text_y = y1 + pad_y + th
    cv2.putText(out, text, (text_x, text_y), font, font_scale, (248, 250, 252), thickness, cv2.LINE_AA)
    return out


def _hud_rounded_rect(
    img: np.ndarray,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    radius: int,
    fill: tuple[int, int, int] | None = None,
    border: tuple[int, int, int] | None = None,
    thickness: int = 1,
) -> None:
    if x2 <= x1 or y2 <= y1:
        return
    r = max(2, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))
    if fill is not None:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), fill, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), fill, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, fill, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y1 + r), r, fill, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + r, y2 - r), r, fill, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y2 - r), r, fill, -1, cv2.LINE_AA)
    if border is not None:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), border, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 0, 180, 270, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 0, 270, 360, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 0, 90, 180, border, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, border, thickness, cv2.LINE_AA)


def _hud_text_left(
    img: np.ndarray,
    text: str,
    x: int,
    cy: int,
    font_scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> int:
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    ty = cy + th // 2
    cv2.putText(img, text, (x, ty), font, font_scale, color, thickness, cv2.LINE_AA)
    return x + tw


def _hud_text_center(
    img: np.ndarray,
    text: str,
    x1: int,
    y1: int,
    x2: int,
    y2: int,
    font_scale: float,
    color: tuple[int, int, int],
    thickness: int = 1,
) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    avail_w = max(20, x2 - x1 - 12)
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    if tw > avail_w:
        font_scale = max(0.32, font_scale * (avail_w / max(1, tw)))
        (tw, th), _ = cv2.getTextSize(text, font, font_scale, thickness)
    tx = x1 + max(0, (x2 - x1 - tw) // 2)
    ty = y1 + (y2 - y1 + th) // 2
    cv2.putText(img, text, (tx, ty), font, font_scale, color, thickness, cv2.LINE_AA)


def _format_gesture_status_label(
    current_mode: int,
    gesture_status: str,
    calib_seconds: int | None,
) -> tuple[str, tuple[int, int, int]]:
    # BGR palette matching BrowserDemoModal.tsx status text colors
    text_secondary = (139, 116, 100)  # #64748B
    success = (74, 163, 22)           # #16A34A
    warning = (6, 119, 217)           # #D97706
    if calib_seconds is not None:
        return f"Capturing room in {calib_seconds}s", warning
    if gesture_status == "paused":
        return "Gestures paused", text_secondary
    if gesture_status == "detected":
        return GESTURE_DETECTED_LABELS[current_mode], success
    if gesture_status == "activated":
        return "Effect activated", text_secondary
    if gesture_status == "completed":
        return "Effect completed", success
    if gesture_status == "unrecognised":
        return "Gesture not recognised", warning
    if gesture_status == "no_person":
        return "Move into frame", warning
    return "Waiting for gesture", text_secondary


def render_live_hud(
    frame_bgr: np.ndarray,
    *,
    current_mode: int,
    vanished: bool,
    gestures_enabled: bool,
    sound_enabled: bool,
    gesture_status: str,
    calib_seconds: int | None,
    toast_text: str | None,
    toast_tone: str,
    hover_action: str | None = None,
) -> tuple[np.ndarray, list[tuple[str, int, int, int, int]]]:
    """Builds the Screen 2 live desktop HUD mirroring BrowserDemoModal.tsx (preview only)."""
    c_bg = (249, 246, 244)          # #F4F6F9
    c_card = (255, 255, 255)        # #FFFFFF
    c_subtle = (249, 245, 241)      # #F1F5F9
    c_border = (240, 232, 226)      # #E2E8F0
    c_border_strong = (225, 213, 203)  # #CBD5E1
    c_text = (42, 23, 15)           # #0F172A
    c_text_muted = (139, 116, 100)  # #64748B
    c_accent = (235, 99, 37)        # #2563EB
    c_accent_hover = (216, 78, 29)  # #1D4ED8
    c_selected_bg = (255, 246, 239) # #EFF6FF
    c_selected_bd = (253, 197, 147) # #93C5FD
    c_success = (74, 163, 22)       # #16A34A
    c_warning = (6, 119, 217)       # #D97706
    c_error = (38, 38, 220)         # #DC2626
    c_error_bg = (242, 242, 254)    # #FEF2F2
    c_error_bd = (202, 202, 254)    # #FECACA
    c_stage_bg = (20, 13, 9)        # #090D14

    fh, fw = frame_bgr.shape[:2]
    pad = 16
    gap = 10
    win_w = max(960, min(1140, fw + pad * 2))
    stage_w = win_w - pad * 2
    max_stage_h = 560
    aspect = fw / max(1.0, float(fh))
    stage_h = int(round(stage_w / aspect))
    if stage_h > max_stage_h:
        stage_h = max_stage_h
    stage_h = max(320, stage_h)

    status_h = 46
    tabs_h = 46
    dock_h = 52
    win_h = pad + stage_h + gap + status_h + gap + tabs_h + gap + dock_h + pad

    canvas = np.empty((win_h, win_w, 3), dtype=np.uint8)
    canvas[:] = c_bg
    hitboxes: list[tuple[str, int, int, int, int]] = []

    sx1, sy1, sx2, sy2 = pad, pad, pad + stage_w, pad + stage_h
    _hud_rounded_rect(canvas, sx1, sy1, sx2, sy2, 12, fill=c_stage_bg, border=c_border, thickness=1)

    fit_scale = min(stage_w / max(1.0, float(fw)), stage_h / max(1.0, float(fh)))
    disp_w = max(1, min(stage_w - 2, int(round(fw * fit_scale))))
    disp_h = max(1, min(stage_h - 2, int(round(fh * fit_scale))))
    if disp_w == fw and disp_h == fh:
        vid_resized = frame_bgr
    else:
        interp = cv2.INTER_AREA if fit_scale < 1.0 else cv2.INTER_LINEAR
        vid_resized = cv2.resize(frame_bgr, (disp_w, disp_h), interpolation=interp)

    if calib_seconds is not None:
        vid_shown = draw_feedback_toast(vid_resized, f"Capturing room in {calib_seconds}s", "warn")
    elif toast_text:
        vid_shown = draw_feedback_toast(vid_resized, toast_text, toast_tone)
    else:
        vid_shown = vid_resized

    vx = sx1 + (stage_w - disp_w) // 2
    vy = sy1 + (stage_h - disp_h) // 2
    canvas[vy:vy + disp_h, vx:vx + disp_w] = vid_shown

    by1 = sy2 + gap
    by2 = by1 + status_h
    bcy = (by1 + by2) // 2
    _hud_rounded_rect(canvas, sx1, by1, sx2, by2, 10, fill=c_card, border=c_border, thickness=1)

    rx = sx2 - 12
    fs_w = 84
    fs_rect = (rx - fs_w, bcy - 15, rx, bcy + 15)
    _hud_rounded_rect(
        canvas, *fs_rect, 7,
        fill=c_subtle if hover_action == "fullscreen" else c_card,
        border=c_border, thickness=1,
    )
    _hud_text_center(canvas, "Fullscreen", *fs_rect, 0.40, c_text, 1)
    hitboxes.append(("fullscreen", *fs_rect))
    rx = fs_rect[0] - 8

    snd_w = 84
    snd_rect = (rx - snd_w, bcy - 15, rx, bcy + 15)
    _hud_rounded_rect(
        canvas, *snd_rect, 7,
        fill=c_subtle if hover_action == "toggle_sound" else c_card,
        border=c_border, thickness=1,
    )
    _hud_text_center(
        canvas,
        "Sound On" if sound_enabled else "Muted",
        *snd_rect, 0.40,
        c_accent if sound_enabled else c_text_muted, 1,
    )
    hitboxes.append(("toggle_sound", *snd_rect))
    rx = snd_rect[0] - 8

    gst_w = 98
    gst_rect = (rx - gst_w, bcy - 15, rx, bcy + 15)
    _hud_rounded_rect(
        canvas, *gst_rect, 7,
        fill=c_subtle if hover_action == "toggle_gestures" else c_card,
        border=c_border, thickness=1,
    )
    _hud_text_center(
        canvas,
        "Gestures On" if gestures_enabled else "Paused",
        *gst_rect, 0.40,
        c_accent if gestures_enabled else c_text_muted, 1,
    )
    hitboxes.append(("toggle_gestures", *gst_rect))

    max_left_x = gst_rect[0] - 12
    cur_x = sx1 + 14
    dot_col = c_warning if calib_seconds is not None else c_success
    cv2.circle(canvas, (cur_x + 4, bcy), 4, dot_col, -1, cv2.LINE_AA)
    cur_x += 14
    live_label = "Capturing" if calib_seconds is not None else "Camera Live"
    status_label, status_col = _format_gesture_status_label(current_mode, gesture_status, calib_seconds)
    cap_w = 92 if calib_seconds is not None else 0
    reserve_cap = (cap_w + 10) if calib_seconds is not None else 0
    text_budget = max(120, (max_left_x - cur_x) - reserve_cap)
    s_scale = 0.42
    full_str = f"{live_label}  |  {MODE_NAMES[current_mode]}  |  {status_label}"
    (ftw, _), _ = cv2.getTextSize(full_str, cv2.FONT_HERSHEY_SIMPLEX, s_scale, 1)
    if ftw > text_budget:
        s_scale = max(0.32, s_scale * (text_budget / max(1, ftw)))

    cur_x = _hud_text_left(canvas, live_label, cur_x, bcy, s_scale, c_text, 1)
    cur_x = _hud_text_left(canvas, " | ", cur_x, bcy, s_scale * 0.92, c_border_strong, 1)
    cur_x = _hud_text_left(canvas, MODE_NAMES[current_mode], cur_x, bcy, s_scale, c_text, 1)
    cur_x = _hud_text_left(canvas, " | ", cur_x, bcy, s_scale * 0.92, c_border_strong, 1)
    cur_x = _hud_text_left(canvas, status_label, cur_x, bcy, s_scale, status_col, 1)

    if calib_seconds is not None and (cur_x + 10 + 70) <= max_left_x:
        cx1 = cur_x + 10
        cx2 = min(max_left_x, cx1 + cap_w)
        cy1, cy2 = bcy - 13, bcy + 13
        c_fill = c_selected_bg if hover_action != "capture_now" else (246, 232, 214)
        _hud_rounded_rect(canvas, cx1, cy1, cx2, cy2, 6, fill=c_fill, border=c_selected_bd, thickness=1)
        _hud_text_center(canvas, "Capture now", cx1, cy1, cx2, cy2, 0.38, c_accent, 1)
        hitboxes.append(("capture_now", cx1, cy1, cx2, cy2))

    ty1 = by2 + gap
    ty2 = ty1 + tabs_h
    _hud_rounded_rect(canvas, sx1, ty1, sx2, ty2, 10, fill=c_subtle, border=c_border, thickness=1)

    tab_pad = 5
    inner_w = (sx2 - sx1) - tab_pad * 2
    tab_gap = 6
    tab_w = (inner_w - tab_gap * 5) // 6
    for i in range(1, 7):
        tx1 = sx1 + tab_pad + (i - 1) * (tab_w + tab_gap)
        tx2 = tx1 + tab_w if i < 6 else sx2 - tab_pad
        ty_in1, ty_in2 = ty1 + tab_pad, ty2 - tab_pad
        active = i == current_mode
        hovered = hover_action == f"mode_{i}"
        if active:
            t_fill, t_bd, t_col = c_card, c_selected_bd, c_accent
        elif hovered:
            t_fill, t_bd, t_col = c_card, c_border, c_text
        else:
            t_fill, t_bd, t_col = c_subtle, None, c_text_muted
        _hud_rounded_rect(canvas, tx1, ty_in1, tx2, ty_in2, 7, fill=t_fill, border=t_bd, thickness=1)
        _hud_text_center(canvas, f"{i}  {MODE_SHORT_LABELS[i]}", tx1, ty_in1, tx2, ty_in2, 0.43, t_col, 1)
        hitboxes.append((f"mode_{i}", tx1, ty_in1, tx2, ty_in2))

    dy1 = ty2 + gap
    dy2 = dy1 + dock_h
    dcy = (dy1 + dy2) // 2
    cv2.line(canvas, (sx1, dy1), (sx2, dy1), c_border, 1, cv2.LINE_AA)

    back_rect = (sx1, dcy - 17, sx1 + 78, dcy + 17)
    _hud_rounded_rect(
        canvas, *back_rect, 8,
        fill=c_subtle if hover_action == "back" else c_card,
        border=c_border, thickness=1,
    )
    _hud_text_center(canvas, "Back", *back_rect, 0.43, c_text, 1)
    hitboxes.append(("back", *back_rect))

    reset_rect = (back_rect[2] + 8, dcy - 17, back_rect[2] + 122, dcy + 17)
    _hud_rounded_rect(
        canvas, *reset_rect, 8,
        fill=c_subtle if hover_action == "reset_room" else c_card,
        border=c_border_strong, thickness=1,
    )
    _hud_text_center(canvas, "Reset Room", *reset_rect, 0.43, c_text, 1)
    hitboxes.append(("reset_room", *reset_rect))

    stop_w = 112
    stop_rect = (sx2 - stop_w, dcy - 19, sx2, dcy + 19)
    _hud_rounded_rect(
        canvas, *stop_rect, 8,
        fill=c_error if hover_action == "stop" else c_error_bg,
        border=c_error_bd, thickness=1,
    )
    _hud_text_center(
        canvas, "Stop Camera", *stop_rect, 0.42,
        (255, 255, 255) if hover_action == "stop" else c_error, 1,
    )
    hitboxes.append(("stop", *stop_rect))

    trig_w = 148
    trig_rect = (stop_rect[0] - 8 - trig_w, dcy - 19, stop_rect[0] - 8, dcy + 19)
    _hud_rounded_rect(
        canvas, *trig_rect, 8,
        fill=c_accent_hover if hover_action == "trigger" else c_accent,
        border=None,
    )
    _hud_text_center(
        canvas, "Reappear" if vanished else "Trigger Effect",
        *trig_rect, 0.45, (255, 255, 255), 1,
    )
    hitboxes.append(("trigger", *trig_rect))

    hint_text = "1-6 Switch   Space Toggle   R Reset   G Gestures   M Mute"
    avail_hint_w = (trig_rect[0] - 16) - (reset_rect[2] + 16)
    (htw, _), _ = cv2.getTextSize(hint_text, cv2.FONT_HERSHEY_SIMPLEX, 0.37, 1)
    if avail_hint_w > htw + 12:
        _hud_text_center(
            canvas, hint_text,
            reset_rect[2] + 12, dcy - 14,
            trig_rect[0] - 12, dcy + 14,
            0.37, c_text_muted, 1,
        )

    return canvas, hitboxes


def run(cfg: LaunchConfig, from_gui: bool = False) -> str:
    """Runs live camera session. Returns 'back' to return to start screen or 'quit' to exit."""
    model_paths = ensure_models(verbose=True)
    sound_fx = SoundFX(enabled=cfg.sound_enabled)
    particle_fx = ParticleDissolveEffect(sound_fx=sound_fx)
    goku_fx = GokuTeleportEffect(sound_fx=sound_fx)
    snap_fx = ThanosSnapEffect(sound_fx=sound_fx)
    glitch_fx = GlitchOutEffect(sound_fx=sound_fx)
    beam_fx = BeamUpEffect(sound_fx=sound_fx)

    stream = CameraStream(cfg.camera_index, cfg.width, cfg.height, cfg.fps)
    if not stream.opened:
        print(f"[VanishCam] Failed to open camera index {cfg.camera_index}.", file=sys.stderr)
        return "quit"
    stream.start()

    actual_w = stream.width
    actual_h = stream.height
    actual_fps = cfg.fps

    infer_w = min(320, actual_w)
    infer_h = max(144, int(round(actual_h * (infer_w / float(actual_w)))))

    rng_np = np.random.default_rng(13)
    noise_map = rng_np.random((infer_h, infer_w), dtype=np.float32)
    x_grad = np.linspace(1.0, 0.0, infer_w, dtype=np.float32)[None, :]
    y_grad = np.linspace(0.0, 1.0, infer_h, dtype=np.float32)[:, None]
    sweep_map = np.clip(x_grad * 0.72 + y_grad * 0.14 + noise_map * 0.14, 0.0, 1.0)

    background: np.ndarray | None = None
    bg_u16: np.ndarray | None = None
    calib_end_time: float | None = None
    calib_capture_now = False
    if from_gui:
        background = capture_clean_background(stream, sound_fx=sound_fx, wait_seconds=0.25)
        if background is None:
            stream.stop()
            return "quit"
        if background.shape[1] != actual_w or background.shape[0] != actual_h:
            background = cv2.resize(background, (actual_w, actual_h))
        bg_u16 = background.astype(np.uint16)
    else:
        calib_end_time = time.monotonic() + 2.7

    seg_opts = mp_vision.ImageSegmenterOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_paths["selfie_segmenter.tflite"])),
        running_mode=mp_vision.RunningMode.VIDEO,
        output_confidence_masks=True,
        output_category_mask=False,
    )
    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_paths["hand_landmarker.task"])),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
        min_hand_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )
    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_paths["face_landmarker.task"])),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
        min_face_detection_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    vcam = open_virtual_camera(actual_w, actual_h, actual_fps, cfg.vcam_mode)

    window_name = "VanishCam"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    init_win_w = max(960, min(1140, actual_w + 32))
    init_stage_h = min(560, max(320, int(round((init_win_w - 32) / max(0.5, actual_w / max(1.0, actual_h))))))
    cv2.resizeWindow(window_name, init_win_w, init_stage_h + 206)
    fullscreen = False

    ui_state: dict = {
        "hitboxes": [],
        "hover": None,
        "pending": None,
    }

    def on_mouse(event, mx, my, _flags, _param) -> None:
        if fullscreen:
            ui_state["hover"] = None
            return
        hit = None
        for action, x1, y1, x2, y2 in ui_state["hitboxes"]:
            if x1 <= mx <= x2 and y1 <= my <= y2:
                hit = action
                break
        if event == cv2.EVENT_MOUSEMOVE:
            ui_state["hover"] = hit
        elif event == cv2.EVENT_LBUTTONDOWN and hit is not None:
            ui_state["pending"] = hit

    cv2.setMouseCallback(window_name, on_mouse)

    current_mode = cfg.mode
    gestures_enabled = cfg.gestures_enabled
    sound_enabled = cfg.sound_enabled
    vanished = False
    person_visibility = 1.0
    effect_completed = True
    smooth_small_mask: np.ndarray | None = None
    last_trigger_time = 0.0
    gesture_cooldown = 1.15
    prev_time = time.monotonic()
    last_ts_ms = 0
    last_seq = -1
    frame_idx = 0
    unrec_streak = 0
    no_person_streak = 0
    calib_samples: list[np.ndarray] = []

    gesture_status = "waiting" if gestures_enabled else "paused"
    toast_text: str | None = (
        f"Room background captured - try {MODE_GESTURES[current_mode]}"
        if bg_u16 is not None
        else None
    )
    toast_tone = "ok"
    toast_until = (time.monotonic() + 2.4) if toast_text else 0.0

    def set_feedback(
        text: str | None,
        status: str | None = None,
        tone: str = "info",
        duration: float = 1.8,
    ) -> None:
        nonlocal toast_text, toast_tone, toast_until, gesture_status
        toast_text = text
        toast_tone = tone
        if status is not None:
            gesture_status = status
        toast_until = (time.monotonic() + duration) if (text and duration > 0) else 0.0

    def start_recapture_countdown() -> None:
        nonlocal calib_end_time, calib_capture_now, vanished, person_visibility, effect_completed, no_person_streak
        calib_samples.clear()
        calib_capture_now = False
        calib_end_time = time.monotonic() + 2.7
        vanished = False
        person_visibility = 1.0
        effect_completed = True
        no_person_streak = 0
        particle_fx.reset()
        goku_fx.reset()
        snap_fx.reset()
        glitch_fx.reset()
        beam_fx.reset()

    def switch_mode(new_mode: int) -> None:
        nonlocal current_mode, vanished, person_visibility, effect_completed, unrec_streak, no_person_streak, gesture_status
        if new_mode == current_mode:
            return
        current_mode = new_mode
        vanished = False
        person_visibility = 1.0
        effect_completed = True
        unrec_streak = 0
        no_person_streak = 0
        particle_fx.reset()
        goku_fx.reset()
        snap_fx.reset()
        glitch_fx.reset()
        beam_fx.reset()
        gesture_status = "waiting" if gestures_enabled else "paused"
        set_feedback(f"{MODE_NAMES[current_mode]} - try {MODE_GESTURES[current_mode]}", gesture_status, "info", 2.0)
        print(f"[VanishCam] Switched to Mode {current_mode}: {MODE_NAMES[current_mode]}")

    def toggle_gestures() -> None:
        nonlocal gestures_enabled, unrec_streak, gesture_status
        gestures_enabled = not gestures_enabled
        unrec_streak = 0
        gesture_status = "waiting" if gestures_enabled else "paused"
        set_feedback(
            "Gestures enabled" if gestures_enabled else "Gestures paused",
            gesture_status,
            "info",
            1.2,
        )

    def toggle_sound() -> None:
        nonlocal sound_enabled
        sound_enabled = not sound_enabled
        sound_fx.enabled = sound_enabled
        set_feedback("Sound cues on" if sound_enabled else "Sound cues muted", None, "info", 1.1)

    def toggle_fullscreen() -> None:
        nonlocal fullscreen
        fullscreen = not fullscreen
        cv2.setWindowProperty(
            window_name,
            cv2.WND_PROP_FULLSCREEN,
            cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
        )

    print(
        f"[VanishCam] Live ({actual_w}x{actual_h} @ {actual_fps}fps) | Mode {current_mode}: {MODE_NAMES[current_mode]}"
    )
    print("[VanishCam] Keys: [1-6] Mode | [Space] Trigger | [R] Reset Room | [G] Gestures | [M] Mute | [F] Fullscreen | [Q/ESC] Quit")

    def run_segmentation(mp_img: mp.Image, segmenter, fresh: bool = False) -> np.ndarray:
        nonlocal smooth_small_mask, last_ts_ms
        last_ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
        seg_res = segmenter.segment_for_video(mp_img, last_ts_ms)
        masks = seg_res.confidence_masks
        raw_mask = (masks[1] if len(masks) > 1 else masks[0]).numpy_view()
        if raw_mask.shape[:2] != (infer_h, infer_w):
            raw_mask = cv2.resize(raw_mask, (infer_w, infer_h), interpolation=cv2.INTER_LINEAR)
        raw_mask = cv2.GaussianBlur(raw_mask.astype(np.float32), (5, 5), 0)
        if smooth_small_mask is None or fresh:
            smooth_small_mask = raw_mask
        else:
            smooth_small_mask = smooth_small_mask * 0.4 + raw_mask * 0.6
        return smooth_small_mask

    def trigger_toggle(frame_bgr: np.ndarray, mp_img: mp.Image, segmenter, source: str = "manual") -> None:
        nonlocal vanished, effect_completed, last_trigger_time
        if bg_u16 is None or calib_end_time is not None:
            return
        now = time.monotonic()
        if now - last_trigger_time < 0.35:
            return
        last_trigger_time = now
        vanished = not vanished
        effect_completed = False

        small_mask = run_segmentation(mp_img, segmenter, fresh=True)
        full_mask = cv2.resize(small_mask, (actual_w, actual_h), interpolation=cv2.INTER_LINEAR)

        ys, xs = np.where(full_mask > 0.5)
        if len(xs) > 0:
            cx = int(np.mean(xs))
            cy = int(np.mean(ys))
            pw = int(np.max(xs) - np.min(xs))
        else:
            cx, cy, pw = actual_w // 2, actual_h // 2, actual_w // 3

        if current_mode == 1:
            sound_fx.play("vanish")
        elif current_mode == 2:
            particle_fx.trigger(frame_bgr, full_mask, vanished)
        elif current_mode == 3:
            goku_fx.trigger(frame_bgr, full_mask, cx, cy, vanished)
        elif current_mode == 4:
            snap_fx.trigger(frame_bgr, full_mask, vanished)
        elif current_mode == 5:
            glitch_fx.trigger(frame_bgr, full_mask, vanished)
        elif current_mode == 6:
            beam_fx.trigger(cx, pw, vanished)

        if source == "gesture":
            set_feedback(GESTURE_DETECTED_LABELS[current_mode], "detected", "ok", 1.4)
        else:
            set_feedback("Effect activated" if vanished else "Reappearing", "activated", "info", 1.0)

    exit_reason = "quit"

    with (
        mp_vision.ImageSegmenter.create_from_options(seg_opts) as segmenter,
        mp_vision.HandLandmarker.create_from_options(hand_opts) as hand_landmarker,
        mp_vision.FaceLandmarker.create_from_options(face_opts) as face_landmarker,
    ):
        while stream.opened:
            ok, raw_frame, seq = stream.read_latest()
            if not ok or raw_frame is None:
                time.sleep(0.005)
                continue
            if seq == last_seq:
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), ord("Q"), 27):
                    if fullscreen and key == 27:
                        toggle_fullscreen()
                    else:
                        exit_reason = "quit"
                        break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    exit_reason = "quit"
                    break
                time.sleep(0.004)
                continue
            last_seq = seq
            frame_idx += 1

            now = time.monotonic()
            dt = max(0.001, min(0.1, now - prev_time))
            prev_time = now

            frame = cv2.flip(raw_frame, 1)
            if frame.shape[1] != actual_w or frame.shape[0] != actual_h:
                frame = cv2.resize(frame, (actual_w, actual_h))

            small_bgr = cv2.resize(frame, (infer_w, infer_h), interpolation=cv2.INTER_AREA)
            small_rgb = cv2.cvtColor(small_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)

            calib_seconds_display: int | None = None
            if calib_end_time is not None:
                remaining = calib_end_time - now
                if remaining <= 0.45:
                    calib_samples.append(frame.copy())
                if calib_capture_now or remaining <= 0.0:
                    if calib_samples:
                        background = np.median(np.stack(calib_samples[-10:], axis=0), axis=0).astype(np.uint8)
                    else:
                        background = frame.copy()
                    bg_u16 = background.astype(np.uint16)
                    calib_samples.clear()
                    calib_end_time = None
                    calib_capture_now = False
                    no_person_streak = 0
                    sound_fx.play("ready")
                    set_feedback(
                        "Room background captured",
                        "waiting" if gestures_enabled else "paused",
                        "ok",
                        1.7,
                    )
                else:
                    calib_seconds_display = max(1, min(3, int(math.ceil(remaining / 0.9))))

            target = 0.0 if vanished else 1.0
            if current_mode == 1:
                speed = 1.9
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)
            elif current_mode == 2:
                speed = 1.45 if vanished else 2.6
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)
            elif current_mode == 3:
                person_visibility = target
            elif current_mode == 4:
                speed = 1.25 if vanished else 2.4
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)
            elif current_mode == 5:
                person_visibility = target
            elif current_mode == 6:
                speed = 1.47
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)

            if (
                not effect_completed
                and abs(person_visibility - target) < 0.01
                and not (current_mode == 6 and beam_fx.active)
            ):
                effect_completed = True
                gesture_status = "completed"

            if toast_text and toast_until > 0.0 and now >= toast_until:
                toast_text = None
                if gesture_status in ("detected", "unrecognised", "completed", "activated"):
                    gesture_status = "waiting" if gestures_enabled else "paused"

            if calib_end_time is None and bg_u16 is not None:
                if gestures_enabled and (frame_idx % 3 == 0) and (now - last_trigger_time) > gesture_cooldown:
                    last_ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
                    hand_res = hand_landmarker.detect_for_video(mp_img, last_ts_ms)
                    hands = hand_res.hand_landmarks if hand_res else []
                    face_res = None
                    if current_mode == 3 and hands:
                        face_res = face_landmarker.detect_for_video(mp_img, last_ts_ms)
                    if detect_gesture(current_mode, hand_res, face_res):
                        unrec_streak = 0
                        trigger_toggle(frame, mp_img, segmenter, source="gesture")
                    elif hands:
                        unrec_streak += 1
                        if unrec_streak == 8:
                            set_feedback(
                                f"Gesture not recognised - try {MODE_GESTURES[current_mode]}",
                                "unrecognised",
                                "warn",
                                1.9,
                            )
                        elif unrec_streak > 22:
                            unrec_streak = 0
                    else:
                        unrec_streak = 0

                if not vanished and (frame_idx % 15 == 0):
                    check_mask = run_segmentation(mp_img, segmenter)
                    if float(np.mean(check_mask > 0.5)) < 0.04:
                        no_person_streak += 1
                        if no_person_streak == 2:
                            set_feedback("Move into camera frame", "no_person", "warn", 0.0)
                    else:
                        if no_person_streak >= 2 and gesture_status == "no_person":
                            set_feedback(
                                None,
                                "waiting" if gestures_enabled else "paused",
                                "info",
                                0.0,
                            )
                        no_person_streak = 0

            is_scanning_m6 = (current_mode == 6) and beam_fx.active
            if bg_u16 is None or background is None or calib_end_time is not None:
                output = frame
            elif (person_visibility >= 0.995) and not is_scanning_m6:
                output = frame
            elif (person_visibility <= 0.005) and not is_scanning_m6:
                output = background.copy()
            else:
                small_mask = run_segmentation(mp_img, segmenter)
                if current_mode == 1:
                    eased = person_visibility * person_visibility * (3.0 - 2.0 * person_visibility)
                    small_alpha = np.clip(small_mask * eased, 0.0, 1.0)
                elif current_mode == 2:
                    thresh = (1.0 - person_visibility) * 1.15
                    dissolve_mask = np.clip((noise_map - thresh) * 7.0, 0.0, 1.0)
                    small_alpha = np.clip(small_mask * dissolve_mask, 0.0, 1.0)
                elif current_mode == 4:
                    thresh = (1.0 - person_visibility) * 1.12
                    erode_mask = np.clip((sweep_map - thresh) * 9.0, 0.0, 1.0)
                    small_alpha = np.clip(small_mask * erode_mask, 0.0, 1.0)
                elif current_mode == 6:
                    small_alpha = small_mask.copy()
                    if beam_fx.active:
                        t_scan = beam_fx.progress()
                        scan_frac = t_scan if vanished else (1.0 - t_scan)
                        scan_row = max(0, min(infer_h, int(round(scan_frac * infer_h))))
                        small_alpha[:scan_row, :] = 0.0
                        if 0 < scan_row < infer_h:
                            small_alpha[scan_row, :] *= 0.45
                    elif vanished:
                        small_alpha.fill(0.0)
                else:
                    small_alpha = np.clip(small_mask * person_visibility, 0.0, 1.0)

                alpha_full = cv2.resize(small_alpha, (actual_w, actual_h), interpolation=cv2.INTER_LINEAR)
                a_u16 = (alpha_full * 256.0).astype(np.uint16)[:, :, None]
                inv_u16 = 256 - a_u16
                output = ((frame.astype(np.uint16) * a_u16 + bg_u16 * inv_u16) >> 8).astype(np.uint8)

            if calib_end_time is None:
                if current_mode == 2:
                    output = particle_fx.update_and_render(output, dt)
                elif current_mode == 3:
                    output = goku_fx.update_and_render(output, dt)
                elif current_mode == 4:
                    output = snap_fx.update_and_render(output, dt)
                elif current_mode == 5:
                    output = glitch_fx.update_and_render(output, dt)
                elif current_mode == 6:
                    output = beam_fx.update_and_render(output, dt)

            if vcam is not None:
                vcam.send(output)

            if fullscreen:
                ui_state["hitboxes"] = []
                if calib_seconds_display is not None:
                    preview = draw_feedback_toast(output, f"Capturing room in {calib_seconds_display}s", "warn")
                elif toast_text:
                    preview = draw_feedback_toast(output, toast_text, toast_tone)
                else:
                    preview = output
            else:
                preview, hitboxes = render_live_hud(
                    output,
                    current_mode=current_mode,
                    vanished=vanished,
                    gestures_enabled=gestures_enabled,
                    sound_enabled=sound_enabled,
                    gesture_status=gesture_status,
                    calib_seconds=calib_seconds_display,
                    toast_text=toast_text,
                    toast_tone=toast_tone,
                    hover_action=ui_state["hover"],
                )
                ui_state["hitboxes"] = hitboxes

            cv2.imshow(window_name, preview)

            pending = ui_state["pending"]
            if pending is not None:
                ui_state["pending"] = None
                if pending.startswith("mode_"):
                    switch_mode(int(pending.split("_")[1]))
                elif pending == "trigger":
                    trigger_toggle(frame, mp_img, segmenter, source="manual")
                elif pending == "reset_room":
                    start_recapture_countdown()
                elif pending == "capture_now":
                    calib_capture_now = True
                elif pending == "toggle_gestures":
                    toggle_gestures()
                elif pending == "toggle_sound":
                    toggle_sound()
                elif pending == "fullscreen":
                    toggle_fullscreen()
                elif pending == "back":
                    exit_reason = "back"
                    break
                elif pending == "stop":
                    exit_reason = "quit"
                    break

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                if fullscreen and key == 27:
                    toggle_fullscreen()
                else:
                    exit_reason = "quit"
                    break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                exit_reason = "quit"
                break
            if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6")):
                switch_mode(int(chr(key)))
            elif key == ord(" "):
                trigger_toggle(frame, mp_img, segmenter, source="manual")
            elif key in (ord("r"), ord("R")):
                start_recapture_countdown()
            elif key in (ord("g"), ord("G")):
                toggle_gestures()
            elif key in (ord("m"), ord("M")):
                toggle_sound()
            elif key in (ord("f"), ord("F")):
                toggle_fullscreen()

    if vcam is not None:
        vcam.close()
    stream.stop()
    cv2.destroyAllWindows()
    return exit_reason


def parse_args() -> tuple[LaunchConfig, bool]:
    parser = argparse.ArgumentParser(description="VanishCam local webcam effects")
    parser.add_argument("--mode", type=int, choices=[1, 2, 3, 4, 5, 6], default=1)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--vcam", choices=["auto", "obs", "unitycapture", "off"], default="auto")
    parser.add_argument("--no-gestures", action="store_true")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--no-gui", action="store_true", help="Skip start screen and launch directly")
    args = parser.parse_args()
    cfg = LaunchConfig(
        mode=args.mode,
        camera_index=args.camera,
        width=args.width,
        height=args.height,
        fps=args.fps,
        vcam_mode=args.vcam,
        gestures_enabled=not args.no_gestures,
        sound_enabled=not args.no_sound,
    )
    return cfg, args.no_gui


if __name__ == "__main__":
    initial_cfg, skip_gui = parse_args()
    if skip_gui:
        run(initial_cfg, from_gui=False)
    else:
        current_cfg = initial_cfg
        while True:
            final_cfg = show_start_screen(current_cfg)
            if final_cfg is None:
                break
            current_cfg = final_cfg
            if run(final_cfg, from_gui=True) != "back":
                break
