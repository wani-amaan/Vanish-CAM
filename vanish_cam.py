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


def run(cfg: LaunchConfig, from_gui: bool = False) -> None:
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
        return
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

    background = capture_clean_background(
        stream,
        sound_fx=sound_fx,
        wait_seconds=0.25 if from_gui else 2.5,
    )
    if background is None:
        stream.stop()
        return
    if background.shape[1] != actual_w or background.shape[0] != actual_h:
        background = cv2.resize(background, (actual_w, actual_h))
    bg_u16 = background.astype(np.uint16)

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
    cv2.resizeWindow(window_name, actual_w, actual_h)
    fullscreen = False

    current_mode = cfg.mode
    vanished = False
    person_visibility = 1.0
    smooth_small_mask: np.ndarray | None = None
    last_trigger_time = 0.0
    gesture_cooldown = 1.15
    prev_time = time.monotonic()
    last_ts_ms = 0
    last_seq = -1
    frame_idx = 0

    print(
        f"[VanishCam] Live ({actual_w}x{actual_h} @ {actual_fps}fps) | Mode {current_mode}: {MODE_NAMES[current_mode]}"
    )
    print("[VanishCam] Keys: [1-6] Mode | [Space] Trigger | [R] Recapture BG | [F] Fullscreen | [Q/ESC] Quit")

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

    def trigger_toggle(frame_bgr: np.ndarray, mp_img: mp.Image, segmenter) -> None:
        nonlocal vanished, last_trigger_time
        now = time.monotonic()
        if now - last_trigger_time < 0.35:
            return
        last_trigger_time = now
        vanished = not vanished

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
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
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

            if current_mode == 1:
                speed = 1.9
                target = 0.0 if vanished else 1.0
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)
            elif current_mode == 2:
                target = 0.0 if vanished else 1.0
                speed = 1.45 if vanished else 2.6
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)
            elif current_mode == 3:
                person_visibility = 0.0 if vanished else 1.0
            elif current_mode == 4:
                target = 0.0 if vanished else 1.0
                speed = 1.25 if vanished else 2.4
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)
            elif current_mode == 5:
                person_visibility = 0.0 if vanished else 1.0
            elif current_mode == 6:
                target = 0.0 if vanished else 1.0
                speed = 1.47
                if person_visibility < target:
                    person_visibility = min(target, person_visibility + speed * dt)
                elif person_visibility > target:
                    person_visibility = max(target, person_visibility - speed * dt)

            if cfg.gestures_enabled and (frame_idx % 3 == 0) and (now - last_trigger_time) > gesture_cooldown:
                last_ts_ms = max(last_ts_ms + 1, int(time.monotonic() * 1000))
                hand_res = hand_landmarker.detect_for_video(mp_img, last_ts_ms)
                face_res = None
                if current_mode == 3 and hand_res.hand_landmarks:
                    face_res = face_landmarker.detect_for_video(mp_img, last_ts_ms)
                if detect_gesture(current_mode, hand_res, face_res):
                    trigger_toggle(frame, mp_img, segmenter)

            is_scanning_m6 = (current_mode == 6) and beam_fx.active
            if (person_visibility >= 0.995) and not is_scanning_m6:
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

            cv2.imshow(window_name, output)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
            if key in (ord("1"), ord("2"), ord("3"), ord("4"), ord("5"), ord("6")):
                new_mode = int(chr(key))
                if new_mode != current_mode:
                    current_mode = new_mode
                    vanished = False
                    person_visibility = 1.0
                    particle_fx.reset()
                    goku_fx.reset()
                    snap_fx.reset()
                    glitch_fx.reset()
                    beam_fx.reset()
                    print(f"[VanishCam] Switched to Mode {current_mode}: {MODE_NAMES[current_mode]}")
            elif key == ord(" "):
                trigger_toggle(frame, mp_img, segmenter)
            elif key in (ord("r"), ord("R")):
                new_bg = capture_clean_background(stream, sound_fx=sound_fx, wait_seconds=2.5)
                if new_bg is not None:
                    background = cv2.resize(new_bg, (actual_w, actual_h))
                    bg_u16 = background.astype(np.uint16)
            elif key in (ord("f"), ord("F")):
                fullscreen = not fullscreen
                cv2.setWindowProperty(
                    window_name,
                    cv2.WND_PROP_FULLSCREEN,
                    cv2.WINDOW_FULLSCREEN if fullscreen else cv2.WINDOW_NORMAL,
                )

    if vcam is not None:
        vcam.close()
    stream.stop()
    cv2.destroyAllWindows()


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
    final_cfg = initial_cfg if skip_gui else show_start_screen(initial_cfg)
    if final_cfg is not None:
        run(final_cfg, from_gui=not skip_gui)
