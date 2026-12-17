"""Local procedural sound effects generator and async player for Windows/desktop."""

from __future__ import annotations

import math
from pathlib import Path
import platform
import random
import struct
import subprocess
import threading
import wave

SOUNDS_DIR = Path(__file__).resolve().parent / "assets" / "sounds"
SAMPLE_RATE = 22050


def _write_wav(path: Path, samples: list[float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        frames = bytearray()
        for s in samples:
            clamped = max(-1.0, min(1.0, s))
            frames.extend(struct.pack("<h", int(clamped * 32767)))
        wf.writeframes(bytes(frames))


def _gen_vanish_wav(path: Path) -> None:
    duration = 0.45
    n = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 7.0) * math.sin(min(1.0, t / 0.04) * math.pi * 0.5)
        tone = 0.45 * math.sin(2 * math.pi * (520 - 240 * t) * t)
        shimmer = 0.25 * math.sin(2 * math.pi * (1040 - 300 * t) * t)
        samples.append((tone + shimmer) * env)
    _write_wav(path, samples)


def _gen_beam_wav(path: Path) -> None:
    duration = 0.55
    n = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.sin(min(1.0, t / 0.08) * math.pi * 0.5) * math.exp(-t * 3.8)
        base = 240.0 + 620.0 * (t / duration)
        shimmer = 0.45 * math.sin(2 * math.pi * base * t) + 0.28 * math.sin(2 * math.pi * (base * 2.02) * t)
        samples.append(shimmer * env)
    _write_wav(path, samples)


def _gen_particles_wav(path: Path) -> None:
    duration = 0.6
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(7)
    samples = []
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 4.5)
        grain = (
            0.35 * math.sin(2 * math.pi * (880 + 400 * math.sin(t * 28)) * t)
            + 0.25 * math.sin(2 * math.pi * (1320 + 220 * t) * t)
            + 0.2 * rng.uniform(-1.0, 1.0)
        )
        samples.append(grain * env * 0.7)
    _write_wav(path, samples)


def _gen_goku_teleport_wav(path: Path) -> None:
    duration = 0.38
    n = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n):
        t = i / SAMPLE_RATE
        env = math.exp(-t * 10.0)
        freq = 1650.0 - 950.0 * (t / duration)
        zip_wave = 0.6 * math.sin(2 * math.pi * freq * t) + 0.3 * math.sin(
            2 * math.pi * (freq * 1.5) * t
        )
        samples.append(zip_wave * env)
    _write_wav(path, samples)


def _gen_ready_wav(path: Path) -> None:
    duration = 0.28
    n = int(SAMPLE_RATE * duration)
    samples = []
    for i in range(n):
        t = i / SAMPLE_RATE
        if t < 0.12:
            env = math.exp(-t * 18.0)
            s = 0.45 * math.sin(2 * math.pi * 660.0 * t)
        else:
            dt = t - 0.12
            env = math.exp(-dt * 16.0)
            s = 0.45 * math.sin(2 * math.pi * 880.0 * dt)
        samples.append(s * env)
    _write_wav(path, samples)


def _gen_snap_wav(path: Path) -> None:
    duration = 0.48
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(19)
    samples = []
    lp = 0.0
    for i in range(n):
        t = i / SAMPLE_RATE
        click = math.exp(-t * 55.0) * math.sin(2 * math.pi * (1850.0 - 900.0 * min(1.0, t * 20.0)) * t)
        dust_env = math.exp(-max(0.0, t - 0.04) * 6.5) if t >= 0.04 else t / 0.04
        lp = lp * 0.72 + rng.uniform(-1.0, 1.0) * 0.28
        samples.append(0.65 * click + 0.35 * lp * dust_env)
    _write_wav(path, samples)


def _gen_glitch_wav(path: Path) -> None:
    duration = 0.42
    n = int(SAMPLE_RATE * duration)
    rng = random.Random(88)
    freqs = [420.0, 1280.0, 310.0, 1640.0, 690.0, 1920.0, 260.0]
    step_len = max(1, n // len(freqs))
    samples = []
    for i in range(n):
        t = i / SAMPLE_RATE
        f = freqs[min(len(freqs) - 1, i // step_len)]
        env = math.exp(-t * 5.2)
        sq = 1.0 if math.sin(2 * math.pi * f * t) >= 0 else -1.0
        samples.append((0.42 * sq + 0.18 * rng.uniform(-1.0, 1.0)) * env)
    _write_wav(path, samples)


def ensure_sound_files() -> dict[str, Path]:
    generators = {
        "vanish": _gen_vanish_wav,
        "particles": _gen_particles_wav,
        "goku_teleport": _gen_goku_teleport_wav,
        "ready": _gen_ready_wav,
        "snap": _gen_snap_wav,
        "glitch": _gen_glitch_wav,
        "beam": _gen_beam_wav,
    }
    paths: dict[str, Path] = {}
    for key, gen in generators.items():
        wav_path = SOUNDS_DIR / f"{key}.wav"
        paths[key] = wav_path
        if not wav_path.exists():
            gen(wav_path)
    return paths


class SoundFX:
    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.sounds = ensure_sound_files()

    def play(self, name: str) -> None:
        if not self.enabled:
            return
        wav_path = self.sounds.get(name)
        if not wav_path or not wav_path.exists():
            return

        system = platform.system()
        if system == "Windows":
            try:
                import winsound

                winsound.PlaySound(
                    str(wav_path), winsound.SND_FILENAME | winsound.SND_ASYNC
                )
                return
            except Exception:
                pass

        def _play_fallback() -> None:
            try:
                if system == "Darwin":
                    subprocess.run(["afplay", str(wav_path)], check=False)
                elif system == "Linux":
                    subprocess.run(["aplay", "-q", str(wav_path)], check=False)
            except Exception:
                pass

        threading.Thread(target=_play_fallback, daemon=True).start()
