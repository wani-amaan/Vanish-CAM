"""Download official MediaPipe Tasks models for VanishCam."""

from pathlib import Path
import urllib.request

MODELS_DIR = Path(__file__).resolve().parent / "models"

MODELS = {
    "selfie_segmenter.tflite": (
        "https://storage.googleapis.com/mediapipe-models/"
        "image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite"
    ),
    "hand_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    ),
    "face_landmarker.task": (
        "https://storage.googleapis.com/mediapipe-models/"
        "face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
    ),
}


def ensure_models(verbose: bool = True) -> dict[str, Path]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}

    for filename, url in MODELS.items():
        target = MODELS_DIR / filename
        paths[filename] = target
        if target.exists() and target.stat().st_size > 0:
            continue
        if verbose:
            print(f"[VanishCam] Downloading {filename}...")
        urllib.request.urlretrieve(url, target)
        if verbose:
            size_mb = target.stat().st_size / (1024 * 1024)
            print(f"[VanishCam] Saved {filename} ({size_mb:.2f} MB)")

    return paths


if __name__ == "__main__":
    ensure_models(verbose=True)
    print("[VanishCam] All models are ready.")
