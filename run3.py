"""Face and hand landmark tracking demo using MediaPipe Tasks API (run3.py)."""

from __future__ import annotations

import argparse
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from setup_models import ensure_models
from vanish_cam import CameraStream, open_virtual_camera

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="VanishCam Face & Hand Tracking Demo")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--vcam", action="store_true", help="Also stream tracking demo to virtual camera")
    args = parser.parse_args()

    model_paths = ensure_models(verbose=True)
    stream = CameraStream(args.camera, args.width, args.height, args.fps)
    if not stream.opened:
        return
    stream.start()

    w = stream.width
    h = stream.height
    infer_w = min(320, w)
    infer_h = max(144, int(round(h * (infer_w / float(w)))))

    vcam = open_virtual_camera(w, h, args.fps, "auto" if args.vcam else "off")
    window_name = "VanishCam Tracking Demo"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    hand_opts = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_paths["hand_landmarker.task"])),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_hands=2,
    )
    face_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_paths["face_landmarker.task"])),
        running_mode=mp_vision.RunningMode.VIDEO,
        num_faces=1,
    )

    last_ts = 0
    last_seq = -1
    with (
        mp_vision.HandLandmarker.create_from_options(hand_opts) as hand_landmarker,
        mp_vision.FaceLandmarker.create_from_options(face_opts) as face_landmarker,
    ):
        while stream.opened:
            ok, raw_frame, seq = stream.read_latest()
            if not ok or raw_frame is None:
                time.sleep(0.005)
                continue
            if seq == last_seq:
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                    break
                if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                    break
                time.sleep(0.004)
                continue
            last_seq = seq

            frame = cv2.flip(raw_frame, 1)
            small_rgb = cv2.cvtColor(cv2.resize(frame, (infer_w, infer_h)), cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=small_rgb)
            last_ts = max(last_ts + 1, int(time.monotonic() * 1000))

            face_res = face_landmarker.detect_for_video(mp_img, last_ts)
            hand_res = hand_landmarker.detect_for_video(mp_img, last_ts)

            if face_res.face_landmarks:
                for face in face_res.face_landmarks:
                    for lm in face:
                        cv2.circle(frame, (int(lm.x * w), int(lm.y * h)), 1, (56, 189, 248), -1)

            if hand_res.hand_landmarks:
                for hand in hand_res.hand_landmarks:
                    pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand]
                    for a, b in HAND_CONNECTIONS:
                        cv2.line(frame, pts[a], pts[b], (248, 250, 252), 2)
                    for x, y in pts:
                        cv2.circle(frame, (x, y), 4, (59, 130, 246), -1)

            if vcam is not None:
                vcam.send(frame)

            cv2.imshow(window_name, frame)
            if (cv2.waitKey(1) & 0xFF) in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

    if vcam is not None:
        vcam.close()
    stream.stop()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
