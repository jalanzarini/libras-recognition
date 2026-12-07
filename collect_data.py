"""
collect_data.py — LIBRAS Alphabet Data Collection

Guided webcam script to record personal hand-sign samples.

Controls:
  SPACE   → capture current frame
  n       → skip to next selected letter (or finish the selected letter)
  r       → restart current letter (discard captured frames this run)
  q       → quit immediately

Output:
  data/personal/<LETTER>/frame_XXXX.jpg           (clean hand crop)
  data/personal/<LETTER>/frame_XXXX.landmarks.json (raw MediaPipe landmarks)
"""

import argparse
import os
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp

from src.landmark_svm import save_landmark_points
from src.hand_crop import DEFAULT_CROP_PADDING, get_hand_crop

# ── Configuration ──────────────────────────────────────────────────────────────

# LIBRAS static alphabet (J and Z require motion — Phase 2)
LETTERS = list("ABCDEFGILMNOPQRSTUVWY")

DEFAULT_SAMPLES_TO_ADD = 50      # new frames captured for each selected letter
CROP_PADDING       = DEFAULT_CROP_PADDING
OUTPUT_DIR         = os.path.join("data", "personal")
CAMERA_INDEX       = 0           # change to 1, 2… if default webcam is wrong

# ── MediaPipe setup ────────────────────────────────────────────────────────────

HAND_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_MODEL_PATH = (
    Path.home() / ".cache" / "libras-recognition" / "hand_landmarker.task"
)
HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
)


def ensure_hand_landmarker_model() -> str:
    """Download the MediaPipe Tasks model to the user cache when missing."""
    if not HAND_LANDMARKER_MODEL_PATH.is_file():
        HAND_LANDMARKER_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        temporary_path = HAND_LANDMARKER_MODEL_PATH.with_suffix(".task.download")
        try:
            urllib.request.urlretrieve(HAND_LANDMARKER_MODEL_URL, temporary_path)
            temporary_path.replace(HAND_LANDMARKER_MODEL_PATH)
        except Exception as error:
            temporary_path.unlink(missing_ok=True)
            raise RuntimeError(
                "Could not download the MediaPipe hand model. Check your internet "
                f"connection or download it to {HAND_LANDMARKER_MODEL_PATH}."
            ) from error
    return str(HAND_LANDMARKER_MODEL_PATH)


def draw_hand_landmarks(frame, hand_landmarks):
    """Draw hand landmark points and connections onto the frame."""
    height, width = frame.shape[:2]
    points = [
        (int(landmark.x * width), int(landmark.y * height))
        for landmark in hand_landmarks
    ]
    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 200, 0), 2)
    for point in points:
        cv2.circle(frame, point, 4, (0, 0, 255), -1)


def draw_overlay(frame, letter: str, captured: int, target: int, hand_detected: bool):
    """Draw HUD onto the frame in-place."""
    h, w = frame.shape[:2]

    # Semi-transparent top banner
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 70), (30, 30, 30), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    cv2.putText(frame, f"Letter: {letter}", (15, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.4, (255, 255, 255), 2, cv2.LINE_AA)

    # Progress bar
    bar_x, bar_y, bar_w, bar_h = w - 220, 20, 200, 30
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    fill = int(bar_w * min(captured / target, 1.0))
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), (0, 200, 80), -1)
    cv2.putText(frame, f"{captured}/{target}", (bar_x + 60, bar_y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1, cv2.LINE_AA)

    # Hand-detection status
    color = (0, 220, 0) if hand_detected else (0, 60, 220)
    text  = "Hand detected" if hand_detected else "No hand — show your hand"
    cv2.putText(frame, text, (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)

    cv2.putText(frame, "SPACE: capture | n: next/finish | r: restart | q: quit",
                (15, h - 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)


def next_sample_index(out_dir: str) -> int:
    """Return an index beyond every existing image or landmark sidecar."""
    indices = []
    for path in Path(out_dir).iterdir():
        if not path.name.startswith("frame_"):
            continue
        index_text = path.name[len("frame_"):].split(".", 1)[0]
        if index_text.isdigit():
            indices.append(int(index_text))
    return max(indices, default=-1) + 1


def collect_letter(cap, hand_landmarker, letter: str, out_dir: str, target: int) -> bool:
    """Interactive capture loop for one letter.
    Returns True → next letter, False → quit."""
    os.makedirs(out_dir, exist_ok=True)

    frame_idx  = next_sample_index(out_dir)
    captured   = 0
    saved_paths = []
    last_timestamp_ms = 0

    print(f"\n── Letter '{letter}' ──  new samples to capture: {target}")
    print("   Show your hand and press SPACE to capture.")

    while captured < target:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Could not read from webcam.")
            return False

        frame   = cv2.flip(frame, 1)          # mirror for natural signing view
        capture_frame = frame.copy()
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        timestamp_ms = max(int(time.monotonic() * 1000), last_timestamp_ms + 1)
        last_timestamp_ms = timestamp_ms
        results = hand_landmarker.detect_for_video(image, timestamp_ms)

        hand_detected = bool(results.hand_landmarks)

        if hand_detected:
            for landmarks in results.hand_landmarks:
                draw_hand_landmarks(frame, landmarks)

        draw_overlay(frame, letter, captured, target, hand_detected)
        cv2.imshow("LIBRAS Data Collector", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            print("\n[QUIT] Exiting.")
            return False

        if key == ord("n"):
            print(f"   Skipping '{letter}' early ({captured}/{target} captured).")
            return True

        if key == ord("r"):
            # Discard frames captured in this run only
            print(f"   Restarting '{letter}'. Removing {captured} frame(s) from this run.")
            for image_path, landmarks_path in saved_paths:
                image_path.unlink(missing_ok=True)
                landmarks_path.unlink(missing_ok=True)
            saved_paths.clear()
            frame_idx = next_sample_index(out_dir)
            captured = 0
            continue

        if key == ord(" "):
            if not hand_detected:
                print("   No hand detected — frame not saved.")
                continue

            crop = get_hand_crop(
                capture_frame, results.hand_landmarks[0], padding=CROP_PADDING
            )
            if crop is None:
                print("   Hand crop is empty — frame not saved.")
                continue

            save_path = os.path.join(out_dir, f"frame_{frame_idx:04d}.jpg")
            image_path = Path(save_path)
            landmarks_path = image_path.with_suffix(".landmarks.json")
            if not cv2.imwrite(save_path, crop):
                print(f"   Could not save {save_path}.")
                continue
            try:
                save_landmark_points(save_path, results.hand_landmarks[0])
            except Exception:
                image_path.unlink(missing_ok=True)
                landmarks_path.unlink(missing_ok=True)
                raise
            saved_paths.append((image_path, landmarks_path))
            captured  += 1
            frame_idx += 1
            print(f"   Saved {save_path}  [{captured}/{target}]")

    print(f"   ✓ '{letter}' complete — {captured} samples saved.")
    return True


def show_countdown(cap, letter: str, seconds: int = 3) -> bool:
    """Display a get-ready countdown before a new letter. Returns False if user quits."""
    start = time.time()
    while time.time() - start < seconds:
        ret, frame = cap.read()
        if not ret:
            break
        frame     = cv2.flip(frame, 1)
        remaining = int(seconds - (time.time() - start)) + 1
        h, w      = frame.shape[:2]

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0, frame)

        cv2.putText(frame, f"Next letter: {letter}", (w // 2 - 160, h // 2 - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, str(remaining), (w // 2 - 30, h // 2 + 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 3.0, (0, 220, 80), 4, cv2.LINE_AA)
        cv2.imshow("LIBRAS Data Collector", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            return False
    return True


def print_summary():
    print("\n── Collection Summary " + "─" * 35)
    total = 0
    for letter in LETTERS:
        d     = os.path.join(OUTPUT_DIR, letter)
        count = len([f for f in os.listdir(d) if f.endswith(".jpg")]) if os.path.isdir(d) else 0
        print(f"   {letter}: {count} samples")
        total += count
    print(f"\n   Total images: {total}")
    print("─" * 57 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Capture additional paired hand crops and MediaPipe landmarks."
    )
    parser.add_argument(
        "letter",
        nargs="?",
        type=str.upper,
        choices=LETTERS,
        help="capture only this letter; omit to capture all letters",
    )
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_SAMPLES_TO_ADD,
        help=f"new samples to capture per selected letter (default: {DEFAULT_SAMPLES_TO_ADD})",
    )
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("--count must be greater than zero")
    return args


def main():
    args = parse_args()
    selected_letters = [args.letter] if args.letter else LETTERS

    print("=" * 57)
    print("  LIBRAS Data Collector")
    print(f"  Letters : {' '.join(selected_letters)}")
    print(f"  Add     : {args.count} samples per selected letter")
    print(f"  Output  : {os.path.abspath(OUTPUT_DIR)}")
    print("=" * 57)

    model_path = ensure_hand_landmarker_model()
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.6,
        min_tracking_confidence=0.5,
    )

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera index {CAMERA_INDEX}. "
              "Try changing CAMERA_INDEX at the top of this script.")
        sys.exit(1)

    with mp.tasks.vision.HandLandmarker.create_from_options(options) as hand_landmarker:
        for letter in selected_letters:
            out_dir  = os.path.join(OUTPUT_DIR, letter)
            os.makedirs(out_dir, exist_ok=True)

            if not show_countdown(cap, letter):
                break

            if not collect_letter(cap, hand_landmarker, letter, out_dir, args.count):
                break

    cap.release()
    cv2.destroyAllWindows()
    print_summary()


if __name__ == "__main__":
    main()
