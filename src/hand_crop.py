"""Hand-crop geometry shared by collection and live inference."""

from __future__ import annotations

DEFAULT_CROP_PADDING = 30


def get_hand_crop(frame, hand_landmarks, padding: int = DEFAULT_CROP_PADDING):
    """Crop the landmark bounds with pixel padding, clipped to the frame."""
    if padding < 0:
        raise ValueError("padding must be nonnegative")

    height, width = frame.shape[:2]
    xs = [landmark.x * width for landmark in hand_landmarks]
    ys = [landmark.y * height for landmark in hand_landmarks]
    if not xs or not ys:
        return None

    x_min = max(0, int(min(xs)) - padding)
    y_min = max(0, int(min(ys)) - padding)
    x_max = min(width, int(max(xs)) + padding)
    y_max = min(height, int(max(ys)) + padding)

    if x_max <= x_min or y_max <= y_min:
        return None
    return frame[y_min:y_max, x_min:x_max]
