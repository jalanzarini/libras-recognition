"""Hand-crop geometry shared by collection and live inference."""

from __future__ import annotations

import math

import numpy as np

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


def get_square_hand_crop(
    frame,
    hand_landmarks,
    padding_ratio: float = 0.18,
    fill_color: tuple[int, int, int] = (128, 128, 128),
):
    """Crop a square around the landmark bounds with resolution-independent padding."""
    if padding_ratio < 0:
        raise ValueError("padding_ratio must be nonnegative")

    height, width = frame.shape[:2]
    xs = [landmark.x * width for landmark in hand_landmarks]
    ys = [landmark.y * height for landmark in hand_landmarks]
    if not xs or not ys or not all(map(math.isfinite, (*xs, *ys))):
        return None

    x_min = max(0.0, min(xs))
    y_min = max(0.0, min(ys))
    x_max = min(float(width), max(xs))
    y_max = min(float(height), max(ys))
    hand_width = x_max - x_min
    hand_height = y_max - y_min
    if hand_width <= 0 or hand_height <= 0:
        return None

    side = max(1, math.ceil(max(hand_width, hand_height) * (1 + 2 * padding_ratio)))
    center_x = (x_min + x_max) / 2
    center_y = (y_min + y_max) / 2
    crop_x = math.floor(center_x - side / 2)
    crop_y = math.floor(center_y - side / 2)
    end_x = crop_x + side
    end_y = crop_y + side

    source_x_min = max(0, crop_x)
    source_y_min = max(0, crop_y)
    source_x_max = min(width, end_x)
    source_y_max = min(height, end_y)
    if source_x_max <= source_x_min or source_y_max <= source_y_min:
        return None

    crop_shape = (side, side, *frame.shape[2:])
    square = np.empty(crop_shape, dtype=frame.dtype)
    if frame.ndim == 2:
        square.fill(fill_color[0])
    else:
        square[...] = fill_color[: frame.shape[2]]

    destination_x = source_x_min - crop_x
    destination_y = source_y_min - crop_y
    source = frame[source_y_min:source_y_max, source_x_min:source_x_max]
    square[
        destination_y : destination_y + source.shape[0],
        destination_x : destination_x + source.shape[1],
    ] = source
    return square
