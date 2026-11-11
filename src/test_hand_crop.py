import unittest
from types import SimpleNamespace

import numpy as np

from src.hand_crop import get_hand_crop


class HandCropTests(unittest.TestCase):
    def test_returns_landmark_bounding_box_with_padding_and_frame_clipping(self):
        frame = np.arange(10 * 20 * 3, dtype=np.uint8).reshape(10, 20, 3)
        landmarks = [
            SimpleNamespace(x=0.2, y=0.2),
            SimpleNamespace(x=0.6, y=0.6),
        ]

        crop = get_hand_crop(frame, landmarks, padding=2)

        np.testing.assert_array_equal(crop, frame[0:8, 2:14])

    def test_returns_none_for_degenerate_bounds(self):
        frame = np.zeros((10, 20, 3), dtype=np.uint8)
        landmarks = [SimpleNamespace(x=0.5, y=0.5)]

        crop = get_hand_crop(frame, landmarks, padding=0)

        self.assertIsNone(crop)


if __name__ == "__main__":
    unittest.main()
