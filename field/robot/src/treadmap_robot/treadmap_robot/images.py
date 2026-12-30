"""The finished images of the paper: 512 x 320 pixels, no distortion, more ground than sky, JPEG of quality 95."""

from __future__ import annotations

import cv2
import numpy as np

WIDTH, HEIGHT = 512, 320


class SmallImages:
    """scripts/prepare/shared.py of the paper, class SmallImages, for the lens of the robot."""

    def __init__(self, lens: np.ndarray, distortion: np.ndarray, size: tuple[int, int]):
        """lens (3 x 3), distortion, size (width, height): of the full images."""
        scale = max(WIDTH / size[0], HEIGHT / size[1])
        focal = 0.5 * (lens[0, 0] + lens[1, 1]) * scale
        left, above = 0.5 * (size[0] * scale - WIDTH), 0.83 * (size[1] * scale - HEIGHT)
        x, y = lens[0, 2] * scale - left, lens[1, 2] * scale - above
        shift = 0.5 * scale
        self.lens = np.array([[focal, 0, x + shift], [0, focal, y + shift], [0, 0, 1]])
        large = np.diag([3.0, 3, 1]) @ self.lens  # made three times as large first, so that nothing flickers
        large[:2, 2] -= 0.5
        self.maps = cv2.initUndistortRectifyMap(lens, distortion, None, large, (3 * WIDTH, 3 * HEIGHT), cv2.CV_32FC1)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """image: rows x columns x (red, green, blue). Returns the same kind, 320 x 512."""
        image = cv2.remap(image, *self.maps, cv2.INTER_LINEAR)
        image = cv2.resize(image, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
        coded = cv2.imencode(".jpg", image[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, 95])[1]
        return cv2.cvtColor(cv2.imdecode(coded, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
