import unittest
import numpy as np
from stitch_probability import shift_probability_map


def shift(img: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Shift image by (dy, dx) with zero padding."""
    result = np.zeros_like(img)
    h, w = img.shape
    y_start = max(0, dy)
    y_end = min(h, h + dy)
    x_start = max(0, dx)
    x_end = min(w, w + dx)
    result[y_start:y_end, x_start:x_end] = img[y_start - dy:y_end - dy,
                                              x_start - dx:x_end - dx]
    return result


class TestShiftProbability(unittest.TestCase):
    def test_best_shift(self) -> None:
        base = np.zeros((8, 8))
        base[2:5, 2:5] = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        shifted = shift(base, 2, -1)
        result = shift_probability_map(base, shifted)
        # Shift returned is the transformation that aligns ``shifted`` to
        # ``base`` which is therefore the negative of the displacement used
        # to create ``shifted``.
        self.assertEqual(result.best_shift, (-2, 1))
        self.assertAlmostEqual(result.probability_map.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
