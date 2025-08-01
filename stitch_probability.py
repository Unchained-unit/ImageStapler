"""Image stitching probability map module.

This module provides utilities to compute a probability map that
indicates the likelihood of horizontal and vertical shifts between two
consecutive images.  The probability map is derived from the
cross-correlation of the input images.

Example
-------
>>> import numpy as np
>>> from stitch_probability import shift_probability_map, plot_probability_map
>>> img1 = np.random.rand(32, 32)
>>> img2 = np.roll(np.roll(img1, 5, axis=0), -3, axis=1)  # shift by (5, -3)
>>> prob = shift_probability_map(img1, img2)
>>> # prob now contains likelihoods for each possible displacement
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np
from matplotlib import pyplot as plt


@dataclass
class ShiftResult:
    """Result of shift estimation.

    Attributes
    ----------
    probability_map:
        2-D array where each element represents the probability that the
        corresponding shift is correct.
    best_shift:
        Tuple of (dy, dx) giving the most probable vertical and horizontal
        shift that aligns the second image to the first.
    """

    probability_map: np.ndarray
    best_shift: Tuple[int, int]


def _pad_images(img1: np.ndarray, img2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Pad images with zeros so they have the same shape for FFT correlation."""
    height = img1.shape[0] + img2.shape[0] - 1
    width = img1.shape[1] + img2.shape[1] - 1
    padded1 = np.zeros((height, width), dtype=float)
    padded2 = np.zeros((height, width), dtype=float)
    padded1[: img1.shape[0], : img1.shape[1]] = img1
    padded2[: img2.shape[0], : img2.shape[1]] = img2
    return padded1, padded2


def shift_probability_map(img1: np.ndarray, img2: np.ndarray) -> ShiftResult:
    """Compute a probability map of shifts between two images.

    Parameters
    ----------
    img1, img2:
        2-D numpy arrays representing grayscale images. They do not need
        to be the same size but are assumed to have an overlapping
        region.

    Returns
    -------
    ShiftResult
        dataclass containing the probability map and the most probable
        shift (dy, dx).
    """

    padded1, padded2 = _pad_images(img1, img2)
    f1 = np.fft.fft2(padded1)
    f2 = np.fft.fft2(padded2)
    cross_corr = np.fft.ifft2(f1 * np.conj(f2))
    cross_corr = np.abs(cross_corr)
    probability = cross_corr / np.sum(cross_corr)

    # Compute the shift corresponding to the maximum probability.
    # The origin (no shift) in the correlation map is located at the centre
    # of the array.  Values beyond the centre correspond to negative
    # displacements because of the periodic nature of the FFT.
    max_pos = np.unravel_index(np.argmax(probability), probability.shape)
    dy, dx = max_pos
    if dy > probability.shape[0] // 2:
        dy -= probability.shape[0]
    if dx > probability.shape[1] // 2:
        dx -= probability.shape[1]
    return ShiftResult(probability_map=probability, best_shift=(dy, dx))


def plot_probability_map(probability: np.ndarray) -> None:
    """Plot a 3D surface of the probability map using matplotlib."""
    y = np.arange(probability.shape[0])
    x = np.arange(probability.shape[1])
    X, Y = np.meshgrid(x, y)

    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, probability, cmap="viridis")
    ax.set_xlabel("Horizontal shift")
    ax.set_ylabel("Vertical shift")
    ax.set_zlabel("Probability")
    plt.tight_layout()
    plt.show()


__all__ = ["ShiftResult", "shift_probability_map", "plot_probability_map"]
