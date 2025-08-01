# ImageStapler

Utilities for estimating the relative displacement between two overlapping images. The
core module `stitch_probability.py` computes a probability map of horizontal and vertical
shifts using FFT based cross-correlation and can optionally display the map as a 3D surface.

## Usage

```python
import numpy as np
from stitch_probability import shift_probability_map, plot_probability_map

# Create two simple images where the second is shifted relative to the first
img1 = np.random.rand(64, 64)
img2 = np.roll(np.roll(img1, 5, axis=0), -3, axis=1)

result = shift_probability_map(img1, img2)
print("Estimated shift to align img2 with img1:", result.best_shift)

# Display 3‑D probability surface
plot_probability_map(result.probability_map)
```

Run the unit tests with:

```bash
python -m unittest tests/test_shift_probability.py -v
```
