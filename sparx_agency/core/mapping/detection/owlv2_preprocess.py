"""OWLv2's image preprocessing as the release PIGEON pins has it, independent of the transformers installed.

PIGEON pins ``transformers == 4.49`` and calls that release's
``Owlv2ImageProcessor`` with ``size={"height": 480, "width": 640}``
(``pigeon/models/owlv2.py`` line 68). That processor

1. rescales the frame to ``[0, 1]``;
2. pads it to a square, on the bottom and the right, with **gray (0.5)**;
3. resizes the square to the requested size -- so a 4:3 frame is squeezed
   back to 4:3 with its lower quarter padding -- by scikit-image's
   anti-aliased linear resize (a Gaussian filter, then ``ndimage.zoom``);
4. normalises with the checkpoint's mean and standard deviation.

Later transformers releases changed step 2: 5.x pads with 0.0 in both of its
OWLv2 image processors. A quarter of what the model sees of a 640 x 480 frame
is that padding, so its value moves the scores. This module is the 4.49
pipeline written out (ported from
``transformers/models/owlv2/image_processing_owlv2.py`` at v4.49.0,
Apache-2.0), which keeps the detector's input the one upstream's detector
gets whatever release is installed.

numpy, and scipy on first use (imported lazily: this module is imported with
the detection package, which must stay light); Python 3.8 syntax.
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

#: What upstream's processor pads a frame to a square with, after the rescale to [0, 1].
PAD_VALUE = 0.5


def owlv2_pixel_values(rgb: np.ndarray, height: int, width: int, mean: Sequence[float], std: Sequence[float],
                       rescale_factor: float = 1.0 / 255.0) -> np.ndarray:
    """The model input of one frame: ``(1, 3, height, width)`` float32.

    Args:
        rgb: ``HxWx3`` uint8 RGB frame.
        height, width: The size the padded square is resized to (upstream: 480, 640).
        mean, std: Per-channel normalisation of the checkpoint (``preprocessor_config.json``).
        rescale_factor: The checkpoint's rescale factor.
    """
    from scipy import ndimage

    frame = np.asarray(rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8 or min(frame.shape[:2]) == 0:
        raise ValueError("OWLv2 expects non-empty HxWx3 uint8 RGB, got shape %s dtype %s" % (frame.shape, frame.dtype))
    image = (frame.astype(np.float64) * rescale_factor).astype(np.float32)
    rows, cols = image.shape[:2]
    side = max(rows, cols)
    image = np.pad(image, ((0, side - rows), (0, side - cols), (0, 0)), mode="constant", constant_values=PAD_VALUE)
    factors = np.divide(image.shape, (int(height), int(width), image.shape[2]))
    sigma = np.maximum(0, (factors - 1) / 2)                      # anti-aliasing only along a shrinking axis
    filtered = ndimage.gaussian_filter(image, sigma, cval=0, mode="mirror")
    resized = ndimage.zoom(filtered, [1 / factor for factor in factors], order=1, mode="mirror", cval=0,
                           grid_mode=True)
    resized = np.clip(resized, np.min(image), np.max(image))
    normalised = (resized - np.array(mean, dtype=resized.dtype)) / np.array(std, dtype=resized.dtype)
    return np.ascontiguousarray(normalised.transpose(2, 0, 1))[None]
