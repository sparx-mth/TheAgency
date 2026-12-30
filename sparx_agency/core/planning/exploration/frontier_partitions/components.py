"""Eight-connected components of the *given* frontier mask, in baseline label order."""

import numpy as np
from scipy.ndimage import find_objects, label


def components(mask, minimum):
    """Yield (rows, cols) in raster order; the size test precedes any subdivision."""
    labels, _ = label(mask, structure=np.ones((3, 3), dtype=np.uint8))
    for number, window in enumerate(find_objects(labels), 1):
        rows, cols = np.nonzero(labels[window] == number)
        if rows.size >= minimum:
            yield rows + window[0].start, cols + window[1].start
