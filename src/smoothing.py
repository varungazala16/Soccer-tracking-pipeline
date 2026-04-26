"""Smooth the raw z trajectory to suppress bbox-size noise."""
import numpy as np
from scipy.signal import savgol_filter


# Window size justification:
#   At 29 fps the bbox diameter noise is roughly ±0.5 px (sub-pixel
#   detector output), which propagates to σ_z ≈ 1.8 m per frame through
#   the similar-triangles formula (see REPORT.md for derivation).
#   A Savitzky-Golay window of W frames reduces uncorrelated noise by
#   roughly √W while preserving polynomial trends up to the chosen order.
#   W = 11 → σ_z_smooth ≈ 1.8 / √11 ≈ 0.54 m.  This is below the 1 m
#   mark but still clearly separated from genuine aerial heights (3–9 m
#   seen in the clip).  A larger window would over-smooth real spikes.
_DEFAULT_WINDOW = 11
_DEFAULT_POLY = 2


def smooth_z(
    z: np.ndarray,
    window: int = _DEFAULT_WINDOW,
    poly: int = _DEFAULT_POLY,
) -> np.ndarray:
    """
    Apply Savitzky-Golay smoothing to the z time series.

    Falls back to a copy if the series is shorter than the window.
    """
    if len(z) < window:
        return z.copy()
    return savgol_filter(z, window_length=window, polyorder=poly)
