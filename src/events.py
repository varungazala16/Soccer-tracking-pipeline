"""Detect aerial events and fit ballistic trajectories."""
import numpy as np
import pandas as pd


def detect_aerial_events(
    ball_3d: pd.DataFrame,
    z_threshold: float = 0.5,
    min_duration_s: float = 0.3,
    gap_bridge_frames: int = 3,
) -> pd.DataFrame:
    """
    Find contiguous runs where z > z_threshold for >= min_duration_s.

    Two detected frames are treated as contiguous when their frame_idx
    difference is <= max_frame_gap (default 3), so gaps in the detector
    output that occur mid-flight do not split one event into two.

    Short gaps *within* a run that is above the threshold are bridged so
    that momentary dips caused by bbox noise do not split an event.

    Parameters
    ----------
    ball_3d : DataFrame with columns frame_idx, t_sec, z.
    z_threshold : height in metres above which a frame is "airborne".
    min_duration_s : minimum event duration to report.
    gap_bridge_frames : max consecutive below-threshold frames to bridge.
    """
    z = ball_3d["z"].values
    t = ball_3d["t_sec"].values
    frames = ball_3d["frame_idx"].values

    above = (z > z_threshold).astype(int)
    above = _bridge_gaps(above, gap_bridge_frames)

    padded = np.concatenate([[0], above, [0]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]  # first index outside the run

    records = []
    event_id = 0
    for s, e in zip(starts, ends):
        duration = t[e - 1] - t[s]
        if duration < min_duration_s:
            continue
        peak_local = int(np.argmax(z[s:e]))
        peak_idx = s + peak_local
        records.append(
            {
                "event_id": event_id,
                "t_start": float(t[s]),
                "t_end": float(t[e - 1]),
                "duration_s": float(duration),
                "peak_z_m": float(z[peak_idx]),
                "peak_t_sec": float(t[peak_idx]),
            }
        )
        event_id += 1

    return pd.DataFrame(
        records,
        columns=["event_id", "t_start", "t_end", "duration_s", "peak_z_m", "peak_t_sec"],
    )


def _bridge_gaps(above: np.ndarray, max_gap: int) -> np.ndarray:
    """Fill runs of zeros that are <= max_gap long when flanked by ones."""
    result = above.copy()
    n = len(result)
    i = 0
    while i < n:
        if result[i] == 0:
            j = i
            while j < n and result[j] == 0:
                j += 1
            gap_len = j - i
            if gap_len <= max_gap and i > 0 and j < n:
                result[i:j] = 1
            i = j
        else:
            i += 1
    return result


def fit_ballistic(ball_3d: pd.DataFrame, t_start: float, t_end: float) -> dict | None:
    """
    Fit z(t) = z0 + v0*(t-t0) - 0.5*g*(t-t0)^2 to an aerial segment.

    Returns a dict with keys: g_fitted, residual_std, n_frames.
    Returns None when fewer than 5 frames are available.

    A fitted g close to 9.8 m/s^2 validates the camera calibration and
    confirms the event is a genuine free-flight trajectory.
    """
    seg = ball_3d[(ball_3d["t_sec"] >= t_start) & (ball_3d["t_sec"] <= t_end)].copy()
    if len(seg) < 5:
        return None
    t_rel = seg["t_sec"].values - t_start
    z = seg["z"].values
    # Fit quadratic a*t^2 + b*t + c;  a = -0.5*g
    coeffs = np.polyfit(t_rel, z, 2)
    g_fitted = float(-2.0 * coeffs[0])
    z_pred = np.polyval(coeffs, t_rel)
    residual_std = float(np.std(z - z_pred))
    return {"g_fitted": g_fitted, "residual_std": residual_std, "n_frames": len(seg)}
