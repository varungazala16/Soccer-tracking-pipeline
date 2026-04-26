"""
Ball height (z) estimation pipeline.

Install:  pip install -r requirements.txt
Run:      python run.py --data data/ --out out/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.calibration import calibrate_ball_constant
from src.events import detect_aerial_events as _detect_events
from src.events import fit_ballistic
from src.projection import reconstruct_3d
from src.smoothing import smooth_z


def estimate_z(ball_df: pd.DataFrame, camera: dict) -> pd.DataFrame:
    """
    Reconstruct per-frame (x, y, z) in world coordinates.

    Method
    ------
    1. Calibrate the effective ball-size constant K from on_ground=True rows.
       K absorbs both the physical diameter (~0.22 m) and any systematic bbox
       padding introduced by the detector.
    2. For every detected frame, use similar triangles (s = K*fx/diam_px) to
       estimate the camera-z depth, then back-project the pixel ray into world
       space:  P_world = R^T @ (s * r_cam) + C.
    3. Smooth z with Savitzky-Golay (window=11, polyorder=2) to suppress
       per-frame bbox noise while preserving genuine aerial spikes.
    4. Compute a per-frame z_confidence from detector confidence, bbox
       circularity, and apparent ball size.
    """
    K = calibrate_ball_constant(ball_df, camera)

    xyz, z_conf = reconstruct_3d(ball_df, camera, K)

    z_raw = xyz[:, 2]

    # on_ground=True is a strong label: the ball is definitely on the pitch.
    # Force z=0 for those frames before smoothing so labeled ground contact
    # doesn't bleed into the aerial detection as false positives.
    on_ground_mask = ball_df["on_ground"].values == True  # noqa: E712
    z_raw[on_ground_mask] = 0.0
    # Also set confidence to 1 for those frames (we know z exactly).
    z_conf[on_ground_mask] = 1.0

    z_smoothed = smooth_z(z_raw)

    return pd.DataFrame(
        {
            "frame_idx": ball_df["frame_idx"].values,
            "t_sec": ball_df["t_sec"].values,
            "x": xyz[:, 0],
            "y": xyz[:, 1],
            "z": z_smoothed,
            "z_confidence": z_conf,
        }
    )


def detect_aerial_events(ball_3d: pd.DataFrame) -> pd.DataFrame:
    """Thin wrapper kept so the original skeleton signature still works."""
    return _detect_events(ball_3d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data", type=Path)
    ap.add_argument("--out", default="out", type=Path)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)

    ball_df = pd.read_csv(args.data / "ball_tracking.csv")
    camera = json.loads((args.data / "camera.json").read_text())

    ball_3d = estimate_z(ball_df, camera)
    ball_3d.to_csv(args.out / "ball_3d.csv", index=False)

    events = detect_aerial_events(ball_3d)
    events.to_csv(args.out / "aerial_events.csv", index=False)

    print(f"Wrote {args.out / 'ball_3d.csv'}  ({len(ball_3d)} rows)")
    print(f"Wrote {args.out / 'aerial_events.csv'}  ({len(events)} events)")

    # Ballistic validation — checks whether fitted g ≈ 9.8 m/s²
    if len(events) > 0:
        print("\nBallistic fit per event (diagnostic):")
        for _, ev in events.iterrows():
            result = fit_ballistic(ball_3d, ev["t_start"], ev["t_end"])
            if result:
                print(
                    f"  event {int(ev['event_id'])}: "
                    f"g_fitted={result['g_fitted']:.2f} m/s²  "
                    f"residual_std={result['residual_std']:.2f} m  "
                    f"n_frames={result['n_frames']}"
                )


if __name__ == "__main__":
    main()
