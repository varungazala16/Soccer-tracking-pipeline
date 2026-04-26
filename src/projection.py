"""3D reconstruction from bounding-box size and camera ray."""
import numpy as np
import pandas as pd


def reconstruct_3d(
    ball_df: pd.DataFrame,
    camera: dict,
    K: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Back-project each detected frame to a 3D world point.

    Similar-triangles formula (pinhole model):
        s = K * fx / diam_px          # camera-z depth
        P_cam = s * [(u-cx)/fx, (v-cy)/fy, 1]
        P_world = R^T @ P_cam + C

    Returns
    -------
    xyz : ndarray, shape (N, 3)
        World-coordinate positions (metres, z-up).
    z_confidence : ndarray, shape (N,)
        Per-frame reliability score in [0, 1].
    """
    C = np.array(camera["C"])
    R = np.array(camera["R"])
    fx = float(camera["fx"])
    fy = float(camera["fy"])
    cx = float(camera["cx"])
    cy = float(camera["cy"])

    u = (ball_df["bbox_x1"].values + ball_df["bbox_x2"].values) / 2.0
    v = (ball_df["bbox_y1"].values + ball_df["bbox_y2"].values) / 2.0
    w = ball_df["bbox_w_px"].values
    h = ball_df["bbox_h_px"].values
    diam_px = (w + h) / 2.0

    # Ray directions in camera space (one row per frame)
    r_cam = np.column_stack([(u - cx) / fx, (v - cy) / fy, np.ones(len(ball_df))])

    # Camera-z depth from similar triangles; P_cam = s * r_cam
    s = K * fx / diam_px          # shape (N,)
    P_cam = r_cam * s[:, np.newaxis]  # (N, 3)

    # World coords: P_world[i] = R^T @ P_cam[i] + C
    # Vectorised: P_cam @ R  (each row p satisfies (p @ R) == (R^T @ p) as a row-vector)
    xyz = P_cam @ R + C  # (N, 3)

    z_confidence = _compute_confidence(ball_df, diam_px)
    return xyz, z_confidence


def _compute_confidence(ball_df: pd.DataFrame, diam_px: np.ndarray) -> np.ndarray:
    """
    Heuristic reliability score for z in [0, 1].

    Three factors multiplied together:
    1. Detector confidence  (given directly).
    2. Bbox circularity = min(w,h)/max(w,h):
       a perfect circle scores 1; an elongated box likely means the ball is
       partially occluded or merged with a nearby player.
    3. Relative apparent diameter: larger apparent size → closer to camera
       → the bbox spans more pixels → lower relative quantisation noise.
       Normalised so that the median diam_px scores 0.8.
    """
    w = ball_df["bbox_w_px"].values
    h = ball_df["bbox_h_px"].values

    det_conf = ball_df["confidence"].values

    circularity = np.minimum(w, h) / np.maximum(w, h)

    ref = np.median(diam_px)
    diam_weight = np.clip(diam_px / ref, 0.25, 2.0)
    # Map [0.25, 2] → [0.4, 1] linearly so median → 0.8
    diam_weight = 0.4 + 0.6 * (diam_weight - 0.25) / (2.0 - 0.25)
    diam_weight = np.clip(diam_weight, 0.0, 1.0)

    z_conf = det_conf * circularity * diam_weight
    return np.clip(z_conf, 0.0, 1.0)
