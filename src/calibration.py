"""Calibrate the effective ball-size constant K from on_ground labels."""
import numpy as np
import pandas as pd


def calibrate_ball_constant(ball_df: pd.DataFrame, camera: dict) -> float:
    """
    Fit K such that  K * fx / diam_px = camera-z depth of the ball.

    Uses only on_ground=True rows.  For those rows z_world = 0.

    Key design choice: we compute the ground depth s_gnd from the *bbox-center
    ray* (the same ray used later in reconstruct_3d), NOT from the
    homography-projected (x_field_z0, y_field_z0) field position.

    Why: the homography and the pinhole camera.json can disagree by 1-3 pixels
    in some parts of the image (residual lens distortion or calibration residuals).
    Using the same ray for both calibration and estimation ensures that z = 0
    exactly on labeled ground frames, avoiding a systematic negative bias far
    from the camera.

    s_gnd  = -C[2] / (R^T @ r_cam)[2]       (ray hits the z=0 plane)
    K_i    = s_gnd_i * diam_px_i / fx        (similar-triangles inverse)
    K      = IQR-filtered median of K_i      (robust to noisy detections)
    """
    gnd = ball_df[ball_df["on_ground"] == True]
    if len(gnd) == 0:
        raise ValueError("No on_ground=True rows available for calibration")

    C = np.array(camera["C"])
    R = np.array(camera["R"])
    fx = float(camera["fx"])
    fy = float(camera["fy"])
    cx = float(camera["cx"])
    cy = float(camera["cy"])

    u = (gnd["bbox_x1"].values + gnd["bbox_x2"].values) / 2.0
    v = (gnd["bbox_y1"].values + gnd["bbox_y2"].values) / 2.0
    diam_px = (gnd["bbox_w_px"].values + gnd["bbox_h_px"].values) / 2.0

    # Ray directions in camera space, shape (N, 3)
    r_cam = np.column_stack([(u - cx) / fx, (v - cy) / fy, np.ones(len(gnd))])

    # World-space ray direction, shape (N, 3)
    ray_world = r_cam @ R  # each row: R^T @ r_cam[i]

    # Camera-z depth to the z=0 ground plane along each ray
    ray_world_z = ray_world[:, 2]
    s_gnd = -C[2] / ray_world_z  # shape (N,)

    K_vals = s_gnd * diam_px / fx

    q1, q3 = np.percentile(K_vals, 25), np.percentile(K_vals, 75)
    iqr = q3 - q1
    valid = K_vals[(K_vals >= q1 - 1.5 * iqr) & (K_vals <= q3 + 1.5 * iqr)]

    return float(np.median(valid))
