"""Tests for src/calibration.py."""
import numpy as np
import pandas as pd
import pytest

from src.calibration import calibrate_ball_constant


def _make_camera(fx=1000.0, cx=640.0, cy=360.0):
    """Minimal camera dict: camera directly above pitch center, looking straight down."""
    # Camera at (0, 0, -20): 20 m below the pitch (z-up convention with camera below field)
    # R = identity so camera and world axes align; looking in -z world = +z camera
    # Actually for "looking down at the field": the camera's +z axis points at the field.
    # With R=I, P_cam = P_world - C.  P_cam[2] = z_world - C[2] = 0 - (-20) = 20. Good.
    return {
        "fx": fx,
        "fy": fx,
        "cx": cx,
        "cy": cy,
        "R": np.eye(3).tolist(),
        "C": [0.0, 0.0, -20.0],
    }


def _synthetic_ground_rows(camera, K_true, n=20, rng=None):
    """
    Build synthetic on_ground rows where the ball is at known z=0 positions.
    Compute exact bbox widths from the geometry so calibrate_ball_constant
    should recover K_true exactly (no added noise in this fixture).
    """
    if rng is None:
        rng = np.random.default_rng(42)

    C = np.array(camera["C"])
    R = np.array(camera["R"])
    fx = camera["fx"]
    cx = camera["cx"]
    cy = camera["cy"]

    rows = []
    for _ in range(n):
        x = rng.uniform(-20, 20)
        y = rng.uniform(-30, 30)
        P_world = np.array([x, y, 0.0])
        P_cam = R @ (P_world - C)       # shape (3,)
        s = P_cam[2]                    # camera-z depth
        diam_px = K_true * fx / s       # exact diameter from similar triangles

        u = cx + fx * P_cam[0] / P_cam[2]
        v = cy + fx * P_cam[1] / P_cam[2]

        rows.append(
            {
                "bbox_x1": u - diam_px / 2,
                "bbox_y1": v - diam_px / 2,
                "bbox_x2": u + diam_px / 2,
                "bbox_y2": v + diam_px / 2,
                "bbox_w_px": diam_px,
                "bbox_h_px": diam_px,
                "x_field_z0": x,
                "y_field_z0": y,
                "on_ground": True,
                "confidence": 0.9,
            }
        )
    return pd.DataFrame(rows)


def test_calibration_recovers_K_exactly():
    """With noise-free synthetic data, calibrate_ball_constant returns K_true."""
    K_true = 0.40
    camera = _make_camera()
    df = _synthetic_ground_rows(camera, K_true, n=50)
    K_est = calibrate_ball_constant(df, camera)
    assert abs(K_est - K_true) < 1e-6, f"Expected {K_true}, got {K_est}"


def test_calibration_robust_to_outliers():
    """
    Adding 10% rows with K 3x the true value should not shift the result by
    more than 5% (IQR filter removes those outliers).
    """
    K_true = 0.40
    camera = _make_camera()
    rng = np.random.default_rng(0)
    df_good = _synthetic_ground_rows(camera, K_true, n=40, rng=rng)
    df_bad = _synthetic_ground_rows(camera, K_true * 3.0, n=5, rng=rng)
    df = pd.concat([df_good, df_bad], ignore_index=True)

    K_est = calibrate_ball_constant(df, camera)
    assert abs(K_est - K_true) / K_true < 0.05, (
        f"Outlier rows should not move K by more than 5%; got K_est={K_est:.4f}"
    )


def test_calibration_raises_without_ground_rows():
    camera = _make_camera()
    df = pd.DataFrame({"on_ground": [False, np.nan, False]})
    with pytest.raises(ValueError, match="No on_ground"):
        calibrate_ball_constant(df, camera)


def test_calibration_different_K_values():
    """Calibration should track K_true across a range of reasonable values."""
    camera = _make_camera()
    for K_true in [0.22, 0.35, 0.50]:
        df = _synthetic_ground_rows(camera, K_true, n=40)
        K_est = calibrate_ball_constant(df, camera)
        assert abs(K_est - K_true) / K_true < 1e-4, (
            f"K_true={K_true}, K_est={K_est}"
        )
