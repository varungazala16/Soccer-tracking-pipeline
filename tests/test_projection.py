"""Tests for src/projection.py — round-trip geometry checks."""
import numpy as np
import pandas as pd
import pytest

from src.projection import reconstruct_3d


def _make_camera():
    return {
        "fx": 1000.0,
        "fy": 1000.0,
        "cx": 640.0,
        "cy": 360.0,
        "R": np.eye(3).tolist(),
        "C": [0.0, 0.0, -20.0],
    }


def _world_to_row(P_world, camera, K):
    """Project a world point to a synthetic ball_df row (exact, no noise)."""
    C = np.array(camera["C"])
    R = np.array(camera["R"])
    fx = camera["fx"]
    cx = camera["cx"]
    cy = camera["cy"]

    P_cam = R @ (P_world - C)
    s = P_cam[2]
    diam_px = K * fx / s
    u = cx + fx * P_cam[0] / s
    v = cy + fx * P_cam[1] / s

    return {
        "bbox_x1": u - diam_px / 2,
        "bbox_y1": v - diam_px / 2,
        "bbox_x2": u + diam_px / 2,
        "bbox_y2": v + diam_px / 2,
        "bbox_w_px": diam_px,
        "bbox_h_px": diam_px,
        "x_field_z0": float(P_world[0]),
        "y_field_z0": float(P_world[1]),
        "on_ground": P_world[2] == 0.0,
        "confidence": 0.95,
    }


def test_ground_ball_recovers_z_zero():
    """A ball exactly on the pitch (z=0) should reconstruct to z≈0."""
    camera = _make_camera()
    K = 0.40
    P_world = np.array([5.0, -10.0, 0.0])
    row = _world_to_row(P_world, camera, K)
    df = pd.DataFrame([row])
    xyz, _ = reconstruct_3d(df, camera, K)
    assert abs(xyz[0, 2]) < 1e-6, f"Expected z≈0, got {xyz[0,2]}"


def test_airborne_ball_recovers_z():
    """A ball at z=3 m should reconstruct to z≈3 m."""
    camera = _make_camera()
    K = 0.40
    P_world = np.array([0.0, 0.0, 3.0])
    row = _world_to_row(P_world, camera, K)
    df = pd.DataFrame([row])
    xyz, _ = reconstruct_3d(df, camera, K)
    assert abs(xyz[0, 2] - 3.0) < 1e-6, f"Expected z≈3, got {xyz[0,2]}"


def test_xy_recovery():
    """x and y should also be recovered to within floating-point precision."""
    camera = _make_camera()
    K = 0.40
    P_world = np.array([7.3, -14.2, 2.0])
    row = _world_to_row(P_world, camera, K)
    df = pd.DataFrame([row])
    xyz, _ = reconstruct_3d(df, camera, K)
    assert abs(xyz[0, 0] - P_world[0]) < 1e-5, f"x mismatch: {xyz[0,0]} vs {P_world[0]}"
    assert abs(xyz[0, 1] - P_world[1]) < 1e-5, f"y mismatch: {xyz[0,1]} vs {P_world[1]}"


def test_z_increases_with_height():
    """Balls at increasing heights should produce monotonically increasing reconstructed z."""
    camera = _make_camera()
    K = 0.40
    heights = [0.0, 1.0, 3.0, 6.0, 10.0]
    z_estimated = []
    for h in heights:
        P_world = np.array([0.0, 0.0, h])
        row = _world_to_row(P_world, camera, K)
        df = pd.DataFrame([row])
        xyz, _ = reconstruct_3d(df, camera, K)
        z_estimated.append(xyz[0, 2])
    for i in range(1, len(z_estimated)):
        assert z_estimated[i] > z_estimated[i - 1], (
            f"z not monotone at index {i}: {z_estimated}"
        )


def test_confidence_in_range():
    """z_confidence should always be in [0, 1]."""
    camera = _make_camera()
    K = 0.40
    rows = [_world_to_row(np.array([float(i), 0.0, 0.0]), camera, K) for i in range(5)]
    df = pd.DataFrame(rows)
    _, z_conf = reconstruct_3d(df, camera, K)
    assert np.all(z_conf >= 0.0) and np.all(z_conf <= 1.0), f"Out-of-range: {z_conf}"


def test_real_camera_on_ground_roundtrip():
    """
    With the actual camera.json geometry, a ball at (x_field_z0, y_field_z0, 0)
    should reconstruct to z within 0.01 m when the exact K is used.
    """
    import json
    try:
        camera = json.loads(open("data/camera.json").read())
    except FileNotFoundError:
        pytest.skip("data/camera.json not found")

    C = np.array(camera["C"])
    R = np.array(camera["R"])
    fx = camera["fx"]
    K = 0.397  # approximate calibrated value

    P_world = np.array([5.0, -20.0, 0.0])
    P_cam = R @ (P_world - C)
    s = P_cam[2]
    diam_px = K * fx / s
    u = camera["cx"] + fx * P_cam[0] / s
    v = camera["cy"] + fx * P_cam[1] / s

    row = {
        "bbox_x1": u - diam_px / 2,
        "bbox_y1": v - diam_px / 2,
        "bbox_x2": u + diam_px / 2,
        "bbox_y2": v + diam_px / 2,
        "bbox_w_px": diam_px,
        "bbox_h_px": diam_px,
        "x_field_z0": P_world[0],
        "y_field_z0": P_world[1],
        "on_ground": True,
        "confidence": 0.9,
    }
    df = pd.DataFrame([row])
    xyz, _ = reconstruct_3d(df, camera, K)
    assert abs(xyz[0, 2] - 0.0) < 0.01, f"Expected z≈0, got {xyz[0,2]:.4f}"
