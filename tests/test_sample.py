"""
Sample test. Your real tests should exercise the non-trivial logic in run.py
(calibration, geometry, event detection).

Delete this file or replace with your own.
"""
import pandas as pd


def test_placeholder():
    # Replace with a real test of your estimate_z or detect_aerial_events logic.
    assert 1 + 1 == 2


def test_input_csv_loads():
    df = pd.read_csv("data/ball_tracking.csv")
    assert len(df) > 0
    for col in ["frame_idx", "t_sec", "x_field_z0", "y_field_z0",
                "bbox_w_px", "on_ground"]:
        assert col in df.columns
