"""Tests for src/events.py — aerial event detection."""
import numpy as np
import pandas as pd
import pytest

from src.events import _bridge_gaps, detect_aerial_events, fit_ballistic


def _make_ball3d(z_series, fps=29.0):
    """Construct a minimal ball_3d DataFrame from a z array."""
    n = len(z_series)
    t = np.arange(n) / fps
    return pd.DataFrame(
        {
            "frame_idx": np.arange(n),
            "t_sec": t,
            "x": np.zeros(n),
            "y": np.zeros(n),
            "z": z_series,
            "z_confidence": np.ones(n),
        }
    )


# ---------------------------------------------------------------------------
# _bridge_gaps
# ---------------------------------------------------------------------------


def test_bridge_gaps_fills_short_gap():
    above = np.array([1, 1, 0, 0, 1, 1])
    result = _bridge_gaps(above, max_gap=2)
    assert list(result) == [1, 1, 1, 1, 1, 1]


def test_bridge_gaps_does_not_fill_long_gap():
    above = np.array([1, 1, 0, 0, 0, 1, 1])
    result = _bridge_gaps(above, max_gap=2)
    assert list(result) == [1, 1, 0, 0, 0, 1, 1]


def test_bridge_gaps_no_fill_at_boundary():
    # Gap at the start (no left flank of 1s) should not be filled.
    above = np.array([0, 0, 1, 1])
    result = _bridge_gaps(above, max_gap=3)
    assert result[0] == 0 and result[1] == 0


# ---------------------------------------------------------------------------
# detect_aerial_events — basic cases
# ---------------------------------------------------------------------------


def test_no_events_when_all_ground():
    z = np.zeros(100)
    df = _make_ball3d(z)
    events = detect_aerial_events(df)
    assert len(events) == 0


def test_single_event_detected():
    z = np.zeros(100)
    z[30:60] = 2.0  # 30 frames ≈ 1.03 s at 29 fps — well above threshold
    df = _make_ball3d(z)
    events = detect_aerial_events(df)
    assert len(events) == 1
    assert events.iloc[0]["peak_z_m"] == pytest.approx(2.0)


def test_short_spike_rejected():
    z = np.zeros(100)
    z[50:55] = 2.0  # 5 frames ≈ 0.17 s < 0.3 s minimum
    df = _make_ball3d(z)
    events = detect_aerial_events(df)
    assert len(events) == 0, "Short spike should be rejected"


def test_two_separate_events():
    z = np.zeros(200)
    z[20:50] = 3.0   # ~1 s event
    z[120:160] = 4.0  # ~1.4 s event
    df = _make_ball3d(z)
    events = detect_aerial_events(df)
    assert len(events) == 2
    assert events.iloc[0]["peak_z_m"] == pytest.approx(3.0)
    assert events.iloc[1]["peak_z_m"] == pytest.approx(4.0)


def test_event_id_monotone():
    z = np.zeros(300)
    z[20:50] = 2.0
    z[120:160] = 3.0
    z[220:260] = 1.0
    df = _make_ball3d(z)
    events = detect_aerial_events(df)
    assert list(events["event_id"]) == list(range(len(events)))


def test_gap_bridging_merges_close_events():
    """A 2-frame dip between two aerial runs should be bridged into one event."""
    z = np.zeros(100)
    z[20:40] = 2.0
    z[40:42] = 0.0  # 2-frame gap
    z[42:60] = 2.0
    df = _make_ball3d(z)
    events = detect_aerial_events(df, gap_bridge_frames=3)
    assert len(events) == 1, "Gap should be bridged into a single event"


def test_peak_time_and_z_correct():
    z = np.zeros(100)
    z[30:60] = 1.0
    z[45] = 5.0  # single peak
    df = _make_ball3d(z)
    events = detect_aerial_events(df)
    assert len(events) == 1
    ev = events.iloc[0]
    assert ev["peak_z_m"] == pytest.approx(5.0)
    assert ev["peak_t_sec"] == pytest.approx(df["t_sec"].iloc[45])


def test_duration_reported_correctly():
    fps = 29.0
    z = np.zeros(200)
    z[10:50] = 2.0  # 40 frames
    df = _make_ball3d(z, fps=fps)
    events = detect_aerial_events(df)
    assert len(events) == 1
    expected_duration = df["t_sec"].iloc[49] - df["t_sec"].iloc[10]
    assert events.iloc[0]["duration_s"] == pytest.approx(expected_duration, abs=1e-4)


# ---------------------------------------------------------------------------
# fit_ballistic
# ---------------------------------------------------------------------------


def test_ballistic_fit_recovers_gravity():
    """
    Synthetic parabolic trajectory z(t) = 5 + 8t - 0.5*9.8*t^2 should yield
    g_fitted ≈ 9.8 m/s².
    """
    fps = 29.0
    t = np.arange(50) / fps
    g_true = 9.8
    z = 5 + 8 * t - 0.5 * g_true * t**2
    df = _make_ball3d(z, fps=fps)
    df["t_sec"] = t  # overwrite to match range
    result = fit_ballistic(df, t_start=t[0], t_end=t[-1])
    assert result is not None
    assert abs(result["g_fitted"] - g_true) < 0.1, (
        f"Expected g≈9.8, got {result['g_fitted']:.3f}"
    )
    assert result["residual_std"] < 0.01  # near-perfect fit


def test_ballistic_fit_returns_none_for_short_segment():
    fps = 29.0
    t = np.arange(4) / fps
    df = _make_ball3d(np.ones(4), fps=fps)
    result = fit_ballistic(df, t_start=0, t_end=t[-1])
    assert result is None
