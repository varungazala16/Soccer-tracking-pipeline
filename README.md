# Priori — Ball height (z-coord) estimation take-home

## Quick Start

```bash
pip install -r requirements.txt
python run.py --data data/ --out out/
```

Outputs written to `out/ball_3d.csv` and `out/aerial_events.csv`.  
Run tests with `pytest tests/`.

---

Hi! Thanks for spending time on this. We built this problem from a real open
gap in our soccer-tracking pipeline. You don't need any soccer or computer
vision background to do well — just careful reasoning about data and
geometry.

**Time box**: ~4–6 hours. If you're going past 8 hours, stop and send what you
have plus notes on what you'd have done next. We value clear thinking over
completeness.

---

## Background

Our production pipeline tracks the ball in video and projects its position
onto the field using a homography. For each frame we produce `(x_field, y_field)`
assuming the ball is **on the ground** (z = 0). This works fine when the ball
is rolling, but it's **wrong whenever the ball is airborne**: crosses, long
balls, shots, clearances, passes over defenders. For those moments the
homography places the ball further from the camera than it actually is, which
then breaks downstream analytics (was that a cross or a ground pass? did it
bounce? did the shooter's head contact it?).

We want a per-frame `z` (height above the pitch) so downstream stages can
separate aerial from rolling plays.

## What we give you

`data/` contains:

- **`ball_tracking.csv`** — one row per frame the ball was detected. Columns:
  - `frame_idx` — integer frame counter
  - `t_sec` — timestamp (seconds from clip start)
  - `bbox_x1, bbox_y1, bbox_x2, bbox_y2` — ball bounding box in **pixel**
    coords (image space)
  - `bbox_w_px, bbox_h_px` — bbox width and height in pixels
  - `x_field_z0, y_field_z0` — ball position projected onto the pitch
    **assuming z = 0**, in **metres**, origin at pitch centre
  - `confidence` — ball detector confidence
  - `inside_pitch` — boolean, whether the z=0 projection falls within the
    pitch boundary
  - `on_ground` — **weak label**. `True` when we are confident the ball is on
    the ground (ball is near a player's feet AND moving slowly). Blank
    otherwise. "Blank" does **not** mean airborne — it means unknown.

- **`camera.json`** — pinhole camera calibration:
  - `fx, fy, cx, cy` — intrinsics (pixels)
  - `R` — 3×3 world-to-camera rotation
  - `C` — camera position in world (field) coords, metres
  - `image_width, image_height` — video resolution
  - `notes` — field coordinate convention (pitch centre origin, x along
    touchline, y goal-to-goal, z up)

- **`clip.mp4`** — the source video (~2 min, 29 fps, 1280×720). Use it to
  sanity-check your output visually.

## Your task

Produce **three outputs** in `out/`:

1. **`ball_3d.csv`** — one row per frame you process, with columns:
   `frame_idx, t_sec, x, y, z, z_confidence`
   - `x, y, z` in metres (field coords, pitch centre origin, z up)
   - `z_confidence` ∈ [0, 1] — your estimated reliability for that frame's z

2. **`aerial_events.csv`** — detected airborne segments:
   `event_id, t_start, t_end, duration_s, peak_z_m, peak_t_sec`
   - An aerial event is a contiguous run of frames where `z > 0.5 m`
     sustained for at least **0.3 seconds**. Short single-frame spikes
     should NOT be reported as events.

3. **`REPORT.md`** — max 2 pages. Cover:
   - The method you chose and **why**.
   - Assumptions you made (name them explicitly).
   - Failure modes you observed or expect.
   - What you'd do with more time.

Also include:
- Any code you wrote (`src/` or project root).
- A `README.md` that shows how to install deps and reproduce `out/` in ≤ 2
  commands (e.g. `pip install -r requirements.txt && python run.py`).
- **Tests** for at least the non-trivial logic (calibration, event
  detection). We don't care about 100% coverage — we do care that you've
  thought about what could break.

## Constraints

- **Python 3.11+.** Use any of `numpy`, `pandas`, `scipy`, `opencv-python`.
- **No ML libraries** (no PyTorch, TensorFlow, scikit-learn models).
  Classical geometry and signal processing only.
- **Do NOT** download pre-trained models. The method should be derivable
  from the data and calibration we gave you.

## Hints (optional — ignore if you want to figure it out yourself)

- The ball has roughly constant physical diameter (~22 cm). If you know its
  pixel diameter and the camera intrinsics, you can back out how far from
  the camera it is.
- You have two constraints per frame: bbox size (→ distance from camera)
  and bbox position (→ a ray from the camera through the pixel). Their
  intersection gives a 3D point.
- The `on_ground` rows are gifts. Use them to calibrate whatever scaling
  constants your method needs.
- Bbox widths jitter frame-to-frame; raw per-frame z will be noisy. Think
  about smoothing — but don't over-smooth and lose real aerial spikes.

## What we're evaluating

See `RUBRIC.md` for the full breakdown. Short version: we care most about
(a) clear reasoning in the report, (b) sensible use of the weak labels for
calibration, (c) a method that degrades gracefully on noisy frames, and
(d) code that a teammate can run without us.

**Red flags**: training a neural net, ignoring the `on_ground` labels,
silently dropping frames without saying so, hardcoding magic numbers with
no justification.

## Submission

Zip your whole project and email it back. Please include:
- Source code
- `out/ball_3d.csv`, `out/aerial_events.csv`
- `REPORT.md`
- Your `README.md`
- Tests

That's it. Have fun.
