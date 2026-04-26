# Ball Height (z) Estimation — Report

## Method

The estimator uses **bounding-box apparent diameter → camera-z depth via similar
triangles, intersected with the per-pixel camera ray to recover a 3D world point**.

### Step 1 — Calibrate effective ball-size constant K

For each `on_ground=True` frame the ball is at z = 0, so the exact camera-z depth
`s` is computable from the camera intrinsics and the known ground position.  The
similar-triangles relationship gives:

    s = K * fx / diam_px   =>   K_i = s_i * diam_px_i / fx

Crucially, `s` is computed from the **bbox-center ray** (not from the
homography-projected field position `x_field_z0`), so that calibration and
estimation use the same geometric model and ground frames reconstruct to z ≈ 0 by
construction.  The final K is the IQR-filtered median across the 250 valid ground
frames; this is robust to noisy or partially occluded detections.  K ≈ 0.40 m
(larger than the physical ball diameter of 0.22 m because the detector's bounding
box has systematic padding).

### Step 2 — Back-project each frame to a 3D world point

    r_cam = [(u - cx)/fx, (v - cy)/fy, 1]   (bbox-center ray in camera space)
    s     = K * fx / diam_px                 (camera-z depth from similar triangles)
    P_cam = s * r_cam
    P_world = R^T @ P_cam + C               (camera.json R and C)

`z = P_world[2]` is the ball height above the pitch in metres.  `x` and `y`
differ from `x_field_z0`, `y_field_z0` exactly when the ball is airborne: the
raw field projection assumes z = 0 and therefore misplaces the ball behind the
true position along the camera ray.

### Step 3 — Suppress bbox noise

Bounding-box pixel noise of roughly ±0.5 px propagates to ±1.8 m per-frame z
noise (see Smoothing justification below).  A Savitzky-Golay filter (window = 11
frames, polynomial order = 2) reduces this to ≈ 0.54 m without over-smoothing
genuine aerial spikes (which typically hold high z for several seconds).

`on_ground=True` frames are forced to z = 0 before smoothing so that labeled
ground contact does not bleed into the aerial detector.

### Step 4 — Detect aerial events

Frames are classified as airborne when smoothed z > 0.5 m.  Runs shorter than
0.3 s are discarded to reject single-frame detection noise.  Gaps of ≤ 3 frames
within an otherwise airborne run are bridged (detector dropout during flight is
common).

---

## Assumptions

1. **Constant effective ball diameter K.** The ball's apparent pixel size is
   modelled with a single scene-wide constant K, calibrated from ground frames.
   In reality K may vary by image region due to lens distortion or detector
   boundary effects.

2. **Ground plane is at z = 0.** The pitch is flat and horizontal at z = 0 in
   the field coordinate system.  Undulations or camera calibration error would
   violate this.

3. **Single ball in frame.** The detector tracks exactly one ball per frame; a
   second ball (e.g., a training exercise with multiple balls) would corrupt K
   through mismatched size/depth pairs.

4. **Pinhole camera model applies.** Lens distortion is assumed negligible.  The
   observed 1–3-pixel discrepancy between the camera.json reprojection and the
   production homography suggests mild residual distortion that is not corrected.

5. **Bbox center = ball center projected.** We treat the bbox centroid as the
   projection of the ball center.  Partially occluded or merged detections
   violate this assumption and raise z_confidence accordingly.

---

## Failure Modes

**1. Systematic negative z on far-side plays.**  When the ball is near one goal
(depth ≈ 85–100 m from the camera), the bbox spans only 5–6 pixels.  A
half-pixel detector jitter causes a 10 % depth error, placing the reconstructed
ball below the pitch (z < 0).  This is the dominant failure mode in the second
half of the clip (t > 50 s) where most reconstructed z values are −2 to −5 m.
The events are correctly not reported as aerial because z < 0.5 m.

**2. Long merged aerial events.** When multiple aerial touches happen in rapid
succession without the detector returning z to near zero between them (because
no `on_ground=True` label is present), the event detector may report a single
long event (e.g., event 8: 11 s duration at t = 19–30 s) rather than several
shorter ones.  Adding a physics prior—requiring z to drop at least briefly to
near zero between kicks—would segment them.

**3. False positives at on_ground → unlabeled transitions.** Immediately after a
block of `on_ground=True` frames (which are forced to z = 0), unlabeled frames
whose reconstruction gives z = 0.5–1.5 m can trigger short events.  These are
ambiguous: they may be genuine near-ground touches or bbox noise at boundaries.

**4. Ballistic fit does not recover g ≈ 9.8 m/s².** The z noise (σ ≈ 0.5 m
after smoothing) prevents reliable gravity recovery from short events (< 30
frames ≈ 1 s).  The per-event z trajectory is too flat and noisy to constrain a
quadratic; fitted g values range from near 0 to > 200 m/s².  Only events longer
than about 2 s with peak z > 3 m would be expected to yield plausible g estimates.

**5. Camera panning / zoom changes.** If the broadcast camera pans or zooms
across the clip, the single calibrated K breaks down.  The camera is assumed
fixed and calibrated in camera.json.

---

## Smoothing Justification

Bbox pixel noise of σ_px ≈ 0.5 px (sub-pixel detector outputs) propagates to:

    σ_z ≈ σ_px * (K * fx / diam_px²) * ray_world_z
         ≈ 0.5 * (0.40 * 1162 / 6.5²) * 0.26 ≈ 1.8 m / frame

A Savitzky-Golay filter with W = 11 frames reduces uncorrelated noise by ≈ √11 ≈
3.3, giving σ_z_smooth ≈ 0.54 m.  A larger window (W = 21) would further reduce
noise but would smear the leading edge of a kick by ≈ 0.35 s.  W = 11 is a
pragmatic compromise: the smoothed noise is well below typical aerial heights
(3–8 m in this clip) while preserving the onset and landing of each event.

---

## What I Would Do With More Time

**Kalman smoother with physics dynamics.** A Kalman filter on (x, y, z, vx, vy,
vz) with a ballistic motion model (constant vx, vy; vz decremented by g per step)
would propagate uncertainty forward across detection gaps and enforce physically
plausible trajectories.  This would eliminate the negative-z artifacts and
enable reliable g recovery.

**Distance-stratified K calibration.** Fit K separately for near (s < 60 m) and
far (s > 80 m) depth ranges and apply bilinear interpolation.  The on_ground
sample at depth 40–60 m shows a lower K median than at 70–80 m, suggesting the
detector's bounding box is slightly distance-dependent.

**Segmentation of merged events.** Within a reported event, fit piecewise
parabolas and segment at trajectory inflection points (peak z followed by a
local minimum) to recover individual throws.

**Use the homography as a cross-check.** For ground frames, the error between
the bbox-derived (x, y) and the homography (x_field_z0, y_field_z0) is a direct
measurement of z-projection bias.  Fitting that error as a function of field
position would yield a data-driven correction map for the first two failure modes.
