# Internal grading rubric (don't share with candidate)

## Signal quality (50%)

### Calibration (15%)
- ✅ Uses `on_ground` rows to fit whatever scaling they need.
- ✅ Explicit about the relationship between bbox size and distance from
  camera (similar triangles / focal length argument).
- ❌ Global constant that ignores per-frame distance-from-camera.
- ❌ Uses all rows for calibration instead of filtering to `on_ground=True`.

### z trajectory shape (20%)
- Does z look qualitatively right when matched against the video?
- Aerial moments in the clip (watch for crosses, long balls, bouncing) should
  produce visible z > 0 spikes.
- Ground rolling moments should hover near 0.
- Subjective call — use the video, not just the CSV.

### Aerial event detection (15%)
- Thresholds (0.5 m, 0.3 s) applied correctly.
- Not spammy: no per-frame events, short dropouts bridged sensibly.
- Peak z and peak t correspond to real maxima, not noise.
- Reports `event_id` monotonically and consistently.

## Engineering (30%)

### Code structure (10%)
- Named functions, not a 300-line `main()`.
- Reasonable module separation: calibration, projection, event detection,
  I/O.
- No copy-pasted blocks where a loop or function would do.

### Tests (10%)
- At least one meaningful test on non-trivial logic (event detection,
  calibration, or projection math).
- Tests don't just assert existence — they check numerical behaviour.

### Reproducibility (10%)
- `README.md` with exact install + run commands.
- `requirements.txt` pinned or at least specified.
- Running their commands on a fresh checkout produces `out/` matching what
  they submitted.

## Communication (20%)

### Report quality (15%)
- Names the method in one sentence (e.g., "bbox size → camera distance via
  similar triangles, intersected with homography ray").
- Lists ≥ 3 assumptions explicitly.
- Lists ≥ 3 failure modes.
- Writes in complete sentences. No bullet-point poems.

### What they'd do next (5%)
- Concrete. "Ballistic fit" is concrete. "Better model" is not.
- Shows they know what they don't know.

## Green flags (add 5% each, cap at +15%)

- Fits a ballistic (parabolic) model to z(t) within aerial events and
  validates g ≈ 9.8 m/s².
- Notices that bbox size alone is ambiguous (small-near vs big-far) and
  handles the disambiguation explicitly.
- Smoothing with an explicit justification ("bbox noise is Gaussian with σ ≈
  X pixels, corresponds to σ ≈ Y m in z; use a window of Z frames").
- Flags partially-occluded-ball frames as low-`z_confidence`.
- Reports *negative* results: cases where their method fails and why.

## Red flags (disqualifying)

- Trains an ML model (the task says not to).
- Ignores `on_ground` entirely.
- Hardcodes the ball's known-airborne timestamps from the video.
- No tests, no README, or their code doesn't run.

## Scoring

| Band | Score | Action |
|------|-------|--------|
| Excellent | 90+ | Fast-track to team interview |
| Strong | 75–89 | Advance to team interview |
| Borderline | 60–74 | Discuss in calibration meeting |
| Below bar | < 60 | Politely decline |

## Calibration notes

This is a genuinely hard problem for a junior. We expect:
- Most candidates will use bbox size alone (ok).
- Strong candidates will combine bbox size with the camera ray constraint.
- Very few will attempt a ballistic fit — that's a top-5% signal.
- Almost no one will get perfect z numbers. That's fine. We're grading
  **approach and reasoning**, not absolute accuracy.
