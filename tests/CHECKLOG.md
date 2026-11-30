# Check log

Short record of each unique verification run. Do not re-log identical repeats.

- 2026-11-30: Core engine checks (load/split/stretch/resize, spacing errors and
  values, diamond corners, alpha coverage, outline). `python test_core.py` —
  9/9 passed (later 13/13 with new tests).
- 2026-11-30: End-to-end render from real files (RGB TIFF + PNG, 4 bands
  total) with corners and alpha statistics checked. Script run via
  `PYTHONPATH=. python /tmp/e2e_check.py` — output 256x640 RGBA, corners exact.
- 2026-11-30: GUI smoke test (build app, demo stack, render, save) —
  `PYTHONPATH=. python /tmp/gui_smoke.py` — rendered 256x256, 5 layers.
- 2026-11-30: 4-band float32 TIFF (GDAL-style, tifffile-written) loads and
  renders through the GUI after adding the tifffile fallback.
  `PYTHONPATH=. python /tmp/gui_float_check.py` — 4 bands, 0-255 stretched.
- 2026-11-30: probe_file band counts match load_bands for RGB/RGBA PNG, 4-band
  float32, planar float64, and 2x2-band multipage TIFFs. `python test_core.py`
  (test_probe_band_count_matches_load_bands) — passed.
- 2026-11-30: GUI per-band splitting (4-band TIFF -> 4 entries), removal of a
  single band, drag reorder, and band-to-render order verified by pixel
  brightness at each top layer's diamond center.
  `python tests/test_gui_smoke.py` — passed.
- 2026-11-30: Color ramps and per-layer opacity. ramp_lut endpoints/identity,
  hot ramp at a plateau-band diamond center vs LUT, 50%/0% opacity alpha,
  per-layer ramp+opacity in a 2-layer render, and length/range validation.
  `python test_core.py` (17/17) — passed. Also GUI "Apply to selected" style
  flow with hot ramp at 50% opacity, center alpha 128, other layers opaque.
  `python tests/test_gui_smoke.py` — passed.
- 2026-11-30: No-data filtering and compact GUI layout. nodata=0 band: mask
  correct, stretch percentiles from valid pixels only (min valid == 0 vs >10
  without nodata), no-data region transparent in render, mask survives
  nearest-neighbor resize; NaN pixels masked even without nodata.
  `python test_core.py` (19/19) — passed. GUI: no-data field turns a
  constant-value band fully transparent, gradient layer keeps its 50% alpha,
  "100x80" size entry drives render size. `python tests/test_gui_smoke.py` —
  passed.
- 2026-11-30: Consolidated end-to-end scenario: GDAL-style 4-band float32 TIFF
  with a no-data rectangle, loaded with nodata=0 and resized; layers reordered
  ([3,0,1,2]), styled (hot/viridis/cool/gray, one at 60%), rendered with d=200
  and outline. Spec spacing math, no-data transparency, hot(0) collapse of a
  constant band, and 60% alpha (153) all verified at layer centers.
  `python /tmp/final_check.py` — passed (256x900 RGBA).
