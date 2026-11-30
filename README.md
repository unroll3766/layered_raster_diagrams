# Layered Raster Diagrams

Renders a stack of raster bands as an exploded-stack diagram: every band is
warped onto a tilted diamond and the diamonds are stacked with a vertical gap.
See `goals.txt` for the full specification.

## Run

```bash
conda activate raster_diagrams
python app.py            # launch the GUI
python app.py a.tif b.png  # pre-load layer files
```

Dependencies: `numpy` and `pillow`; `tifffile` (optional) is used as a
fallback for TIFFs Pillow cannot read, such as float32 multiband rasters.
Install with `pip install tifffile` if you load geospatial TIFFs.

## GUI

- **Layers**: add raster files; multiband and multi-page inputs are split
  into one layer per band (a 4-band TIFF becomes 4 entries, e.g.
  `a.tiff — band 2`). Drag entries in the list to reorder, or use Move
  up / Move down; Remove deletes individual bands. Layer 0 renders at the
  top of the stack.
- **Geometry**: gap `z` (required), optional layer height `d`, and
  `mid_left` / `mid_right` (fractions like `1/3`, default `1/3` and `2/3`).
- **Sizes**: band size and canvas size as `WIDTHxHEIGHT` (e.g. `512x512`);
  blank band size = first band's size, blank canvas = same as band size.
- **Display**: percentile stretch limits (default 2-98), a no-data value
  (e.g. `0`; blank = none — pixels equal to it are excluded from the
  stretch and rendered transparent, as are NaN/inf pixels always), and an
  optional diamond outline.
- **Per-layer style**: select layer entries, pick a color ramp (gray, hot,
  cool, viridis, green, red) and an opacity percentage, then "Apply to
  selected". Styled entries show a `[ramp, opacity]` suffix in the list;
  new entries default to gray at 100%.
- The preview shows the RGBA result; layer diamond corners are listed below
  it for placing labels. **Save PNG** writes the rendered image.
- **Demo stack** generates five synthetic bands to try without data.

## Library use

```python
import core

bands = core.load_bands(["a.tif", "b.png"], size=(512, 512), nodata=0.0)
image, corners = core.render(bands, z=20, mid_left=1/3, mid_right=2/3,
                             ramps=["hot", "viridis"], opacities=[1.0, 0.5])
image.save("diagram.png")
```

`load_bands` accepts `nodata`: pixels equal to it (and any NaN/inf) are
excluded from the percentile stretch and returned as masked arrays, which
`render` draws fully transparent. `ramps` and `opacities` are optional
per-layer lists (one entry per band, `None` for all-gray / fully opaque).
Ramps are defined in `core.RAMPS`; `core.ramp_lut(name)` returns the
256-entry RGB lookup table.

## Tests

```bash
python test_core.py
```
