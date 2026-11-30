"""Core rendering engine for layered raster diagrams.

Turns a stack of raster bands into a single RGBA image where every band is
drawn as a tilted, diamond-shaped layer (exploded-stack view).

Pipeline (see goals.txt):
    1. LOAD     - split inputs into 2-D bands, stretch to 0-255, resize
    2. SPACING  - vertical gap between layers / projected layer height
    3. GEOMETRY - map each band's corners onto a diamond
    4. RENDER   - perspective warp (bilinear, antialiased) and composite
    5. OUTPUT   - RGBA image plus each layer's diamond corners
"""

from __future__ import annotations

from typing import Iterable, Optional, Sequence

import numpy as np
from PIL import Image, ImageDraw

__all__ = [
    "LayerStackError",
    "RAMPS",
    "load_bands",
    "compute_spacing",
    "layer_corners",
    "probe_file",
    "ramp_lut",
    "render",
]


class LayerStackError(ValueError):
    """Raised when the layers cannot fit the canvas with the given gap."""


# --------------------------------------------------------------------------
# 1. LOAD
# --------------------------------------------------------------------------

_ALPHA_MODES = ("RGBA", "LA", "PA", "RGBa", "La")


def _frame_bands(frame: Image.Image):
    """Yield the individual 2-D bands of a single PIL frame as float arrays."""
    frame.load()
    if frame.mode == "P":
        frame = frame.convert("RGBA" if "transparency" in frame.info else "RGB")
    bands = frame.split()
    if frame.mode in _ALPHA_MODES:
        bands = bands[:-1]  # the alpha channel is not a data layer
    for band in bands:
        arr = np.asarray(band)
        if arr.ndim == 2:
            yield arr.astype(np.float32)
        else:
            for c in range(arr.shape[-1]):
                yield arr[..., c].astype(np.float32)


def _tifffile_pages(arr: np.ndarray, axes: str):
    """Normalize a tifffile array to pages of shape (H, W); yield each page."""
    axes = axes.upper()
    y, x = axes.index("Y"), axes.index("X")
    other = tuple(i for i, a in enumerate(axes) if a not in ("Y", "X"))
    arr = np.transpose(arr, other + (y, x))
    pages = arr.reshape((-1,) + arr.shape[-2:])
    for page in pages:
        yield page.astype(np.float32)


def _tifffile_bands(path):
    """Read a TIFF with tifffile (float and other modes Pillow rejects).

    Handles contiguous, planar, and multi-page layouts: every channel of
    every page is yielded as one band, in file order.
    """
    try:
        import tifffile
    except ImportError:
        raise ValueError(
            f"{path}: not readable by Pillow, and tifffile is not installed "
            f"(pip install tifffile)"
        )
    with tifffile.TiffFile(path) as tif:
        for series in tif.series:
            axes = series.axes or "YX"
            if "Y" not in axes or "X" not in axes:
                raise ValueError(f"{path}: unsupported tifffile axes {axes!r}")
            yield from _tifffile_pages(series.asarray(), axes)


def _pil_file_bands(path):
    """Read every frame and band of a file with PIL; raises on any failure."""
    bands = []
    img = Image.open(path)
    try:
        for idx in range(getattr(img, "n_frames", 1)):
            if idx:
                img.seek(idx)
            bands.extend(_frame_bands(img))
    finally:
        img.close()
    return bands


def probe_file(path):
    """Cheaply inspect a file without loading pixel data.

    Returns {"reader": "pillow" | "tifffile", "frames": n, "bands": n,
    "size": (width, height)}, or raises the first reader's error.
    "bands" is the number of 2-D bands load_bands would produce for this
    file (all channels of all pages, alpha channels excluded). Multi-page
    files are only checked at metadata level; per-frame modes are assumed
    to match the first frame.
    """
    try:
        img = Image.open(path)
        try:
            frames = getattr(img, "n_frames", 1)
            if img.mode == "P":
                per_frame = 4 if "transparency" in img.info else 3
            elif img.mode in _ALPHA_MODES:
                per_frame = max(len(img.getbands()) - 1, 0)
            else:
                per_frame = len(img.getbands())
            return {
                "reader": "pillow",
                "frames": frames,
                "bands": frames * per_frame,
                "size": img.size,
            }
        finally:
            img.close()
    except Exception as pil_exc:
        try:
            import tifffile  # noqa: F401
        except ImportError:
            raise pil_exc
        try:
            with tifffile.TiffFile(path) as tif:
                bands = 0
                size = None
                for series in tif.series:
                    axes = (series.axes or "YX").upper()
                    if "Y" in axes and "X" in axes:
                        shape = series.shape
                        rest = [shape[i] for i, a in enumerate(axes) if a not in ("Y", "X")]
                        bands += int(np.prod(rest)) if rest else 1
                        if size is None:
                            size = (int(shape[axes.index("X")]), int(shape[axes.index("Y")]))
                if size is None:
                    raise pil_exc
                return {
                    "reader": "tifffile",
                    "frames": len(tif.pages),
                    "bands": bands,
                    "size": size,
                }
        except Exception:
            raise pil_exc


def _input_bands(obj):
    """Yield raw float bands from one input: path, PIL image, or numpy array."""
    if isinstance(obj, np.ndarray):
        arr = obj
        if arr.ndim == 2:
            yield arr.astype(np.float32)
        elif arr.ndim == 3:
            for c in range(arr.shape[-1]):
                yield arr[..., c].astype(np.float32)
        else:
            raise ValueError(f"array input must be 2-D or 3-D, got shape {arr.shape}")
        return
    if isinstance(obj, Image.Image):
        img = obj
        for idx in range(getattr(img, "n_frames", 1)):
            if idx:
                img.seek(idx)
            yield from _frame_bands(img)
        return
    try:
        bands = _pil_file_bands(obj)
    except Exception:
        # Pillow could not read this file anywhere along the way
        # (e.g. float32 multiband TIFFs); try tifffile instead.
        bands = list(_tifffile_bands(obj))
    yield from bands


def _stretch(band: np.ndarray, low: float, high: float) -> np.ndarray:
    """Stretch a band to 0-255 using the low-high percentile range.

    For masked arrays the percentiles come from valid pixels only; masked
    pixels come out as 0 (their transparency is carried by the mask).
    """
    if isinstance(band, np.ma.MaskedArray):
        valid, filled = band.compressed(), band.filled(0)
    else:
        valid, filled = band, band
    if valid.size == 0:
        return np.zeros(filled.shape, np.uint8)
    lo, hi = np.percentile(valid, (low, high))
    if not (np.isfinite(lo) and np.isfinite(hi)) or hi <= lo:
        return np.zeros(filled.shape, np.uint8)
    scaled = np.clip((filled - lo) / (hi - lo), 0.0, 1.0)
    return (scaled * 255.0).astype(np.uint8)


def load_bands(
    inputs: Sequence,
    size: Optional[tuple] = None,
    low: float = 2.0,
    high: float = 98.0,
    nodata: Optional[float] = None,
) -> list:
    """Split inputs into individual stretched, resized 2-D uint8 bands.

    inputs : any mix of file paths, PIL images, or numpy arrays
             (multiband inputs contribute one band per channel, in order)
    size   : (w, h) every band is resized to; defaults to the first band's size
    low, high : percentile range used for the display stretch
    nodata : pixels equal to this value are excluded from the stretch and
             rendered transparent; NaN/inf pixels are always treated as
             no-data. Bands containing invalid pixels are returned as numpy
             masked arrays.
    """
    if not inputs:
        raise ValueError("no input layers given")
    stretched = []  # (uint8 color, invalid mask or None)
    for obj in inputs:
        for raw in _input_bands(obj):
            valid = np.isfinite(raw)
            if nodata is not None:
                valid = valid & (raw != nodata)
            if valid.all():
                stretched.append((_stretch(raw, low, high), None))
            else:
                invalid = ~valid
                stretched.append((_stretch(np.ma.MaskedArray(raw, invalid), low, high), invalid))
    if not stretched:
        raise ValueError("inputs contained no bands")
    if size is None:
        h, w = stretched[0][0].shape
        size = (w, h)
    w, h = int(size[0]), int(size[1])
    if w < 2 or h < 2:
        raise ValueError(f"band size too small: {size}")
    out = []
    for color, invalid in stretched:
        if color.shape != (h, w):
            color = np.asarray(Image.fromarray(color).resize((w, h), Image.BILINEAR))
            if invalid is not None:
                # nearest-neighbor resize keeps the no-data boundary crisp
                mask_img = Image.fromarray((~invalid).astype(np.uint8) * 255)
                invalid = np.asarray(mask_img.resize((w, h), Image.NEAREST)) <= 127
        if invalid is None:
            out.append(color)
        else:
            out.append(np.ma.MaskedArray(color, invalid))
    return out


# --------------------------------------------------------------------------
# 2. SPACING
# --------------------------------------------------------------------------

def compute_spacing(n, canvas_h, gap_z, layer_height=None, min_layer_height=1.0):
    """Return (spacing, layer_height d) for n layers on a canvas_h tall canvas.

    gap_z        : minimum vertical gap between layers, in pixels
    layer_height : projected height d of one tilted layer (optional)
    """
    if n < 1:
        raise ValueError("need at least one layer")
    if layer_height is None:
        spacing = float(gap_z)
        d = canvas_h - (n - 1) * spacing
        if d < min_layer_height:
            raise LayerStackError(
                f"too many layers for this gap: {n} layers with z={gap_z:g} px "
                f"leave only {d:g} px of layer height on a {canvas_h:g} px canvas"
            )
    else:
        d = float(layer_height)
        if n == 1:
            spacing = 0.0  # a single layer has no gaps, so z does not apply
        else:
            spacing = (canvas_h - d) / (n - 1)
            if spacing < gap_z:
                raise LayerStackError(
                    f"too many layers for this gap: {n} layers of height {d:g} px "
                    f"give a spacing of {spacing:g} px, below z={gap_z:g} px"
                )
    return spacing, d


# --------------------------------------------------------------------------
# 3. GEOMETRY
# --------------------------------------------------------------------------

def layer_corners(i, spacing, d, canvas_w, mid_left=1 / 3, mid_right=2 / 3):
    """Diamond corners for layer i (i = 0 is the top of the stack).

    Returns {"top": (x, y), "right": (x, y), "bottom": (x, y), "left": (x, y)}.
    The band's corners map: (0,0)->top, (w,0)->right, (w,h)->bottom, (0,h)->left.
    """
    y = i * spacing
    return {
        "top": (mid_right * canvas_w, y),
        "right": (float(canvas_w), y + d / 2),
        "bottom": (mid_left * canvas_w, y + d),
        "left": (0.0, y + d / 2),
    }


def _homography(dst, src):
    """Solve the 8-unknown homography mapping dst points -> src points."""
    A, b = [], []
    for (X, Y), (x, y) in zip(dst, src):
        A.append([X, Y, 1, 0, 0, 0, -X * x, -Y * x])
        b.append(x)
        A.append([0, 0, 0, X, Y, 1, -X * y, -Y * y])
        b.append(y)
    try:
        return np.linalg.solve(np.array(A, float), np.array(b, float))
    except np.linalg.LinAlgError:
        raise ValueError("degenerate diamond geometry (check mid_left / mid_right)")


# --------------------------------------------------------------------------
# COLOR RAMPS
# --------------------------------------------------------------------------

# Each ramp is a list of RGB stops, from the band's darkest to brightest
# stretched value. Bands are grayscale; a ramp maps them to display colors.
RAMPS = {
    "gray": ((0, 0, 0), (255, 255, 255)),
    "hot": ((0, 0, 0), (255, 0, 0), (255, 255, 0), (255, 255, 255)),
    "cool": ((10, 10, 80), (60, 120, 255), (220, 240, 255)),
    "viridis": ((68, 1, 84), (59, 82, 139), (33, 145, 140), (94, 201, 98), (253, 231, 37)),
    "green": ((0, 20, 10), (40, 180, 90), (235, 255, 240)),
    "red": ((30, 0, 0), (230, 30, 30), (255, 235, 235)),
}


def ramp_lut(name: str = "gray") -> np.ndarray:
    """Build a 256-entry RGB lookup table for a named color ramp."""
    try:
        stops = np.asarray(RAMPS[name], np.float64)
    except KeyError:
        raise ValueError(f"unknown color ramp {name!r}; available: {', '.join(RAMPS)}")
    t = np.linspace(0.0, 1.0, 256)
    pos = np.linspace(0.0, 1.0, len(stops))
    lut = np.stack([np.interp(t, pos, stops[:, c]) for c in range(3)], axis=1)
    return np.clip(np.round(lut), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------
# 4. RENDER
# --------------------------------------------------------------------------

def _warp_band(band, corners, canvas_w, canvas_h):
    """Warp one band onto its diamond; returns (x0, y0, x1, y1, rgba) or None.

    Bilinear sampling; alpha is a 1-px-wide box-filter coverage ramp so the
    diamond edges come out antialiased. Fully transparent outside the diamond.
    """
    h, w = band.shape
    if isinstance(band, np.ma.MaskedArray):
        valid01 = (~np.ma.getmaskarray(band)).astype(np.float32)
        band = np.asarray(band.filled(0))
    else:
        valid01 = None
    dst = (corners["top"], corners["right"], corners["bottom"], corners["left"])
    src = ((0.0, 0.0), (float(w), 0.0), (float(w), float(h)), (0.0, float(h)))
    a, b, c, d_, e, f, g, k = _homography(dst, src)

    x0 = max(int(np.floor(min(p[0] for p in dst))), 0)
    x1 = min(int(np.ceil(max(p[0] for p in dst))), canvas_w - 1)
    y0 = max(int(np.floor(min(p[1] for p in dst))), 0)
    y1 = min(int(np.ceil(max(p[1] for p in dst))), canvas_h - 1)
    if x1 < x0 or y1 < y0:
        return None

    xs = np.arange(x0, x1 + 1) + 0.5  # sample at pixel centers
    ys = np.arange(y0, y1 + 1) + 0.5
    X, Y = np.meshgrid(xs, ys)
    Xf, Yf = X.ravel(), Y.ravel()

    den = g * Xf + k * Yf + 1.0
    SX = (a * Xf + b * Yf + c) / den
    SY = (d_ * Xf + e * Yf + f) / den

    # bilinear color sample (indices clamped inside the band)
    SXc = np.clip(SX, 0.0, w - 1.0)
    SYc = np.clip(SY, 0.0, h - 1.0)
    ix = np.minimum(np.floor(SXc).astype(np.intp), w - 2)
    iy = np.minimum(np.floor(SYc).astype(np.intp), h - 2)
    fx = SXc - ix
    fy = SYc - iy

    def bilinear(arr):
        return (
            arr[iy, ix] * (1 - fx) * (1 - fy)
            + arr[iy, ix + 1] * fx * (1 - fy)
            + arr[iy + 1, ix] * (1 - fx) * fy
            + arr[iy + 1, ix + 1] * fx * fy
        )

    color = bilinear(band)

    # coverage: fraction of the pixel footprint inside the source rectangle
    cov_x = np.clip(np.minimum(SX + 0.5, w) - np.maximum(SX - 0.5, 0.0), 0.0, 1.0)
    cov_y = np.clip(np.minimum(SY + 0.5, h) - np.maximum(SY - 0.5, 0.0), 0.0, 1.0)
    alpha = cov_x * cov_y * 255.0
    if valid01 is not None:  # no-data pixels stay fully transparent
        alpha = alpha * bilinear(valid01)

    region = np.empty((Xf.size, 4), np.uint8)
    region[:, 0] = region[:, 1] = region[:, 2] = np.clip(np.round(color), 0, 255)
    region[:, 3] = np.round(alpha)
    return x0, y0, x1, y1, region.reshape(y1 - y0 + 1, x1 - x0 + 1, 4)


def render(
    bands: Sequence,
    z: float,
    d: Optional[float] = None,
    canvas_size: Optional[tuple] = None,
    mid_left: float = 1 / 3,
    mid_right: float = 2 / 3,
    outline: bool = False,
    outline_color: tuple = (0, 0, 0),
    ramps: Optional[Sequence] = None,
    opacities: Optional[Sequence] = None,
):
    """Render the layered diagram.

    bands       : list of 2-D uint8 arrays (see load_bands), band 0 on top
    z           : minimum vertical gap between layers, in pixels
    d           : projected height of one tilted layer (optional)
    canvas_size : (W, H) of the output; defaults to the bands' size
    mid_left, mid_right : x-positions of the diamond's bottom / top corners,
                          as fractions of W
    ramps       : one color-ramp name per layer (see RAMPS); None = all gray
    opacities   : one value in [0, 1] per layer; None = all opaque. Layer
                  alpha (including the antialiased edge) is scaled by it.
                  Outlines are drawn afterwards and stay fully opaque.

    Returns (PIL RGBA image, list of per-layer corner dicts).
    """
    if not bands:
        raise ValueError("no bands to render")
    h, w = bands[0].shape
    if canvas_size is None:
        canvas_size = (w, h)
    W, H = int(canvas_size[0]), int(canvas_size[1])
    if W < 2 or H < 2:
        raise ValueError(f"canvas size too small: {canvas_size}")

    n = len(bands)
    if ramps is not None and len(ramps) != n:
        raise ValueError(f"ramps needs one entry per layer ({n}), got {len(ramps)}")
    if opacities is not None and len(opacities) != n:
        raise ValueError(f"opacities needs one entry per layer ({n}), got {len(opacities)}")

    spacing, d = compute_spacing(n, H, z, d)
    corners = [layer_corners(i, spacing, d, W, mid_left, mid_right) for i in range(n)]

    canvas = np.zeros((H, W, 4), np.float32)
    for i in range(n - 1, -1, -1):  # bottom of the stack first, top layer last
        res = _warp_band(bands[i], corners[i], W, H)
        if res is None:
            continue
        x0, y0, x1, y1, region = res

        lut = ramp_lut(ramps[i] if ramps is not None else "gray")
        region[..., :3] = lut[region[..., 0]]
        if opacities is not None:
            opacity = float(opacities[i])
            if not 0.0 <= opacity <= 1.0:
                raise ValueError(f"opacity for layer {i} must be in [0, 1], got {opacity}")
            region[..., 3] = np.round(region[..., 3].astype(np.float32) * opacity).astype(np.uint8)

        if outline:
            im = Image.fromarray(region)
            pts = [
                (corners[i][k][0] - x0, corners[i][k][1] - y0)
                for k in ("top", "right", "bottom", "left")
            ]
            ImageDraw.Draw(im).line(
                pts + [pts[0]], fill=tuple(outline_color) + (255,), width=1
            )
            region = np.asarray(im)

        sub = canvas[y0 : y1 + 1, x0 : x1 + 1]
        la = region[..., 3].astype(np.float32) / 255.0
        ca = sub[..., 3] / 255.0
        a_out = la + ca * (1.0 - la)
        rgb = (
            region[..., :3].astype(np.float32) * la[..., None]
            + sub[..., :3] * ca[..., None] * (1.0 - la[..., None])
        )
        nz = a_out > 0
        rgb[nz] /= a_out[nz, None]
        sub[..., :3] = rgb
        sub[..., 3] = a_out * 255.0

    out = np.clip(np.round(canvas), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGBA"), corners
