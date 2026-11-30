"""Headless checks for core.py: run with `python test_core.py`."""

import os
import tempfile

import numpy as np
from PIL import Image

import core


def make_bands(n=3, w=64, h=48):
    y, x = np.mgrid[0:h, 0:w]
    return [(x + y + 40.0 * i).astype(np.float64) for i in range(n)]


def test_load_bands_multiband_array():
    arr = np.zeros((12, 10, 3))
    arr[..., 0] = np.arange(120).reshape(12, 10)          # ramp
    arr[..., 1] = 128.0
    arr[..., 2] = np.arange(120).reshape(12, 10) / 2.0
    bands = core.load_bands([arr])
    assert len(bands) == 3, "multiband array should split into 3 bands"
    assert all(b.shape == (12, 10) for b in bands)
    assert bands[0].dtype == np.uint8
    assert bands[0].min() == 0 and bands[0].max() == 255, "ramp should span 0-255"


def test_load_bands_files_and_default_size():
    d = tempfile.mkdtemp(prefix="diagram_test_")
    p1 = os.path.join(d, "a.png")
    p2 = os.path.join(d, "b.tif")
    Image.fromarray((np.random.default_rng(1).random((20, 16)) * 255).astype(np.uint8)).save(p1)
    Image.new("RGB", (8, 6)).save(p2)
    bands = core.load_bands([p1, p2])
    # 1 band from the single-band png + 3 from the RGB tif, resized to first band's size
    assert len(bands) == 4
    assert all(b.shape == (20, 16) for b in bands)
    bands2 = core.load_bands([p1, p2], size=(32, 32))
    assert all(b.shape == (32, 32) for b in bands2)


def test_load_bands_respects_explicit_size():
    bands = core.load_bands([make_bands(1)[0]], size=(10, 7))
    assert bands[0].shape == (7, 10)  # (w, h) -> numpy (h, w)


def test_spacing_errors():
    bands = make_bands(4)
    try:
        core.render(bands, z=20, canvas_size=(64, 48))  # d = 48 - 60 < 0
        raise AssertionError("expected LayerStackError")
    except core.LayerStackError:
        pass
    try:
        core.render(bands, z=10, d=100, canvas_size=(64, 48))  # spacing < z
        raise AssertionError("expected LayerStackError")
    except core.LayerStackError:
        pass


def test_spacing_values():
    assert core.compute_spacing(3, 48, 10) == (10.0, 28.0)
    assert core.compute_spacing(3, 48, 10, layer_height=28) == (10.0, 28.0)
    assert core.compute_spacing(1, 48, 10) == (10.0, 48.0)
    assert core.compute_spacing(1, 48, 10, layer_height=30) == (0.0, 30.0)


def test_geometry_and_corners():
    bands = make_bands(3)
    image, corners = core.render(bands, z=10, canvas_size=(64, 48), mid_left=1 / 3, mid_right=2 / 3)
    assert image.size == (64, 48) and image.mode == "RGBA"
    assert len(corners) == 3
    top0 = corners[0]["top"]
    assert abs(top0[0] - 64 * 2 / 3) < 1e-9 and top0[1] == 0.0
    bottom2 = corners[2]["bottom"]
    assert abs(bottom2[0] - 64 / 3) < 1e-9 and abs(bottom2[1] - (2 * 10 + 28)) < 1e-9
    left0 = corners[0]["left"]
    assert left0 == (0.0, 14.0)
    right0 = corners[0]["right"]
    assert right0 == (64.0, 14.0)
    return image


def test_render_pixels():
    image, _ = core.render(make_bands(3), z=10, canvas_size=(64, 48))
    a = np.asarray(image)[..., 3]
    assert a[0, 0] <= 8, "top-left canvas corner should be transparent"
    assert a[14, 32] == 255, "center of layer 0's diamond should be opaque"
    assert a[34, 32] == 255, "center of layer 2's diamond should be opaque"


def test_single_layer_coverage_area():
    # one layer fills the whole canvas height: diamond area = W*d/2
    image, _ = core.render(make_bands(1), z=10, canvas_size=(64, 48))
    a = np.asarray(image)[..., 3].astype(np.float64) / 255.0
    expected = 64 * 48 / 2
    assert abs(a.sum() - expected) < 0.02 * expected, f"coverage {a.sum():.1f} vs {expected:.1f}"


def test_outline_and_custom_mids():
    base, _ = core.render(make_bands(3), z=10, canvas_size=(64, 48))
    outlined, corners = core.render(
        make_bands(3), z=10, canvas_size=(64, 48), outline=True, mid_left=0.25, mid_right=0.75
    )
    assert np.asarray(outlined).shape == np.asarray(base).shape
    assert abs(corners[0]["top"][0] - 0.75 * 64) < 1e-9
    assert abs(corners[0]["bottom"][0] - 0.25 * 64) < 1e-9


def test_load_bands_float_tiff_fallback():
    """Reproduce the reported case: a 4-band float32 TIFF Pillow cannot read."""
    import tifffile

    d = tempfile.mkdtemp(prefix="diagram_test_")
    h, w = 12, 10
    arr = np.zeros((h, w, 4), np.float32)
    for c in range(4):
        arr[..., c] = np.arange(h * w).reshape(h, w) * (1.0 + c)
    path = os.path.join(d, "float4.tif")
    with tifffile.TiffWriter(path) as tw:
        tw.write(arr, photometric="minisblack", planarconfig="contig",
                 extrasamples=["unspecified"] * 3)

    bands = core.load_bands([path])
    assert len(bands) == 4, f"expected 4 bands, got {len(bands)}"
    assert all(b.shape == (h, w) for b in bands)
    assert all(b.dtype == np.uint8 for b in bands)
    # band order preserved: channel 3 has the widest ramp, so the last
    # stretched band should still cover the full 0-255 range
    assert bands[3].min() == 0 and bands[3].max() == 255


def test_load_bands_float_tiff_planar_and_multipage():
    import tifffile

    d = tempfile.mkdtemp(prefix="diagram_test_")
    # planar float64, 3 bands
    planar = np.zeros((3, 8, 6), np.float64)
    for c in range(3):
        planar[c] = c * 1000.0 + np.arange(48).reshape(8, 6)
    p_path = os.path.join(d, "planar.tif")
    tifffile.imwrite(p_path, planar, photometric="rgb", planarconfig="separate")
    bands = core.load_bands([p_path])
    assert len(bands) == 3 and all(b.shape == (8, 6) for b in bands)

    # two pages, each 2-band float32 -> 4 bands in page-then-channel order
    pages = [np.zeros((8, 6, 2), np.float32) for _ in range(2)]
    for p, page in enumerate(pages):
        for c in range(2):
            page[..., c] = p * 10.0 + c + np.arange(48).reshape(8, 6)
    m_path = os.path.join(d, "multipage.tif")
    with tifffile.TiffWriter(m_path) as tw:
        for page in pages:
            tw.write(page, photometric="minisblack", planarconfig="contig",
                     extrasamples=["unspecified"])
    bands = core.load_bands([m_path])
    assert len(bands) == 4 and all(b.shape == (8, 6) for b in bands)
    # the first page's channels come first; page 0 ch 0 is the lowest-value band
    assert bands[0].min() <= bands[3].min()


def _write_float4_tiff(path, h=8, w=6, bands=4):
    """Write a GDAL-style multiband float32 TIFF that Pillow cannot read."""
    import tifffile

    arr = np.zeros((h, w, bands), np.float32)
    for c in range(bands):
        arr[..., c] = c + np.arange(h * w).reshape(h, w) * 0.1
    with tifffile.TiffWriter(path) as tw:
        tw.write(arr, photometric="minisblack", planarconfig="contig",
                 extrasamples=["unspecified"] * (bands - 1))
    return path


def test_probe_file():
    import tifffile

    d = tempfile.mkdtemp(prefix="diagram_test_")
    good_png = os.path.join(d, "a.png")
    Image.new("L", (5, 5)).save(good_png)
    assert core.probe_file(good_png) == {
        "reader": "pillow", "frames": 1, "bands": 1, "size": (5, 5)
    }

    f_path = _write_float4_tiff(os.path.join(d, "f.tif"))
    info = core.probe_file(f_path)
    assert info["reader"] == "tifffile" and info["frames"] == 1, info
    assert info["bands"] == 4 and info["size"] == (6, 8), info

    bad = os.path.join(d, "bad.tif")
    with open(bad, "wb") as fh:
        fh.write(b"not a tiff at all")
    try:
        core.probe_file(bad)
        raise AssertionError("expected probe_file to fail on garbage")
    except Exception as exc:
        assert str(exc)  # the error message must be non-empty for the GUI


def test_probe_band_count_matches_load_bands():
    """probe_file's band count must equal what load_bands actually yields."""
    import tifffile

    d = tempfile.mkdtemp(prefix="diagram_test_")

    rgb_png = os.path.join(d, "rgb.png")
    Image.new("RGB", (4, 3)).save(rgb_png)

    rgba_png = os.path.join(d, "rgba.png")
    Image.new("RGBA", (4, 3)).save(rgba_png)

    f4 = _write_float4_tiff(os.path.join(d, "float4.tif"))

    planar = os.path.join(d, "planar.tif")
    tifffile.imwrite(planar, np.zeros((3, 8, 6), np.float64),
                     photometric="rgb", planarconfig="separate")

    multipage = os.path.join(d, "multipage.tif")
    with tifffile.TiffWriter(multipage) as tw:
        for _ in range(2):
            tw.write(np.zeros((8, 6, 2), np.float32), photometric="minisblack",
                     planarconfig="contig", extrasamples=["unspecified"])

    for path in (rgb_png, rgba_png, f4, planar, multipage):
        probed = core.probe_file(path)["bands"]
        loaded = len(core.load_bands([path]))
        assert probed == loaded, f"{os.path.basename(path)}: probe says {probed}, load gives {loaded}"


def test_ramp_lut():
    lut = core.ramp_lut("gray")
    assert lut.shape == (256, 3) and lut.dtype == np.uint8
    assert (lut[:, 0] == np.arange(256)).all(), "gray ramp must be the identity"
    hot = core.ramp_lut("hot")
    assert tuple(hot[0]) == (0, 0, 0) and tuple(hot[255]) == (255, 255, 255)
    assert (np.diff(hot[:, 0].astype(int)) >= 0).all(), "hot red channel must not decrease"
    try:
        core.ramp_lut("nope")
        raise AssertionError("expected ValueError for unknown ramp")
    except ValueError:
        pass


def _plateau_band(w=64, h=48):
    """Band of 0 / 128 / 255 columns; 2-98 stretch keeps values, so the
    whole center third is exactly 128 regardless of subpixel sampling."""
    band = np.zeros((h, w), np.float64)
    band[:, w // 3 : 2 * w // 3] = 128.0
    band[:, 2 * w // 3 :] = 255.0
    return core._stretch(band, 2, 98)


def test_render_color_ramp():
    band = _plateau_band()
    image, _ = core.render([band], z=10, canvas_size=(64, 48), ramps=["hot"])
    arr = np.asarray(image)
    # the diamond center lies on the plateau, so the color is exactly hot(128)
    got = arr[24, 32]
    expected = core.ramp_lut("hot")[128]
    assert got[3] == 255, got
    assert np.all(np.abs(got[:3].astype(int) - expected.astype(int)) <= 2), (got, expected)
    # a constant-high band must map to the ramp's bright end, not white
    bright = np.full((48, 64), 220, np.uint8)
    image, _ = core.render([bright], z=10, canvas_size=(64, 48), ramps=["hot"])
    got = np.asarray(image)[24, 32]
    assert np.all(np.abs(got[:3].astype(int) - core.ramp_lut("hot")[220].astype(int)) <= 2), got


def test_render_opacity():
    band = _plateau_band()
    image, _ = core.render([band], z=10, canvas_size=(64, 48), opacities=[0.5])
    arr = np.asarray(image)
    assert arr[24, 32, 3] in (127, 128), arr[24, 32]

    image, _ = core.render([band], z=10, canvas_size=(64, 48), opacities=[0.0])
    assert np.asarray(image)[..., 3].max() == 0, "a 0-opacity layer must vanish"

    try:
        core.render([band, band], z=10, canvas_size=(64, 48), opacities=[1.0])
        raise AssertionError("expected ValueError for wrong opacities length")
    except ValueError:
        pass
    try:
        core.render([band], z=10, canvas_size=(64, 48), opacities=[1.5])
        raise AssertionError("expected ValueError for out-of-range opacity")
    except ValueError:
        pass
    try:
        core.render([band, band], z=10, canvas_size=(64, 48), ramps=["hot"])
        raise AssertionError("expected ValueError for wrong ramps length")
    except ValueError:
        pass


def test_render_multilayer_styles():
    """Each layer keeps its own ramp and opacity in a multi-layer render."""
    top = _plateau_band()
    bottom = np.full((48, 64), 220, np.uint8)  # constant: hot ramp -> bright orange
    image, _ = core.render(
        [top, bottom], z=10, canvas_size=(64, 48),
        ramps=["gray", "hot"], opacities=[1.0, 0.25],
    )
    arr = np.asarray(image)
    # top layer center (row 19, col 32): opaque gray, exactly 128
    px = arr[19, 32]
    assert px[3] == 255, px
    assert np.all(np.abs(px[:3].astype(int) - 128) <= 2), px
    # a point only inside the bottom layer (row 40, col 24): hot color at 25% alpha
    px = arr[40, 24]
    expected = core.ramp_lut("hot")[220]
    assert abs(int(px[3]) - 64) <= 1, px
    assert np.all(np.abs(px[:3].astype(int) - expected.astype(int)) <= 2), (px, expected)


def test_nodata_masking():
    """No-data pixels: excluded from the stretch, transparent in the render."""
    raw = np.zeros((48, 64), np.float32)
    raw[:, 16:] = np.tile(np.linspace(100.0, 1000.0, 48), (48, 1))

    bands = core.load_bands([raw], nodata=0.0)
    assert isinstance(bands[0], np.ma.MaskedArray)
    mask = np.ma.getmaskarray(bands[0])
    assert mask[:, :16].all() and not mask[:, 16:].any()
    # percentiles come from valid pixels only: the smallest valid value -> 0
    assert bands[0][:, 16:].min() == 0
    # without nodata the zeros drag the low percentile down: same pixel is mid-gray
    plain = core.load_bands([raw])[0]
    assert not isinstance(plain, np.ma.MaskedArray)
    assert plain[:, 16].min() > 10

    # masked pixels render transparent, valid ones opaque
    image, _ = core.render(bands, z=10, canvas_size=(64, 48))
    a = np.asarray(image)[..., 3]
    assert a[24, 8] <= 8, "no-data region must be transparent"
    assert a[24, 32] == 255, "valid region must be opaque"

    # the mask survives resizing (nearest neighbor keeps the boundary crisp)
    bands = core.load_bands([raw], size=(32, 24), nodata=0.0)
    assert bands[0].shape == (24, 32)
    mask = np.ma.getmaskarray(bands[0])
    assert mask[:, :8].all() and not mask[:, 8:].any()


def test_nan_pixels_are_nodata():
    """NaN/inf pixels are always treated as no-data, even without nodata."""
    raw = np.linspace(1.0, 255.0, 48 * 64).reshape(48, 64).astype(np.float32)
    raw[:, :16] = np.nan
    bands = core.load_bands([raw])
    assert isinstance(bands[0], np.ma.MaskedArray)
    mask = np.ma.getmaskarray(bands[0])
    assert mask[:, :16].all() and not mask[:, 16:].any()
    image, _ = core.render(bands, z=10, canvas_size=(64, 48))
    a = np.asarray(image)[..., 3]
    assert a[24, 8] <= 8 and a[24, 32] == 255


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for test in tests:
        try:
            test()
            print(f"PASS {test.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {test.__name__}: {exc}")
    print(f"{len(tests) - failed}/{len(tests)} tests passed")
    raise SystemExit(1 if failed else 0)
