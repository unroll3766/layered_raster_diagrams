"""GUI integration test for per-band layer splitting, drag reorder, and render.

Run with `python tests/test_gui_smoke.py` (needs a display for Tk).
Builds the app, adds a 4-band float32 TIFF, and checks that it expands into
four individually movable/removable layers that render in the right order.
"""

import os
import sys
import tempfile

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as appmod  # noqa: E402

# band contents: constant bands stretch to black, the gradient renders bright
H, W = 80, 100
DATA = np.zeros((H, W, 4), np.float32)
DATA[..., 0] = 5.0
yy, xx = np.mgrid[0:H, 0:W]
DATA[..., 1] = xx / W * 255.0
DATA[..., 2] = 7.0
DATA[..., 3] = 9.0


def make_tiff(directory):
    path = os.path.join(directory, "bands.tif")
    with tifffile.TiffWriter(path) as tw:
        tw.write(DATA, photometric="minisblack", planarconfig="contig",
                 extrasamples=["unspecified"] * 3)
    return path


def layer_center(image, corners):
    c = np.array([list(p) for p in corners.values()])
    return int(c[:, 1].mean()), int(c[:, 0].mean())  # (row, col)


class FakeEvent:
    def __init__(self, y):
        self.y = y


def main():
    directory = tempfile.mkdtemp(prefix="diagram_guitest_")
    path = make_tiff(directory)

    app = appmod.DiagramApp()
    app.update_idletasks()

    # a 4-band file expands into 4 separate layers
    app._add_paths([path])
    app._refresh_layer_list()
    assert len(app.layers) == 4, f"expected 4 layer entries, got {len(app.layers)}"
    assert [e["band"] for e in app.layers] == [0, 1, 2, 3]
    expected = [f"bands.tif — band {i + 1}" for i in range(4)]
    assert [app.layer_list.get(i) for i in range(4)] == expected

    # render: the top layer is band 0 (constant), so its diamond center is dark
    app.e_z.set("10")
    app._render()
    assert len(app.corners) == 4
    row, col = layer_center(app.result_image, app.corners[0])
    px = np.asarray(app.result_image)[row, col]
    assert px[3] == 255 and px[:3].mean() < 20, f"band 0 should render dark, got {px}"

    # remove one entry: only that band disappears
    app.layer_list.selection_set(3)
    app._remove_selected()
    assert [e["band"] for e in app.layers] == [0, 1, 2]

    # drag the gradient band (entry 1) to the top of the stack
    app._press_index = 1                 # the entry being dragged
    app._press_y = 100
    app._on_drag(FakeEvent(0))           # nearest row 0 -> drag to the top
    app._on_release(FakeEvent(0))
    assert [e["band"] for e in app.layers] == [1, 0, 2], [e["band"] for e in app.layers]

    # now the top layer is the gradient band: its diamond center is bright
    app._render()
    assert len(app.corners) == 3
    row, col = layer_center(app.result_image, app.corners[0])
    px = np.asarray(app.result_image)[row, col]
    assert px[3] == 255 and px[:3].mean() > 100, f"gradient band should render bright, got {px}"

    app.destroy()
    print("GUI per-band layer test OK: 4 bands expanded, removed, dragged, rendered")


if __name__ == "__main__":
    main()
