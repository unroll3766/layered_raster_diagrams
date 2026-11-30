#!/usr/bin/env python3
"""Tkinter GUI for layered raster diagrams.

Renders a stack of raster bands as an exploded-stack diagram: every band is
warped onto a tilted diamond and the diamonds are stacked with a vertical gap
(see goals.txt for the full specification).

Run with:
    python app.py [layer1.tif layer2.png ...]

Dependencies: numpy, Pillow (tkinter is part of the Python distribution).
"""

from __future__ import annotations

import os
import re
import sys
import tempfile
from fractions import Fraction

import numpy as np
from PIL import Image, ImageFilter, ImageTk
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import core

PREVIEW_MAX = (880, 560)

FILETYPES = [
    ("Raster images", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.gif *.webp *.ppm"),
    ("All files", "*.*"),
]


def _demo_files() -> list:
    """Write a small stack of distinct single-band PNGs and return the paths."""
    size = 256
    y, x = np.mgrid[0:size, 0:size].astype(np.float64)
    bands = []
    for i in range(5):
        t = i / 4.0
        if i % 4 == 0:
            band = 255 * (x + y) / (2 * size)
        elif i % 4 == 1:
            band = 255 * (np.sin(x / size * 6 * np.pi + t * 3) * 0.5 + 0.5)
        elif i % 4 == 2:
            cx, cy = size * (0.3 + 0.4 * t), size * 0.5
            band = 255 * np.exp(-(((x - cx) ** 2 + (y - cy) ** 2) / (2 * (size / 5) ** 2)))
        else:
            rng = np.random.default_rng(100 + i)
            noise = Image.fromarray((rng.random((size, size)) * 255).astype(np.uint8))
            band = np.asarray(noise.filter(ImageFilter.GaussianBlur(9))).astype(np.float64)
        bands.append(np.clip(band, 0, 255).astype(np.uint8))
    directory = tempfile.mkdtemp(prefix="diagram_demo_")
    paths = []
    for i, band in enumerate(bands):
        path = os.path.join(directory, f"demo_band_{i}.png")
        Image.fromarray(band).save(path)
        paths.append(path)
    return paths


class DiagramApp(tk.Tk):
    def __init__(self, initial_layers=()):
        super().__init__()
        self.title("Layered Raster Diagrams")
        self.geometry("1180x760")
        self.minsize(860, 520)

        self.layers = []  # per-band entries: {"path", "band", "label", "error"}
        self.result_image = None
        self.corners = []
        self._photo = None
        self._press_index = None
        self._press_y = 0
        self._dragging = False

        self._build_ui()
        self._add_paths(p for p in initial_layers if os.path.exists(p))
        self._refresh_layer_list()

    # ------------------------------------------------------------------ UI

    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        left = ttk.Frame(self, padding=8)
        left.grid(row=0, column=0, sticky="nsw")
        left.columnconfigure(0, weight=1)

        # -- layers ------------------------------------------------------
        layers = ttk.LabelFrame(left, text="Layers (band order)", padding=6)
        layers.grid(row=0, column=0, sticky="nsew")
        layers.columnconfigure(0, weight=1)
        layers.rowconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)

        self.layer_list = tk.Listbox(layers, selectmode=tk.EXTENDED, width=34, height=6)
        self.layer_list.grid(row=0, column=0, columnspan=4, sticky="nsew")
        self.layer_list.bind("<ButtonPress-1>", self._on_press)
        self.layer_list.bind("<B1-Motion>", self._on_drag)
        self.layer_list.bind("<ButtonRelease-1>", self._on_release)
        scrollbar = ttk.Scrollbar(layers, orient=tk.VERTICAL, command=self.layer_list.yview)
        self.layer_list.config(yscrollcommand=scrollbar.set)
        scrollbar.grid(row=0, column=4, sticky="ns")
        for col in range(4):
            layers.columnconfigure(col, weight=1, uniform="layerbtn")

        ttk.Button(layers, text="Add files…", command=self._add_files).grid(
            row=1, column=0, columnspan=2, sticky="ew", pady=(6, 0))
        ttk.Button(layers, text="Remove", command=self._remove_selected).grid(
            row=1, column=2, sticky="ew", pady=(6, 0))
        ttk.Button(layers, text="Demo stack", command=self._demo).grid(
            row=1, column=3, sticky="ew", pady=(6, 0))
        ttk.Button(layers, text="Move ↑", command=lambda: self._move_selected(-1)).grid(
            row=2, column=0, sticky="ew", pady=(6, 0))
        ttk.Button(layers, text="Move ↓", command=lambda: self._move_selected(1)).grid(
            row=2, column=1, sticky="ew", pady=(6, 0))
        ttk.Button(layers, text="Apply to selected", command=self._apply_layer_style).grid(
            row=2, column=2, columnspan=2, sticky="ew", pady=(6, 0))

        # per-layer style: applied to the currently selected entries
        style = ttk.Frame(layers)
        style.grid(row=3, column=0, columnspan=4, sticky="ew", pady=(8, 0))
        ttk.Label(style, text="Ramp:").pack(side="left")
        self.ramp_var = tk.StringVar(value="gray")
        ttk.Combobox(
            style, textvariable=self.ramp_var, values=list(core.RAMPS),
            state="readonly", width=10,
        ).pack(side="left", padx=(2, 8))
        ttk.Label(style, text="Opacity %:").pack(side="left")
        self.opacity_var = tk.StringVar(value="100")
        ttk.Spinbox(
            style, from_=0, to=100, increment=5, textvariable=self.opacity_var, width=5
        ).pack(side="left", padx=(2, 0))

        # -- parameters --------------------------------------------------
        def entry(parent, row, col, label, width=9, default=""):
            ttk.Label(parent, text=label).grid(row=row, column=col, sticky="w", pady=1)
            var = tk.StringVar(value=default)
            ttk.Entry(parent, textvariable=var, width=width).grid(
                row=row, column=col + 1, sticky="e", pady=1)
            return var

        geo = ttk.LabelFrame(left, text="Geometry", padding=6)
        geo.grid(row=1, column=0, sticky="ew", pady=(8, 0))
        self.e_z = entry(geo, 0, 0, "Gap z (px):", default="24")
        self.e_d = entry(geo, 0, 2, "Layer height d:")
        self.e_ml = entry(geo, 1, 0, "mid_left:", default="1/3")
        self.e_mr = entry(geo, 1, 2, "mid_right:", default="2/3")

        sizes = ttk.LabelFrame(left, text="Sizes (blank = default, e.g. 512x512)", padding=6)
        sizes.grid(row=2, column=0, sticky="ew", pady=8)
        self.e_size = entry(sizes, 0, 0, "Band w×h:")
        self.e_canvas = entry(sizes, 0, 2, "Canvas W×H:")

        disp = ttk.LabelFrame(left, text="Display", padding=6)
        disp.grid(row=3, column=0, sticky="ew")
        self.e_low = entry(disp, 0, 0, "Stretch %:", default="2")
        self.e_high = entry(disp, 0, 2, "to:", default="98")
        self.e_nd = entry(disp, 1, 0, "No-data:")
        self.outline_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(disp, text="Outline diamonds", variable=self.outline_var).grid(
            row=1, column=2, columnspan=2, sticky="w", pady=(4, 0)
        )

        buttons = ttk.Frame(left)
        buttons.grid(row=4, column=0, sticky="ew", pady=(10, 2))
        buttons.columnconfigure(0, weight=1)
        buttons.columnconfigure(1, weight=1)
        self.render_btn = ttk.Button(buttons, text="Render", command=self._render)
        self.render_btn.grid(row=0, column=0, sticky="ew")
        self.save_btn = ttk.Button(buttons, text="Save PNG…", command=self._save, state=tk.DISABLED)
        self.save_btn.grid(row=0, column=1, sticky="ew", padx=(6, 0))

        # -- preview -----------------------------------------------------
        right = ttk.Frame(self, padding=(0, 8, 8, 8))
        right.grid(row=0, column=1, sticky="nsew")
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)

        self.preview = tk.Label(right, bg="#2e2e2e")
        self.preview.grid(row=0, column=0, sticky="nsew", padx=4, pady=(0, 6))

        corners_frame = ttk.LabelFrame(right, text="Layer corners (top, right, bottom, left)", padding=6)
        corners_frame.grid(row=1, column=0, sticky="ew")
        corners_frame.columnconfigure(0, weight=1)
        self.corners_text = tk.Text(corners_frame, height=6, wrap=tk.NONE, state=tk.DISABLED, font=("TkFixedFont", 9))
        self.corners_text.grid(row=0, column=0, sticky="ew")
        ttk.Scrollbar(corners_frame, orient=tk.HORIZONTAL, command=self.corners_text.xview).grid(
            row=1, column=0, sticky="ew"
        )
        self.corners_text.config(xscrollcommand=corners_frame.grid_slaves(row=1, column=0)[0].set)

        self.status = ttk.Label(self, anchor="w", relief="sunken", padding=(6, 2))
        self.status.grid(row=1, column=0, columnspan=2, sticky="ew")

    # ------------------------------------------------------- helpers

    def _set_status(self, text):
        self.status.config(text=text)

    def _add_paths(self, paths):
        """Expand each file into one layer entry per band, in file order."""
        for path in paths:
            try:
                info = core.probe_file(path)
            except Exception as exc:
                # keep the file listed so the user sees why it is unusable
                self.layers.append({"path": path, "band": 0, "label": None, "error": str(exc)})
                self._set_status(f"{path}: {exc}")
                continue
            base = os.path.basename(path)
            for band in range(info["bands"]):
                label = base if info["bands"] == 1 else f"{base} — band {band + 1}"
                self.layers.append(
                    {"path": path, "band": band, "label": label, "error": None,
                     "ramp": "gray", "opacity": 1.0}
                )

    def _refresh_layer_list(self):
        self.layer_list.delete(0, tk.END)
        for layer in self.layers:
            if layer["error"] is not None:
                short = layer["error"].strip().replace("\n", " ")
                if len(short) > 60:
                    short = short[:57] + "..."
                name = os.path.basename(layer["path"])
                self.layer_list.insert(tk.END, f"{name}  (unreadable: {short})")
            else:
                extras = []
                if layer.get("ramp", "gray") != "gray":
                    extras.append(layer["ramp"])
                if layer.get("opacity", 1.0) != 1.0:
                    extras.append(f"{layer['opacity'] * 100:g}%")
                line = layer["label"] + (f"  [{', '.join(extras)}]" if extras else "")
                self.layer_list.insert(tk.END, line)

    def _apply_layer_style(self):
        selected = self.layer_list.curselection()
        if not selected:
            self._set_status("select layer entries first, then apply the style")
            return
        ramp = self.ramp_var.get()
        if ramp not in core.RAMPS:
            self._set_status(f"unknown ramp {ramp!r}")
            return
        try:
            percent = float(self.opacity_var.get())
        except ValueError:
            self._set_status(f"opacity must be a number, got {self.opacity_var.get()!r}")
            return
        if not 0 <= percent <= 100:
            self._set_status("opacity must be between 0 and 100 %")
            return
        for idx in selected:
            self.layers[idx]["ramp"] = ramp
            self.layers[idx]["opacity"] = percent / 100.0
        self._refresh_layer_list()
        for idx in selected:  # restore selection (refresh clears it)
            self.layer_list.selection_set(idx)
        self._set_status(f"Applied ramp '{ramp}' at {percent:g}% to {len(selected)} layer(s)")

    # ------------------------------------------------------- drag reorder

    def _on_press(self, event):
        self._press_index = self.layer_list.nearest(event.y)
        self._press_y = event.y
        self._dragging = False

    def _on_drag(self, event):
        if self._press_index is None or not self.layers:
            return
        if not self._dragging:
            if abs(event.y - self._press_y) < 5:
                return
            self._dragging = True
        target = self.layer_list.nearest(event.y)
        if target != self._press_index and 0 <= target < len(self.layers):
            self.layers.insert(target, self.layers.pop(self._press_index))
            self._press_index = target
            self._refresh_layer_list()
            self.layer_list.selection_clear(0, tk.END)
            self.layer_list.selection_set(target)
        return "break"  # keep default drag-select from fighting the reorder

    def _on_release(self, event):
        self._press_index = None
        self._dragging = False

    def _selected_indices(self):
        return sorted(self.layer_list.curselection(), reverse=True)

    # ------------------------------------------------------- layer actions

    def _add_files(self):
        paths = filedialog.askopenfilenames(title="Add layer files", filetypes=FILETYPES)
        if paths:
            self._add_paths(paths)
            self._refresh_layer_list()

    def _remove_selected(self):
        for idx in self._selected_indices():
            del self.layers[idx]
        self._refresh_layer_list()

    def _move_selected(self, delta):
        indices = sorted(self.layer_list.curselection())
        if not indices:
            return
        selection = []
        for idx in indices:
            new = idx + delta
            if 0 <= new < len(self.layers):
                self.layers[idx], self.layers[new] = self.layers[new], self.layers[idx]
                selection.append(new)
        self._refresh_layer_list()
        for new in selection:
            self.layer_list.selection_set(new)

    def _demo(self):
        self.layers = []
        self._add_paths(_demo_files())
        self._refresh_layer_list()
        self._set_status(f"Loaded demo stack ({len(self.layers)} bands)")

    # ------------------------------------------------------- parsing

    def _opt_int(self, var, name):
        text = var.get().strip()
        if not text:
            return None
        try:
            value = int(float(text))
        except ValueError:
            raise ValueError(f"{name} must be an integer, got {text!r}")
        if value < 2:
            raise ValueError(f"{name} must be at least 2")
        return value

    def _opt_float(self, var, name):
        text = var.get().strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            raise ValueError(f"{name} must be a number, got {text!r}")

    def _opt_fraction(self, var, name, default):
        text = var.get().strip()
        if not text:
            return default
        try:
            return float(Fraction(text))
        except ValueError:
            raise ValueError(f"{name} must be a number or fraction like 1/3, got {text!r}")

    def _opt_size(self, var, name):
        """Parse a WIDTHxHEIGHT entry (x, ×, comma, star, or space separated)."""
        text = var.get().strip().lower().replace("×", "x")
        if not text:
            return None
        parts = re.split(r"[x,\s*]+", text)
        if len(parts) != 2 or not all(p.isdigit() for p in parts):
            raise ValueError(f"{name} must look like WIDTHxHEIGHT, got {text!r}")
        w, h = int(parts[0]), int(parts[1])
        if w < 2 or h < 2:
            raise ValueError(f"{name} must be at least 2x2")
        return (w, h)

    # ------------------------------------------------------- render / save

    def _render(self):
        try:
            if not self.layers:
                raise ValueError("add at least one layer file first")
            for layer in self.layers:
                if layer["error"] is not None:
                    raise ValueError(f"{layer['error']}")
            size = self._opt_size(self.e_size, "band size")
            canvas = self._opt_size(self.e_canvas, "canvas size")
            z = self._opt_float(self.e_z, "z")
            if z is None:
                raise ValueError("gap z is required")
            d = self._opt_float(self.e_d, "d")
            if d is not None and d < 1:
                raise ValueError("layer height d must be at least 1")
            mid_left = self._opt_fraction(self.e_ml, "mid_left", 1 / 3)
            mid_right = self._opt_fraction(self.e_mr, "mid_right", 2 / 3)
            low = self._opt_float(self.e_low, "stretch low") or 2.0
            high = self._opt_float(self.e_high, "stretch high") or 98.0
            if not 0 <= low < high <= 100:
                raise ValueError("stretch percentiles must satisfy 0 <= low < high <= 100")
            nodata = self._opt_float(self.e_nd, "no-data value")

            if size is None:
                size = core.probe_file(self.layers[0]["path"])["size"]
            file_bands = {}
            for path in dict.fromkeys(layer["path"] for layer in self.layers):
                file_bands[path] = core.load_bands(
                    [path], size=size, low=low, high=high, nodata=nodata
                )
            bands = []
            for layer in self.layers:
                available = file_bands[layer["path"]]
                if layer["band"] >= len(available):
                    raise ValueError(
                        f"{layer['path']} now provides only {len(available)} bands; "
                        f"remove and re-add it"
                    )
                bands.append(available[layer["band"]])
            ramps = [layer.get("ramp", "gray") for layer in self.layers]
            opacities = [layer.get("opacity", 1.0) for layer in self.layers]
            image, corners = core.render(
                bands,
                z=z,
                d=d,
                canvas_size=canvas,
                mid_left=mid_left,
                mid_right=mid_right,
                outline=self.outline_var.get(),
                ramps=ramps,
                opacities=opacities,
            )
        except (core.LayerStackError, ValueError, OSError) as exc:
            messagebox.showerror("Render failed", str(exc))
            self._set_status(f"Render failed: {exc}")
            return

        self.result_image = image
        self.corners = corners
        self._update_preview()
        self._show_corners()
        self.save_btn.config(state=tk.NORMAL)
        self._set_status(
            f"Rendered {len(bands)} bands ({image.width}x{image.height}px, "
            f"spacing {self._spacing_text(len(bands), image.height, z, d)})"
        )

    @staticmethod
    def _spacing_text(n, canvas_h, z, d):
        try:
            spacing, _ = core.compute_spacing(n, canvas_h, z, d)
            return f"{spacing:.1f} px"
        except core.LayerStackError:
            return "?"

    def _update_preview(self):
        image = self.result_image.copy()
        image.thumbnail(PREVIEW_MAX)
        self._photo = ImageTk.PhotoImage(image)
        self.preview.config(image=self._photo, width=image.width, height=image.height)

    def _show_corners(self):
        lines = []
        for i, c in enumerate(self.corners):
            pts = "   ".join(f"{k}=({v[0]:.1f}, {v[1]:.1f})" for k, v in c.items())
            lines.append(f"Layer {i}: {pts}")
        self.corners_text.config(state=tk.NORMAL)
        self.corners_text.delete("1.0", tk.END)
        self.corners_text.insert("1.0", "\n".join(lines))
        self.corners_text.config(state=tk.DISABLED)

    def _save(self):
        if self.result_image is None:
            return
        path = filedialog.asksaveasfilename(
            title="Save diagram",
            defaultextension=".png",
            filetypes=[("PNG image", "*.png")],
        )
        if not path:
            return
        try:
            self.result_image.save(path)
        except OSError as exc:
            messagebox.showerror("Save failed", str(exc))
            return
        self._set_status(f"Saved {path}")


def main(argv=()):
    app = DiagramApp(initial_layers=argv)
    app.mainloop()


if __name__ == "__main__":
    main(sys.argv[1:])
