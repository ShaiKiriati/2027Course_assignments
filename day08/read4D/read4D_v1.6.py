#!/usr/bin/env python3
"""Read4D v1: CPU-only, disk-backed interactive 4D-STEM viewer."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor, CancelledError
from dataclasses import dataclass, replace
import math
from pathlib import Path
import queue
import re
import threading
import warnings

import h5py
import numpy as np
try:
    import hdf5plugin  # noqa: F401 -- registers LZ4 and bitshuffle filters
except ImportError:
    hdf5plugin = None

VERSION = '1.6.0'
LIVE_UPDATE_MS = 120
BLOCK_BYTES = 32 * 1024**2


def natural_key(name):
    return tuple((1, int(p)) if p.isdigit() else (0, p) for p in re.split(r'(\d+)', name))


@dataclass(frozen=True)
class Source:
    path: Path
    kind: str
    keys: tuple[str, ...]
    counts: tuple[int, ...]
    detector_shape: tuple[int, int]
    dtype: np.dtype
    scan_shape: tuple[int, int] | None = None

    @property
    def frames(self):
        return sum(self.counts)

    @property
    def shape(self):
        if self.scan_shape is None:
            raise ValueError('Specify the scan dimensions first.')
        return self.scan_shape + self.detector_shape

    def with_width(self, width):
        if width <= 0 or self.frames % width:
            raise ValueError(f'Scan width must be a positive divisor of {self.frames:,} frames.')
        return replace(self, scan_shape=(self.frames // width, width))

    def blocks(self, f, start, stop, cancel=None):
        """Yield (flat frame index, array of patterns) for [start, stop)."""
        if not 0 <= start <= stop <= self.frames:
            raise IndexError('Frame range outside the dataset.')
        if start == stop:
            return
        batch = max(1, BLOCK_BYTES // (math.prod(self.detector_shape) * max(self.dtype.itemsize, 8)))
        if self.kind == 'cube':
            nx = self.shape[1]
            while start < stop:
                check_cancel(cancel)
                y, x = divmod(start, nx)
                n = min(stop - start, nx - x, batch)
                yield start, f[self.keys[0]][y, x:x+n, :, :]
                start += n
            return
        ends = np.cumsum(self.counts).tolist()
        i = bisect_right(ends, start)
        dataset = None
        while start < stop:
            check_cancel(cancel)
            base = ends[i] - self.counts[i]
            n = min(stop - start, ends[i] - start, batch)
            if dataset is None or start == base:
                dataset = f[self.keys[i]]
            yield start, dataset[start-base:start-base+n, :, :]
            start += n
            if start == ends[i]:
                i += 1


def inspect_source(filename):
    """Recognize tomo4D row files, ARINA master files and plain 4D cubes."""
    path = Path(filename).expanduser().resolve()
    match = re.fullmatch(r'(.+?)(?:_data)?_\d{6}\.(?:h5|hdf5)', path.name, re.I)
    if match:
        for ext in ('.h5', '.hdf5'):
            master = path.with_name(match[1] + '_master' + ext)
            if master.is_file():
                path = master
                break
    with h5py.File(path, 'r') as f:
        if match and path.name == Path(filename).name and '/entry/data/data' in f:
            raise ValueError('Select the matching ARINA master file; it was not found beside this numbered data file.')
        if '/entry/data' in f and isinstance(f['/entry/data'], h5py.Group):
            group = f['/entry/data']
            names = sorted((k for k in group if re.fullmatch(r'data(?:_\d+)?', k)), key=natural_key)
            if names:
                keys = tuple('/entry/data/' + k for k in names)
                datasets = []
                for k in keys:
                    try:
                        datasets.append(f[k])
                    except (KeyError, OSError) as exc:
                        raise ValueError(f'Cannot resolve {k}. Keep the master and all numbered data files together.') from exc
                if len(datasets) == 1 and isinstance(datasets[0], h5py.Dataset) and datasets[0].ndim == 4:
                    return cube_source(path, keys[0], datasets[0])
                return stack_source(path, 'arina', keys, datasets)
        if '/entry/data/data' in f and isinstance(f['/entry/data/data'], h5py.Dataset):
            d = f['/entry/data/data']
            if d.ndim == 3:
                raise ValueError('This looks like a single ARINA data file. Select the matching master file.')
        rows = sorted((k for k in f if k.isdigit()), key=natural_key)
        if rows:
            ds = [f[k] for k in rows]
            if any(isinstance(d, h5py.Dataset) and d.ndim == 4 for d in ds):
                raise ValueError('tomo4D volumes are not supported in v1; select a reconstructed slice.')
            source = stack_source(path, 'tomo4D slice', tuple(rows), ds)
            if any(n != source.counts[0] for n in source.counts):
                raise ValueError('tomo4D rows have inconsistent widths.')
            ids = [int(k) for k in rows]
            if ids != list(range(ids[0], ids[0] + len(ids))):
                raise ValueError('Missing or duplicate tomo4D row numbers.')
            return replace(source, scan_shape=(len(rows), source.counts[0]))
        candidates = []
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.ndim == 4:
                candidates.append(name)
        f.visititems(visit)
        if len(candidates) == 1:
            return cube_source(path, candidates[0], f[candidates[0]])
        if len(candidates) > 1:
            raise ValueError('Multiple 4D datasets found; cannot choose unambiguously.')
        raise ValueError('Unsupported HDF5 layout. Select a tomo4D slice or ARINA master file.')


def stack_source(path, kind, keys, datasets):
    if not datasets or any(not isinstance(d, h5py.Dataset) or d.ndim != 3 for d in datasets):
        raise ValueError(f'{kind}: expected 3D stacks (frames, qy, qx).')
    qshape = tuple(datasets[0].shape[1:])
    dtype = datasets[0].dtype
    if dtype.kind not in 'uif' or any(d.dtype != dtype or tuple(d.shape[1:]) != qshape or min(d.shape) <= 0 for d in datasets):
        raise ValueError('Inconsistent or unsupported diffraction stack shapes or dtypes.')
    return Source(path, kind, keys, tuple(d.shape[0] for d in datasets), qshape, dtype)


def cube_source(path, key, d):
    if d.dtype.kind not in 'uif' or min(d.shape) <= 0:
        raise ValueError('Invalid 4D cube shape or dtype.')
    ny, nx, qy, qx = d.shape
    return Source(path, 'cube', (key,), (ny*nx,), (qy, qx), d.dtype, (ny, nx))


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def detector_mask(shape, cx, cy, inner, outer):
    if not all(math.isfinite(v) for v in (cx, cy, inner, outer)) or not 0 <= inner < outer:
        raise ValueError('Require finite coordinates and 0 <= inner radius < outer radius.')
    yy, xx = np.ogrid[:shape[0], :shape[1]]
    r2 = (xx-cx)**2 + (yy-cy)**2
    return (r2 >= inner**2) & (r2 <= outer**2)


def virtual_image(source, mask, cancel=None, progress=None):
    """Integrate the selected detector pixels at each scan position."""
    if mask.shape != source.detector_shape or not mask.any():
        raise ValueError('The virtual detector contains no diffraction pixels.')
    out = np.empty(source.frames, dtype=np.float64)
    with h5py.File(source.path, 'r') as f:
        for start, block in source.blocks(f, 0, source.frames, cancel):
            n = len(block)
            out[start:start+n] = np.sum(block, axis=(1, 2), where=mask, dtype=np.float64)
            if progress:
                progress((start+n)/source.frames)
    return out.reshape(source.scan_shape)


def average_diffraction(source, roi, cancel=None, progress=None):
    """Average diffraction over integer rectangle (x, y, width, height)."""
    x, y, w, h = roi
    ny, nx = source.scan_shape
    if not (0 <= x < nx and 0 <= y < ny and 1 <= w <= nx-x and 1 <= h <= ny-y):
        raise ValueError('ROI is outside the scan.')
    out = np.zeros(source.detector_shape, dtype=np.float64)
    done = 0
    with h5py.File(source.path, 'r') as f:
        for row in range(y, y+h):
            for _, block in source.blocks(f, row*nx+x, row*nx+x+w, cancel):
                out += np.sum(block, axis=0, dtype=np.float64)
                done += len(block)
                if progress:
                    progress(done/(w*h))
    return out / done


def display_image(data, low=1, high=99.5, gamma=1, brightness=0, contrast=1, mode='Percentile'):
    """Display-only normalization; gamma < 1 brightens midtones."""
    if not all(math.isfinite(v) for v in (low, high, gamma, brightness, contrast)):
        raise ValueError('Display values must be finite.')
    if low >= high or gamma <= 0 or contrast <= 0:
        raise ValueError('Require low < high, gamma > 0 and contrast > 0.')
    finite = np.isfinite(data)
    if mode == 'Percentile':
        if not 0 <= low < high <= 100:
            raise ValueError('Percentiles must be between 0 and 100.')
        if finite.any():
            low, high = np.percentile(data[finite], (low, high))
        else:
            low, high = 0, 1
    elif mode != 'Intensity':
        raise ValueError('Unknown cutoff mode.')
    if high == low and finite.any():
        low, high = float(np.min(data[finite])), float(np.max(data[finite]))
    if high == low:
        normalized = np.full(data.shape, 0.5)
    else:
        normalized = np.clip((data-low)/(high-low), 0, 1)
    normalized = np.clip((normalized-0.5)*contrast+0.5+brightness, 0, 1)**gamma
    return np.where(finite, normalized, np.nan)


def clean_burned_pixels(data, sensitivity=8.0):
    """Replace isolated hot or clearly dead pixels with the local median.

    Operates on the displayed 2D ROI mean, not the source or detector sums.
    Returns (cleaned image, boolean replacement mask). A lower threshold is
    more aggressive; sharp physical diffraction peaks can also be affected.
    """
    if not math.isfinite(sensitivity) or sensitivity <= 0:
        raise ValueError('Pixel-cleaning threshold must be positive and finite.')
    a = np.asarray(data, dtype=np.float64)
    if a.ndim != 2:
        raise ValueError('Pixel cleaning expects a 2D diffraction image.')
    padded = np.pad(np.where(np.isfinite(a), a, np.nan), 1,
                    mode='constant', constant_values=np.nan)
    h, w = a.shape
    neighbors = np.stack([padded[y:y+h, x:x+w]
                          for y in range(3) for x in range(3)
                          if (y, x) != (1, 1)])
    count = np.isfinite(neighbors).sum(axis=0)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        median = np.nanmedian(neighbors, axis=0)
        deviation = np.abs(neighbors - median)
        mad = np.nanmedian(deviation, axis=0)
        largest_deviation = np.nanmax(deviation, axis=0)
        minimum = np.nanmin(neighbors, axis=0)
    # The noise floor avoids flagging ordinary low-count isolated events.
    scale = np.maximum(1.4826 * mad, np.sqrt(np.maximum(np.abs(median), 1.0)))
    residual = a - median
    isolated = np.abs(residual) > 2 * largest_deviation
    hot = residual > sensitivity * scale
    dead = (a == 0) & (minimum > 0) & (-residual > sensitivity * scale)
    mask = np.isfinite(a) & (count >= 3) & isolated & (hot | dead)
    return np.where(mask, median, a), mask


def create_demo(filename):
    """Small deterministic synthetic tomo4D slice, no experimental data."""
    rng = np.random.default_rng(42)
    ny, nx, qy, qx = 40, 56, 64, 64
    yy, xx = np.mgrid[:qy, :qx]
    rr = np.hypot(xx-31.5, yy-31.5)
    central = 45*np.exp(-rr**2/18)
    ring = 7*np.exp(-(rr-17)**2/7)
    spots = sum(20*np.exp(-((xx-31.5-dx)**2+(yy-31.5-dy)**2)/3) for dx, dy in [(14, 8), (-14, -8), (8, -14), (-8, 14)])
    with h5py.File(filename, 'x') as f:
        for y in range(ny):
            row = []
            for x in range(nx):
                inclusion = ((x-28)/15)**2+((y-20)/12)**2 < 1
                pattern = central*(0.6 if inclusion else 1.0) + ring*(2 if inclusion else 0.7) + spots*(1 if x>28 and inclusion else 0) + 0.3
                row.append(rng.poisson(pattern).astype(np.uint16))
            f.create_dataset(f'{y:04}', data=np.stack(row), compression='gzip')


class Read4DApp:
    def __init__(self, root):
        import tkinter as tk
        from tkinter import ttk, filedialog, messagebox, simpledialog
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        from matplotlib.patches import Circle, Rectangle
        self.tk, self.ttk = tk, ttk
        self.dialog, self.msg, self.ask = filedialog, messagebox, simpledialog
        self.root = root
        root.title(f'Read4D {VERSION} | 4D-STEM viewer')
        root.geometry(f'{min(1180, root.winfo_screenwidth()-40)}x{min(820, root.winfo_screenheight()-100)}')
        root.minsize(720, 480)
        self.source = None
        self.raw = {'real': None, 'diff': None}
        self.jobs = {}
        self.serial = 0
        self.events = queue.Queue()
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='read4d')
        self.drag = None
        self.live_timer = None
        self.requested_geometry = {}
        self.syncing_fields = False
        self.pending_edits = {}
        self.roi = (0, 0, 1, 1)
        self.detector = (0., 0., 0., 1.)
        self.det_kind = tk.StringVar(value='Disk')
        self.status = tk.StringVar(value='Open a tomo4D slice or ARINA master file to begin.')
        self.info = tk.StringVar(value='No dataset loaded')
        self.job_text = {k: tk.StringVar(value='') for k in ('real', 'diff')}
        top = ttk.Frame(root, padding=(12, 10))
        top.pack(fill='x')
        ttk.Button(top, text='Open HDF5...', command=self.open_file).pack(side='left')
        ttk.Button(top, text='Create demo...', command=self.demo).pack(side='left', padx=6)
        ttk.Button(top, text='Save image arrays...', command=self.save_arrays).pack(side='left')
        ttk.Button(top, text='Cancel calculations', command=self.cancel_jobs).pack(side='right')
        ttk.Label(root, textvariable=self.info, padding=(12, 0, 12, 5)).pack(fill='x')
        fig = Figure(figsize=(10, 4.4), dpi=100, layout='constrained')
        self.axes = dict(zip(('real', 'diff'), fig.subplots(1, 2)))
        self.canvas = FigureCanvasTkAgg(fig, master=root)
        self.images = {}
        for k, ax in self.axes.items():
            self.images[k] = ax.imshow(np.zeros((2, 2)), cmap='gray', vmin=0, vmax=1, interpolation='nearest', origin='upper')
            ax.set_title('Real space | virtual detector sum' if k == 'real' else 'Diffraction | ROI mean')
            ax.set_xlabel('x (pixel)' if k == 'real' else 'qx (pixel)')
            ax.set_ylabel('y (pixel)' if k == 'real' else 'qy (pixel)')
        self.outer = Circle((0, 0), 1, fill=False, color='#00e5ff', linewidth=1.5)
        self.inner = Circle((0, 0), 0, fill=False, color='#00e5ff', linewidth=1.5, linestyle='--')
        self.rect = Rectangle((-.5, -.5), 1, 1, fill=False, edgecolor='#ffb347', linewidth=1.5)
        self.axes['diff'].add_patch(self.outer)
        self.axes['diff'].add_patch(self.inner)
        self.axes['real'].add_patch(self.rect)
        for p in (self.outer, self.inner, self.rect):
            p.set_visible(False)
        for event, callback in [('button_press_event', self.press), ('motion_notify_event', self.motion), ('button_release_event', self.release)]:
            self.canvas.mpl_connect(event, callback)
        controls = ttk.Frame(root, padding=(12, 0, 12, 5))
        controls.pack(fill='x')
        controls.columnconfigure((0, 1), weight=1, uniform='panel')
        roi_box = ttk.LabelFrame(controls, text='Real-space selection', padding=8)
        det_box = ttk.LabelFrame(controls, text='Virtual detector', padding=8)
        roi_box.grid(row=0, column=0, sticky='nsew', padx=(0, 5))
        det_box.grid(row=0, column=1, sticky='nsew', padx=(5, 0))
        self.roi_vars = self.fields(roi_box, ('X', 'Y', 'Width', 'Height'), ('0', '0', '1', '1'), self.apply_roi, live=True)
        ttk.Button(roi_box, text='Apply ROI', command=self.apply_roi).grid(row=2, column=0, columnspan=2, sticky='w', pady=4)
        ttk.Button(roi_box, text='Whole scan', command=self.whole_scan).grid(row=2, column=2, columnspan=2, sticky='e')
        ttk.Label(roi_box, text='Live: left drag to draw  |  Right drag to move').grid(row=3, column=0, columnspan=4, sticky='w')
        self.det_vars = self.fields(det_box, ('Center X', 'Center Y', 'Inner R', 'Outer R'), ('0', '0', '0', '1'), self.apply_detector, live=True)
        combo = ttk.Combobox(det_box, textvariable=self.det_kind, values=('Disk', 'Ring'), state='readonly', width=8)
        combo.grid(row=2, column=0, sticky='w', pady=4)
        combo.bind('<<ComboboxSelected>>', self.change_kind)
        ttk.Button(det_box, text='Apply detector', command=self.apply_detector).grid(row=2, column=1, columnspan=2, sticky='w')
        ttk.Button(det_box, text='Full detector', command=self.full_detector).grid(row=2, column=3, sticky='e')
        ttk.Label(det_box, text='Left drag: move  |  Right: outer R  |  Shift+right: inner R').grid(row=3, column=0, columnspan=4, sticky='w')
        self.real_stats = tk.StringVar(value='')
        self.clean_pixels = tk.BooleanVar(value=False)
        self.clean_threshold = tk.StringVar(value='8')
        self.clean_stats = tk.StringVar(value='Pixel cleaning off')
        self.display_vars = {}
        for col, k in enumerate(('real', 'diff')):
            box = ttk.LabelFrame(controls, text=('Real-space' if k == 'real' else 'Diffraction')+' display', padding=8)
            box.grid(row=1, column=col, sticky='nsew', padx=5, pady=5)
            if k == 'real':
                ttk.Label(box, text='Automatic grayscale from raw detector sums (min to max)').grid(row=0, column=0, sticky='w')
                ttk.Label(box, textvariable=self.job_text[k]).grid(row=1, column=0, sticky='w')
                ttk.Label(box, textvariable=self.real_stats, wraplength=430).grid(row=2, column=0, sticky='w')
                continue
            self.display_vars[k] = self.fields(box, ('Low', 'High', 'Gamma', 'Brightness', 'Contrast'), ('1', '99.5', '1', '0', '1'), lambda k=k: self.refresh(k))
            mode = tk.StringVar(value='Percentile')
            self.display_vars[k]['mode'] = mode
            combo = ttk.Combobox(box, textvariable=mode, values=('Percentile', 'Intensity'), state='readonly', width=11)
            combo.grid(row=2, column=0, columnspan=2, sticky='w', pady=4)
            combo.bind('<<ComboboxSelected>>', lambda e, k=k: self.switch_cutoff(k))
            ttk.Button(box, text='Apply display', command=lambda k=k: self.refresh(k)).grid(row=2, column=2, columnspan=2, sticky='w')
            ttk.Button(box, text='Reset', command=lambda k=k: self.reset_display(k)).grid(row=2, column=4, sticky='e')
            ttk.Label(box, textvariable=self.job_text[k]).grid(row=3, column=0, columnspan=5, sticky='w')
        ttk.Label(root, textvariable=self.status, padding=(12, 5)).pack(side='bottom', fill='x')
        # Reserve space for controls before giving the plots the remaining area.
        cleaning = ttk.LabelFrame(root, text='Diffraction pixel cleaning', padding=(8, 4))
        cleaning.pack(fill='x', padx=12, pady=(0, 4), before=controls)
        ttk.Checkbutton(cleaning, text='Clean burned pixels', variable=self.clean_pixels,
                        command=lambda: self.refresh('diff')).pack(side='left')
        ttk.Label(cleaning, text='Threshold').pack(side='left', padx=(12, 4))
        threshold_entry = ttk.Entry(cleaning, textvariable=self.clean_threshold, width=7)
        threshold_entry.pack(side='left')
        threshold_entry.bind('<Return>', lambda e: self.refresh('diff'))
        ttk.Button(cleaning, text='Apply cleaning', command=lambda: self.refresh('diff')).pack(side='left', padx=6)
        ttk.Label(cleaning, textvariable=self.clean_stats).pack(side='left', padx=6)
        controls.pack_configure(side='bottom')
        self.canvas.get_tk_widget().pack(fill='both', expand=True, padx=10)
        root.protocol('WM_DELETE_WINDOW', self.close)
        root.after(50, self.poll)
        self.canvas.draw_idle()

    def fields(self, parent, names, values, callback, live=False):
        result = {}
        for i, (name, value) in enumerate(zip(names, values)):
            parent.columnconfigure(i, weight=1)
            self.ttk.Label(parent, text=name).grid(row=0, column=i, sticky='w', padx=2)
            var = self.tk.StringVar(value=value)
            entry = self.ttk.Entry(parent, textvariable=var, width=9)
            entry.grid(row=1, column=i, sticky='ew', padx=2)
            entry.bind('<Return>', lambda e, cb=callback: self.commit_edit(cb))
            if live:
                var.trace_add('write', lambda *args, cb=callback: self.schedule_edit(cb))
            result[name] = var
        return result

    def schedule_edit(self, callback):
        if self.syncing_fields or self.source is None:
            return
        if callback in self.pending_edits:
            self.root.after_cancel(self.pending_edits.pop(callback))
        self.pending_edits[callback] = self.root.after(350, lambda: self.commit_edit(callback))

    def commit_edit(self, callback):
        if callback in self.pending_edits:
            self.root.after_cancel(self.pending_edits.pop(callback))
        callback()

    def clear_pending_edits(self):
        for timer in self.pending_edits.values():
            self.root.after_cancel(timer)
        self.pending_edits.clear()

    def open_file(self):
        name = self.dialog.askopenfilename(filetypes=[('HDF5 files', '*.h5 *.hdf5 *.hdf'), ('All files', '*')])
        if name:
            self.load(name)

    def demo(self):
        name = self.dialog.asksaveasfilename(defaultextension='.h5', initialfile='read4D_demo.h5', filetypes=[('HDF5', '*.h5')])
        if name:
            try:
                create_demo(name)
                self.load(name)
            except Exception as exc:
                self.msg.showerror('Demo creation failed', str(exc))

    def load(self, filename):
        try:
            source = inspect_source(filename)
            if source.scan_shape is None:
                n = source.frames
                guess = math.isqrt(n)
                while n % guess:
                    guess -= 1
                width = self.ask.askinteger('ARINA scan dimensions', f'{n:,} diffraction frames.\nEnter scan width (X); height (Y) is inferred.\nVerify against acquisition settings.', initialvalue=guess, minvalue=1, maxvalue=n, parent=self.root)
                if width is None:
                    return
                source = source.with_width(width)
            # Fail early on missing compression filters or unreadable external data.
            with h5py.File(source.path, 'r') as f:
                next(source.blocks(f, 0, 1))
        except Exception as exc:
            self.msg.showerror('Cannot open dataset', f'{exc}\n\nFor compressed ARINA data, install hdf5plugin and keep all linked files together.')
            return
        self.clear_pending_edits()
        self.cancel_jobs()
        self.requested_geometry.clear()
        self.source = source
        self.drag = None
        ny, nx, qy, qx = source.shape
        self.info.set(f'{source.path.name}  |  {source.kind}  |  Scan {nx} x {ny}  |  Diffraction {qx} x {qy}  |  {source.dtype}')
        self.raw = {'real': None, 'diff': None}
        self.real_stats.set('')
        self.clean_stats.set('Waiting for diffraction' if self.clean_pixels.get() else 'Pixel cleaning off')
        for k, shape in [('real', (ny, nx)), ('diff', (qy, qx))]:
            self.set_image(k, np.zeros(shape, dtype=np.uint8))
            self.reset_display(k)
        self.roi = (nx//2, ny//2, 1, 1)
        self.det_kind.set('Disk')
        self.detector = ((qx-1)/2, (qy-1)/2, 0., max(1., min(qx, qy)/8))
        self.sync_geometry()
        self.status.set('Dataset loaded. Drag a selection or edit the numeric controls.')
        self.calculate('diff')
        self.calculate('real')

    def set_image(self, k, data):
        h, w = data.shape
        image = self.images[k]
        image.set_data(data)
        image.set_extent((-.5, w-.5, h-.5, -.5))
        self.axes[k].set_xlim(-.5, w-.5)
        self.axes[k].set_ylim(h-.5, -.5)
        self.canvas.draw_idle()

    def sync_geometry(self, fields=True, selection=None):
        if fields:
            self.syncing_fields = True
            try:
                if selection in (None, 'roi'):
                    for var, val in zip(self.roi_vars.values(), self.roi):
                        var.set(str(val))
                if selection in (None, 'detector'):
                    for var, val in zip(self.det_vars.values(), self.detector):
                        var.set(f'{val:.6g}')
            finally:
                self.syncing_fields = False
        x, y, w, h = self.roi
        self.rect.set_bounds(x-.5, y-.5, w, h)
        cx, cy, ri, ro = self.detector
        self.outer.set_center((cx, cy)); self.outer.set_radius(ro)
        self.inner.set_center((cx, cy)); self.inner.set_radius(ri)
        self.rect.set_visible(True); self.outer.set_visible(True)
        self.inner.set_visible(ri > 0 and self.det_kind.get() == 'Ring')
        self.canvas.draw_idle()

    def apply_roi(self):
        if self.source is None:
            return
        try:
            x, y, w, h = (int(v.get()) for v in self.roi_vars.values())
            ny, nx = self.source.scan_shape
            if not (0 <= x < nx and 0 <= y < ny and 1 <= w <= nx-x and 1 <= h <= ny-y):
                raise ValueError('ROI must be entirely inside the real-space image.')
            self.roi = x, y, w, h
            self.sync_geometry(fields=False); self.calculate('diff')
        except ValueError as exc:
            self.status.set(str(exc))

    def whole_scan(self):
        if self.source:
            ny, nx = self.source.scan_shape
            self.roi = (0, 0, nx, ny)
            self.sync_geometry(selection='roi'); self.calculate('diff')

    def apply_detector(self):
        if self.source is None:
            return
        try:
            cx, cy, ri, ro = (float(v.get()) for v in self.det_vars.values())
            mask = detector_mask(self.source.detector_shape, cx, cy, ri, ro)
            if not mask.any():
                raise ValueError('The virtual detector contains no pixels.')
            self.det_kind.set('Ring' if ri > 0 else 'Disk')
            self.detector = cx, cy, ri, ro
            self.sync_geometry(fields=False); self.calculate('real')
        except ValueError as exc:
            self.status.set(str(exc))

    def change_kind(self, event=None):
        if self.source:
            cx, cy, ri, ro = self.detector
            candidate = cx, cy, ro/2 if self.det_kind.get() == 'Ring' else 0., ro
            if not detector_mask(self.source.detector_shape, *candidate).any():
                self.det_kind.set('Ring' if ri > 0 else 'Disk')
                self.status.set('The selected ring contains no pixels; previous detector retained.')
                return
            self.detector = candidate
            self.sync_geometry(selection='detector'); self.calculate('real')

    def full_detector(self):
        if self.source:
            qy, qx = self.source.detector_shape
            cx, cy = (qx-1)/2, (qy-1)/2
            self.det_kind.set('Disk')
            self.detector = cx, cy, 0., max(1., math.hypot(cx, cy)+0.01)
            self.sync_geometry(selection='detector'); self.calculate('real')

    def press(self, event):
        if self.source is None or event.inaxes not in self.axes.values() or event.button not in (1, 3):
            return
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            return
        self.clear_pending_edits()
        self.stop_live_timer()
        if event.inaxes == self.axes['real']:
            self.drag = ('roi_draw' if event.button == 1 else 'roi_move', x, y, self.roi)
        else:
            kind = 'det_move' if event.button == 1 else ('det_inner' if 'shift' in (event.key or '') else 'det_outer')
            self.drag = (kind, x, y, self.detector)
        self.motion(event)

    def motion(self, event):
        if self.drag is None:
            return
        kind, x0, y0, old = self.drag
        k = 'real' if kind.startswith('roi') else 'diff'
        if event.inaxes != self.axes[k] or event.xdata is None or event.ydata is None:
            return
        x, y = event.xdata, event.ydata
        if k == 'real':
            ny, nx = self.source.scan_shape
            ix = lambda v: int(np.clip(math.floor(v+0.5), 0, nx-1))
            iy = lambda v: int(np.clip(math.floor(v+0.5), 0, ny-1))
            if kind == 'roi_draw':
                xa, xb = sorted((ix(x0), ix(x))); ya, yb = sorted((iy(y0), iy(y)))
                self.roi = xa, ya, xb-xa+1, yb-ya+1
            else:
                _, _, w, h = old
                self.roi = int(np.clip(round(x-(w-1)/2), 0, nx-w)), int(np.clip(round(y-(h-1)/2), 0, ny-h)), w, h
        else:
            cx, cy, ri, ro = old
            if kind == 'det_move':
                cx, cy = x, y
            elif kind == 'det_outer':
                ro = max(ri+0.1, math.hypot(x-cx, y-cy))
            else:
                self.det_kind.set('Ring')
                ri = min(max(0., math.hypot(x-cx, y-cy)), max(0., ro-0.1))
            self.detector = cx, cy, ri, ro
        self.sync_geometry(selection='roi' if k == 'real' else 'detector')
        self.schedule_live_update()

    def selection_geometry(self, k):
        return self.detector if k == 'real' else self.roi

    def selection_is_current(self, k):
        return (self.requested_geometry.get(k) == self.selection_geometry(k)
                and (k in self.jobs or self.job_text[k].get() == 'Ready'))

    def stop_live_timer(self):
        if self.live_timer is not None:
            self.root.after_cancel(self.live_timer)
            self.live_timer = None

    def schedule_live_update(self):
        if self.live_timer is None and self.drag is not None:
            self.live_timer = self.root.after(LIVE_UPDATE_MS, self.live_update)

    def live_update(self):
        self.live_timer = None
        if self.drag is None or self.source is None:
            return
        k = 'diff' if self.drag[0].startswith('roi') else 'real'
        if self.selection_is_current(k):
            return
        # Let an active preview finish rather than cancelling on every mouse
        # event. Then calculate only the latest geometry, not a queue of ROIs.
        if k in self.jobs:
            self.schedule_live_update()
            return
        if k == 'real' and not detector_mask(self.source.detector_shape, *self.detector).any():
            return
        self.calculate(k)

    def release(self, event):
        if self.drag is None:
            return
        kind, _, _, old = self.drag
        self.motion(event)
        self.drag = None
        self.stop_live_timer()
        if kind.startswith('roi'):
            if not self.selection_is_current('diff'):
                self.calculate('diff')
        else:
            if not detector_mask(self.source.detector_shape, *self.detector).any():
                self.detector = old
                self.det_kind.set('Ring' if old[2] > 0 else 'Disk')
                self.sync_geometry()
                self.status.set('Empty detector; previous selection restored.')
            if not self.selection_is_current('real'):
                self.calculate('real')

    def reset_display(self, k):
        if k == 'real':
            self.refresh(k)
            return
        for name, value in zip(('Low', 'High', 'Gamma', 'Brightness', 'Contrast'), ('1', '99.5', '1', '0', '1')):
            self.display_vars[k][name].set(value)
        self.display_vars[k]['mode'].set('Percentile')
        self.refresh(k)

    def switch_cutoff(self, k):
        v = self.display_vars[k]
        if v['mode'].get() == 'Percentile':
            low, high = 1, 99.5
        else:
            try:
                a = self.diffraction_for_display()
            except ValueError as exc:
                self.status.set(str(exc))
                return
            finite = a[np.isfinite(a)] if a is not None else np.array([])
            low, high = (float(finite.min()), float(finite.max())) if finite.size else (0, 1)
            if low == high:
                high = low+1
        v['Low'].set(str(low)); v['High'].set(str(high)); self.refresh(k)

    def diffraction_for_display(self):
        data = self.raw['diff']
        if data is None or not self.clean_pixels.get():
            self.clean_stats.set('Pixel cleaning off' if not self.clean_pixels.get() else 'Waiting for diffraction')
            return data
        cleaned, mask = clean_burned_pixels(data, float(self.clean_threshold.get()))
        self.clean_stats.set(f'{np.count_nonzero(mask):,} pixels replaced (display only)')
        return cleaned

    def refresh(self, k):
        if self.raw[k] is None:
            if k == 'diff':
                self.diffraction_for_display()
            return
        if k == 'real':
            data = np.asarray(self.raw[k], dtype=np.float64)
            finite = data[np.isfinite(data)]
            if finite.size:
                low, high = float(finite.min()), float(finite.max())
                if low == high:
                    delta = max(abs(low)*0.01, 1e-12)
                    self.real_stats.set(f'Uniform detector sum: {low:.6g}; no spatial variation.')
                    low, high = low-delta, high+delta
                else:
                    self.real_stats.set(f'Detector sum: {low:.6g} to {high:.6g} | finite: {finite.size:,}/{data.size:,}')
            else:
                low, high = 0., 1.
                self.real_stats.set('No finite detector sums. Check input data.')
            self.set_image(k, np.ma.masked_invalid(data))
            self.images[k].set_clim(low, high)
            self.canvas.draw_idle()
            return
        v = self.display_vars[k]
        try:
            a = display_image(self.diffraction_for_display(), *(float(v[n].get()) for n in ('Low', 'High', 'Gamma', 'Brightness', 'Contrast')), mode=v['mode'].get())
            self.set_image(k, a)
            self.images[k].set_clim(0, 1)
            self.canvas.draw_idle()
        except ValueError as exc:
            self.status.set(str(exc))

    def calculate(self, k):
        if k in self.jobs:
            _, cancel, future = self.jobs.pop(k)
            cancel.set(); future.cancel()
        source = self.source
        if source is None:
            return
        roi, detector = self.roi, self.detector
        self.requested_geometry[k] = self.selection_geometry(k)
        self.serial += 1
        serial = self.serial
        cancel = threading.Event()
        self.job_text[k].set('Calculating... (previous image shown until complete)')
        def work():
            last = -1
            def progress(fraction):
                nonlocal last
                percent = int(fraction*100)
                if percent != last:
                    last = percent
                    self.events.put((k, serial, 'progress', percent))
            try:
                if k == 'real':
                    result = virtual_image(source, detector_mask(source.detector_shape, *detector), cancel, progress)
                else:
                    result = average_diffraction(source, roi, cancel, progress)
                check_cancel(cancel)
                self.events.put((k, serial, 'result', result))
            except CancelledError:
                pass
            except Exception as exc:
                self.events.put((k, serial, 'error', str(exc)))
        future = self.pool.submit(work)
        self.jobs[k] = serial, cancel, future

    def poll(self):
        for _ in range(500):
            try:
                k, serial, kind, value = self.events.get_nowait()
            except queue.Empty:
                break
            if k not in self.jobs or self.jobs[k][0] != serial:
                continue
            if kind == 'progress':
                self.job_text[k].set(f'Calculating... {value}% (previous image shown)')
            else:
                self.jobs.pop(k)
                if kind == 'result':
                    self.raw[k] = value
                    self.refresh(k)
                    self.job_text[k].set('Ready')
                else:
                    self.job_text[k].set('Failed (previous image shown)')
                    self.status.set(f'{k}: {value}')
                    if k == 'real':
                        self.real_stats.set(f'Detector calculation failed: {value}')
        self.root.after(50, self.poll)

    def cancel_jobs(self):
        self.stop_live_timer()
        self.drag = None
        for k, (_, cancel, future) in self.jobs.items():
            self.requested_geometry.pop(k, None)
            cancel.set(); future.cancel()
            self.job_text[k].set('Cancelled (previous image shown)')
        self.jobs.clear()

    def save_arrays(self):
        if self.jobs or self.drag or any(self.raw[k] is None or not self.selection_is_current(k) for k in self.raw):
            self.status.set('Wait for both current calculations to finish before saving.')
            return
        name = self.dialog.asksaveasfilename(defaultextension='.npz', filetypes=[('NumPy archive', '*.npz')])
        if name:
            try:
                np.savez_compressed(name, real_space=self.raw['real'], diffraction=self.raw['diff'], detector=self.detector, roi=self.roi, source=str(self.source.path))
                self.status.set(f'Saved raw arrays: {name}')
            except OSError as exc:
                self.status.set(str(exc))

    def close(self):
        self.clear_pending_edits()
        self.cancel_jobs()
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', help='HDF5 file to open')
    parser.add_argument('--make-demo', metavar='FILE', help='Create synthetic HDF5 slice and exit')
    args = parser.parse_args()
    if args.make_demo:
        create_demo(args.make_demo)
        return
    import tkinter as tk
    root = tk.Tk()
    app = Read4DApp(root)
    if args.file:
        root.after(100, lambda: app.load(args.file))
    root.mainloop()


if __name__ == '__main__':
    main()
