#!/usr/bin/env python3
"""Read4D: CPU-only, cached interactive 4D-STEM slice and subvolume viewer."""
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
import os
import hashlib
import shutil
import tempfile
import weakref
import time
from contextlib import nullcontext

import h5py
import numpy as np
try:
    import hdf5plugin  # noqa: F401 -- registers LZ4 and bitshuffle filters
except ImportError:
    hdf5plugin = None

VERSION = '2.4'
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

    # A volume has an explicit depth, even when it contains only one plane.
    depth: int | None = None
    z_index: int = 0

    @property
    def volume_shape(self):
        return (self.depth, *self.shape) if self.depth is not None else self.shape

    @property
    def cache_shape(self):
        plane = (self.frames, *self.detector_shape)
        return (self.depth, *plane) if self.depth is not None else plane

    def with_z(self, z):
        if self.depth is None or not isinstance(z, (int, np.integer)) or not 0 <= z < self.depth:
            raise IndexError('Z index outside the saved subvolume.')
        return replace(self, z_index=int(z))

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

    def blocks(self, f, start, stop, cancel=None, native=False):
        """Yield (flat frame index, array of patterns) for [start, stop)."""
        if not 0 <= start <= stop <= self.frames:
            raise IndexError('Frame range outside the dataset.')
        if start == stop:
            return
        batch = max(1, (128*1024**2 if native else BLOCK_BYTES) // (math.prod(self.detector_shape) * (self.dtype.itemsize if native else max(self.dtype.itemsize, 8))))
        if self.kind in ('cube', 'volume cube', 'tomo4D subvolume'):
            nx = self.shape[1]
            while start < stop:
                check_cancel(cancel)
                y, x = divmod(start, nx)
                n = min(stop - start, nx - x, batch)
                if self.kind == 'tomo4D subvolume':
                    yield start, f[self.keys[y]][self.z_index, x:x+n, :, :]
                elif self.kind == 'volume cube':
                    yield start, f[self.keys[0]][self.z_index, y, x:x+n, :, :]
                else:
                    yield start, f[self.keys[0]][y, x:x+n, :, :]
                start += n
            return
        ends = np.cumsum(self.counts).tolist()
        i = bisect_right(ends, start)
        dataset = None
        while start < stop:
            check_cancel(cancel)
            base = ends[i] - self.counts[i]
            if dataset is None or start == base:
                dataset = f[self.keys[i]]
            # Align consecutive reads to HDF5 frame-chunk boundaries when
            # possible, reducing repeated decompression of overlapping chunks.
            step = batch
            if dataset.chunks and dataset.chunks[0] <= batch:
                c = dataset.chunks[0]
                step = max(c, batch//c*c) - ((start-base)%c)
            n = min(stop - start, ends[i] - start, step)
            yield start, dataset[start-base:start-base+n, :, :]
            start += n
            if start == ends[i]:
                i += 1


def inspect_source(filename):
    """Recognize tomo4D slices/subvolumes, ARINA masters and dense cubes."""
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
                if len(datasets) == 1 and isinstance(datasets[0], h5py.Dataset) and datasets[0].ndim in (4, 5):
                    return cube_source(path, keys[0], datasets[0])
                return stack_source(path, 'arina', keys, datasets)
        if '/entry/data/data' in f and isinstance(f['/entry/data/data'], h5py.Dataset):
            d = f['/entry/data/data']
            if d.ndim == 3:
                raise ValueError('This looks like a single ARINA data file. Select the matching master file.')
        rows = sorted((k for k in f if k.isdigit()), key=natural_key)
        if rows:
            ds = [f[k] for k in rows]
            ids = [int(k) for k in rows]
            if ids != list(range(ids[0], ids[0] + len(ids))):
                raise ValueError('Missing or duplicate tomo4D row numbers.')
            if any(isinstance(d, h5py.Dataset) and d.ndim == 4 for d in ds):
                # tomo4D --save_vol: each numbered Y row stores (Z, X, QY, QX).
                first = ds[0]
                if (not isinstance(first, h5py.Dataset) or first.ndim != 4
                        or first.dtype.kind not in 'uif' or min(first.shape) <= 0
                        or any(not isinstance(d, h5py.Dataset) or d.shape != first.shape
                               or d.dtype != first.dtype for d in ds)):
                    raise ValueError('Inconsistent tomo4D subvolume row shapes or dtypes.')
                nz, nx, qy, qx = first.shape
                return Source(path, 'tomo4D subvolume', tuple(rows), (nx,)*len(rows),
                              (qy, qx), first.dtype, (len(rows), nx), nz, nz//2)
            source = stack_source(path, 'tomo4D slice', tuple(rows), ds)
            if any(n != source.counts[0] for n in source.counts):
                raise ValueError('tomo4D rows have inconsistent widths.')
            return replace(source, scan_shape=(len(rows), source.counts[0]))
        candidates = []
        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and obj.ndim in (4, 5):
                candidates.append(name)
        f.visititems(visit)
        if len(candidates) == 1:
            return cube_source(path, candidates[0], f[candidates[0]])
        if len(candidates) > 1:
            raise ValueError('Multiple 4D/5D datasets found; cannot choose unambiguously.')
        raise ValueError('Unsupported HDF5 layout. Select a tomo4D slice/subvolume or ARINA master file.')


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
        raise ValueError('Invalid cube shape or dtype.')
    if d.ndim == 5:
        nz, ny, nx, qy, qx = d.shape
        return Source(path, 'volume cube', (key,), (ny*nx,), (qy, qx), d.dtype, (ny, nx), nz, nz//2)
    ny, nx, qy, qx = d.shape
    return Source(path, 'cube', (key,), (ny*nx,), (qy, qx), d.dtype, (ny, nx))


def check_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise CancelledError()


def default_cache_dir():
    return Path(os.environ.get('LOCALAPPDATA', Path.home()/'.cache'))/'Read4D'/'arrays'


def available_ram():
    import psutil
    return psutil.virtual_memory().available


def ram_budget():
    free = available_ram()
    return max(0, min(int(free*.65), free-2*1024**3))


def gib(n):
    return f'{n/1024**3:.2f} GiB'


def source_fingerprint(source):
    """Include linked ARINA files, not just the master. Reject exotic layouts
    for persistent reuse, since their backing dependencies are not tracked."""
    paths = {source.path}
    with h5py.File(source.path, 'r') as f:
        for key in source.keys:
            d = f[key]
            if d.is_virtual or d.external:
                return None
            paths.add(Path(d.file.filename).resolve())
    stats = []
    for p in sorted(paths, key=str):
        s = p.stat()
        stats.append((str(p), s.st_size, s.st_mtime_ns, s.st_ctime_ns))
    # Preserve v2.1 slice cache identities. Volume identity includes the
    # full Z extent and layout, never the currently selected plane.
    payload = repr((1, stats, source.keys, source.counts, source.shape, source.dtype.str)
                   if source.depth is None else
                   (2, stats, source.kind, source.keys, source.counts, source.volume_shape, source.dtype.str))
    return hashlib.sha256(payload.encode()).hexdigest()


def cleanup_mapping(array, path):
    try:
        array._mmap.close()
    finally:
        if path is not None:
            try: path.unlink(missing_ok=True)
            except OSError: pass


class CachedSource:
    def __init__(self, source, array, mode, path=None, temporary=False, owner=None):
        self.original = source
        self._storage = array
        self.mode = mode
        self.cache_path = path
        # A plane view keeps the original mapping alive, including while a
        # cancelled background calculation is still using another plane.
        self._owner = owner
        if owner is None and isinstance(array, np.memmap):
            self._cleanup = weakref.finalize(self, cleanup_mapping, array, path if temporary else None)

    @property
    def array(self):
        return self._storage if self.depth is None else self._storage[self.z_index]

    def with_z(self, z):
        return CachedSource(self.original.with_z(z), self._storage, self.mode,
                            self.cache_path, owner=self._owner or self)

    def __getattr__(self, name):
        return getattr(self.original, name)

    def blocks(self, f, start, stop, cancel=None):
        batch = max(1, BLOCK_BYTES // (math.prod(self.detector_shape)*max(self.dtype.itemsize, 8)))
        while start < stop:
            check_cancel(cancel)
            end = min(stop, start+batch)
            yield start, self.array[start:end]
            start = end


def reader(source):
    return nullcontext(None) if isinstance(source, CachedSource) else h5py.File(source.path, 'r')


def prepare_source(source, mode='auto', directory=None, persist=True, cancel=None, progress=None):
    """Read/decompress once, preserve original dtype and frame order. Disk
    caches are published atomically only after successful complete loading."""
    if mode not in ('auto', 'ram', 'ssd', 'direct'):
        raise ValueError('Unknown loading mode.')
    check_cancel(cancel)
    if mode == 'direct': return source
    directory = Path(directory or default_cache_dir())
    size = math.prod(source.volume_shape)*source.dtype.itemsize
    shape = source.cache_shape
    fingerprint = None
    if mode == 'auto':
        if persist and directory.is_dir():
            fingerprint = source_fingerprint(source)
        existing = fingerprint and (directory/f'read4d-{fingerprint}.npy').is_file()
        mode = 'ssd' if existing or size > ram_budget() else 'ram'
    if mode == 'ram' and size > ram_budget():
        raise MemoryError(f'Need {gib(size)} for RAM cache; safe budget is {gib(ram_budget())}. Choose SSD mode.')
    target = temp = None
    array = None
    try:
        if mode == 'ssd':
            directory.mkdir(parents=True, exist_ok=True)
            fingerprint = (fingerprint or source_fingerprint(source)) if persist else None
            if fingerprint:
                target = directory/f'read4d-{fingerprint}.npy'
                if target.exists():
                    try:
                        array = np.load(target, mmap_mode='r', allow_pickle=False)
                        if array.shape != shape or array.dtype != source.dtype:
                            raise ValueError('Cache shape or dtype mismatch')
                        check_cancel(cancel)
                        if progress: progress(1.)
                        return CachedSource(source, array, 'SSD (reused)', target)
                    except (OSError, ValueError, EOFError, CancelledError) as exc:
                        if isinstance(array, np.memmap): array._mmap.close()
                        array = None
                        if isinstance(exc, CancelledError): raise
            if shutil.disk_usage(directory).free < size+512*1024**2:
                raise OSError(f'Not enough space in {directory}: need {gib(size)} plus 0.5 GiB reserve. Choose another local drive or Direct mode.')
            fd, name = tempfile.mkstemp(prefix='read4d-part-', suffix='.npy', dir=directory)
            os.close(fd)
            temp = Path(name)
            array = np.lib.format.open_memmap(temp, mode='w+', dtype=source.dtype, shape=shape)
        else:
            array = np.empty(shape, dtype=source.dtype)
        with reader(source) as f:
            fill_cache(source, f, array, cancel, progress)
        check_cancel(cancel)
        if mode == 'ram':
            array.flags.writeable = False
            return CachedSource(source, array, 'RAM')
        array.flush()
        array._mmap.close()
        array = None
        check_cancel(cancel)
        if target is not None:
            if source_fingerprint(source) != fingerprint:
                raise OSError('Source changed during loading; reopen the completed dataset.')
            try:
                os.replace(temp, target)
                temp = None
                return CachedSource(source, np.load(target, mmap_mode='r', allow_pickle=False), 'SSD', target)
            except PermissionError:
                # Another Windows process may be using the existing cache.
                pass
        result = CachedSource(source, np.load(temp, mmap_mode='r', allow_pickle=False), 'SSD (session)', temp, True)
        temp = None
        return result
    finally:
        if temp is not None:
            if isinstance(array, np.memmap): array._mmap.close()
            try: temp.unlink(missing_ok=True)
            except OSError: pass


def fill_cache(source, f, array, cancel=None, progress=None):
    """Write the full decompressed volume in Z-major order for fast XY access.

    For tomo4D, traverse the source by Y row and bounded Z/X tiles, rather
    than reopening each row for every Z plane. Align tiles to chunk extents
    where the working-memory limit permits.
    """
    if source.depth is None:
        for start, block in source.blocks(f, 0, source.frames, cancel, native=True):
            array[start:start+len(block)] = block
            if progress: progress((start+len(block))/source.frames)
        return
    nz = source.depth
    ny, nx = source.scan_shape
    total = nz*source.frames
    done = 0
    if source.kind == 'tomo4D subvolume':
        max_frames = max(1, 128*1024**2 // (math.prod(source.detector_shape)*source.dtype.itemsize))
        for y, key in enumerate(source.keys):
            d = f[key]
            cz, cx = d.chunks[:2] if d.chunks else (1, 1)
            # Prefer a whole X row and one or more Z planes. If that would
            # exceed the memory budget, tile X too. Never allocate a full row
            # volume unless it fits the bounded tile size.
            zstep = min(nz, max(1, max_frames//min(nx, max_frames)))
            if cz <= max_frames//min(cx, max_frames):
                zstep = min(nz, max(cz, zstep//cz*cz))
            zstep = min(zstep, max_frames)
            xstep = min(nx, max(1, max_frames//zstep))
            if cx <= xstep: xstep = max(cx, xstep//cx*cx)
            for z in range(0, nz, zstep):
                for x in range(0, nx, xstep):
                    check_cancel(cancel)
                    ze, xe = min(nz, z+zstep), min(nx, x+xstep)
                    block = d[z:ze, x:xe, :, :]
                    array[z:ze, y*nx+x:y*nx+xe] = block
                    done += (ze-z)*(xe-x)
                    if progress: progress(done/total)
    else:
        for z in range(nz):
            plane = source.with_z(z)
            for start, block in plane.blocks(f, 0, plane.frames, cancel, native=True):
                array[z, start:start+len(block)] = block
                done += len(block)
                if progress: progress(done/total)


@dataclass
class RadialCache:
    center: tuple
    distances: np.ndarray
    prefix: np.ndarray
    shape: tuple

    def image(self, geometry):
        cx, cy, inner, outer = geometry
        if (cx, cy) != self.center: return None
        a = np.searchsorted(self.distances, inner**2, side='left')
        b = np.searchsorted(self.distances, outer**2, side='right')
        if a == b: raise ValueError('The virtual detector contains no diffraction pixels.')
        return (self.prefix[:, b]-self.prefix[:, a]).reshape(self.shape)


def build_radial(source, center, cancel=None, progress=None):
    """Exact squared-distance bins, not integer-radius approximations.
    Float64 prefix sums; nonfinite source data require direct integration."""
    yy, xx = np.indices(source.detector_shape, dtype=np.float64)
    d = ((xx-center[0])**2+(yy-center[1])**2).ravel()
    order = np.argsort(d)
    distances, starts = np.unique(d[order], return_index=True)
    size = source.frames*(len(distances)+1)*8
    limit = min(4*1024**3, ram_budget())
    if size > limit:
        raise MemoryError(f'Exact radial cache would need {gib(size)} (limit {gib(limit)}). Use normal cached integration or a centered detector.')
    prefix = np.empty((source.frames, len(distances)+1), dtype=np.float64)
    prefix[:, 0] = 0
    with reader(source) as f:
        for start, block in source.blocks(f, 0, source.frames, cancel):
            check_cancel(cancel)
            flat = block.reshape(len(block), -1)
            if not np.isfinite(flat).all():
                raise ValueError('Radial cache requires finite data; ordinary detector integration remains available.')
            sums = np.add.reduceat(flat[:, order], starts, axis=1, dtype=np.float64)
            np.cumsum(sums, axis=1, out=prefix[start:start+len(block), 1:])
            if progress: progress((start+len(block))/source.frames)
    check_cancel(cancel)
    return RadialCache(tuple(center), distances, prefix, source.scan_shape)


def integrate_block(block, mask):
    # Gather only selected pixels for small detectors; contiguous full sums for
    # full detector. Keep float64 accumulation and selected NaN semantics.
    if mask.all():
        return block.sum(axis=(1, 2), dtype=np.float64)
    if mask.sum() < mask.size//2:
        return block[:, mask].sum(axis=1, dtype=np.float64)
    return np.sum(block, axis=(1, 2), where=mask, dtype=np.float64)


def virtual_preview(source, mask, stride=4, cancel=None, progress=None):
    ny, nx = source.scan_shape
    small = np.empty(((ny+stride-1)//stride, (nx+stride-1)//stride), dtype=np.float64)
    with reader(source) as f:
        for iy, y in enumerate(range(0, ny, stride)):
            check_cancel(cancel)
            if isinstance(source, CachedSource):
                # Bound temporary allocations, even for extremely wide scans.
                batch = max(1, BLOCK_BYTES//(math.prod(source.detector_shape)*max(source.dtype.itemsize, 8)))
                row = source.array[y*nx:(y+1)*nx:stride]
                for i in range(0, len(row), batch):
                    check_cancel(cancel)
                    small[iy, i:i+batch] = integrate_block(row[i:i+batch], mask)
            else:
                for start, block in source.blocks(f, y*nx, (y+1)*nx, cancel):
                    x = start-y*nx
                    offset = (-x)%stride
                    selected = block[offset::stride]
                    if len(selected):
                        i = (x+offset)//stride
                        small[iy, i:i+len(selected)] = integrate_block(selected, mask)
            if progress: progress((iy+1)/len(small))
    return np.repeat(np.repeat(small, stride, axis=0), stride, axis=1)[:ny, :nx]


def diffraction_preview(source, roi, stride=4, cancel=None, progress=None):
    x, y, w, h = roi
    nx = source.scan_shape[1]
    out = np.zeros(source.detector_shape, dtype=np.float64)
    count = 0
    rows = range(y, y+h, stride)
    with reader(source) as f:
        for i, row in enumerate(rows):
            check_cancel(cancel)
            for start, block in source.blocks(f, row*nx+x, row*nx+x+w, cancel):
                offset = (row*nx+x-start)%stride
                selected = block[offset::stride]
                if len(selected):
                    out += selected.sum(axis=0, dtype=np.float64)
                    count += len(selected)
            if progress: progress((i+1)/len(rows))
    return out/count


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
    with reader(source) as f:
        for start, block in source.blocks(f, 0, source.frames, cancel):
            n = len(block)
            out[start:start+n] = integrate_block(block, mask)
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
    with reader(source) as f:
        for row in range(y, y+h):
            for _, block in source.blocks(f, row*nx+x, row*nx+x+w, cancel):
                out += np.sum(block, axis=0, dtype=np.float64)
                done += len(block)
                if progress:
                    progress(done/(w*h))
    return out / done


def radial_profile(data, cx, cy):
    """Mean finite intensity in one-pixel annuli [r, r+1), centered at (cx, cy).

    Coordinates are diffraction pixel-center coordinates, as in detector_mask.
    Return bin midpoints, means (NaN for empty bins), and finite pixel counts.
    Include the entire recorded detector, not just the selected virtual mask.
    """
    a = np.asarray(data, dtype=np.float64)
    if a.ndim != 2 or not a.size:
        raise ValueError('Radial profile expects a nonempty 2D diffraction image.')
    if not (math.isfinite(cx) and math.isfinite(cy)):
        raise ValueError('Radial profile center must be finite.')
    h, w = a.shape
    yy, xx = np.ogrid[:h, :w]
    distances = np.floor(np.hypot(xx-cx, yy-cy))
    if not np.isfinite(distances).all() or distances.max() >= 2**52:
        raise ValueError('Radial profile center is too far from the diffraction image.')
    first = int(distances.min())
    bins = (distances-first).astype(np.intp)
    n = int(bins.max())+1
    valid = np.isfinite(a)
    counts = np.bincount(bins[valid], minlength=n)
    sums = np.bincount(bins[valid], weights=a[valid], minlength=n)
    means = np.full(n, np.nan, dtype=np.float64)
    np.divide(sums, counts, out=means, where=counts > 0)
    return np.arange(n, dtype=np.float64)+first+.5, means, counts


def validate_profile_limits(x_limits=(None, None), y_limits=(None, None), log=False):
    """Validate optional bounds in physical units, not log-transformed units."""
    for name, pair in (('Radius', x_limits), ('Intensity', y_limits)):
        lo, hi = pair
        if any(v is not None and not math.isfinite(v) for v in pair):
            raise ValueError(f'{name} limits must be finite numbers or blank.')
        if lo is not None and hi is not None and (lo >= hi or not math.isfinite(hi-lo)):
            raise ValueError(f'{name} minimum must be smaller than maximum (finite range).')
    if any(v is not None and v < 0 for v in x_limits) or x_limits[1] == 0:
        raise ValueError('Radius limits must be nonnegative, with maximum > 0.')
    if log and any(v is not None and v <= 0 for v in y_limits):
        raise ValueError('Log intensity limits must be strictly positive.')
    if log and all(v is not None for v in y_limits) and math.log10(y_limits[0]) >= math.log10(y_limits[1]):
        raise ValueError('Log intensity limits are too close together.')


def profile_axis_data(radius, mean, x_limits=(None, None), y_limits=(None, None), log=False):
    """Return display-only values and axis ranges; auto Y uses visible radii.

    Explicit Y bounds are in original intensity units, even in log mode.
    If a one-sided bound excludes all data, extend the automatic side so the
    requested range remains valid rather than silently discarding the bound.
    """
    validate_profile_limits(x_limits, y_limits, log)
    radius, mean = np.asarray(radius, dtype=float), np.asarray(mean, dtype=float)
    valid = np.isfinite(mean)
    if log:
        valid &= mean > 0
        transformed = np.full(mean.shape, np.nan, dtype=float)
        np.log10(mean, out=transformed, where=valid)
    else:
        transformed = np.where(valid, mean, np.nan)
    def resolve(auto_lo, auto_hi, bounds, min_pad, nonnegative=False):
        lo = auto_lo if bounds[0] is None else bounds[0]
        hi = auto_hi if bounds[1] is None else bounds[1]
        if lo >= hi:
            pad = max(min_pad, abs(lo if bounds[0] is not None else hi)*.05)
            if bounds[0] is None:
                lo = hi-pad
                if nonnegative: lo = max(0., lo)
            elif bounds[1] is None:
                hi = lo+pad
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and math.isfinite(hi-lo)):
            raise ValueError('Axis range is too large or too narrow.')
        return float(lo), float(hi)
    xlo, xhi = resolve(max(0., float(radius[0]-.5)), float(radius[-1]+.5), x_limits, 1., True)
    visible = valid & (radius >= xlo) & (radius <= xhi)
    use = visible if visible.any() else valid
    if use.any():
        lo, hi = float(transformed[use].min()), float(transformed[use].max())
        if lo == hi:
            pad = .5 if log else max(abs(lo)*.05, 1e-12)
            lo, hi = lo-pad, hi+pad
    else:
        lo, hi = (0., 1.) if log else (-.5, .5)
    y_bounds = tuple(math.log10(v) if log and v is not None else v for v in y_limits)
    lo, hi = resolve(lo, hi, y_bounds, .5 if log else 1e-12)
    return transformed, (xlo, xhi), (lo, hi)


def clip_profile_segment(a, b, x_range, y_range):
    """Clip a line segment to the visible data rectangle before Qt mapping."""
    t0, t1 = 0., 1.
    for start, end, (lo, hi) in zip(a, b, (x_range, y_range)):
        delta = end-start
        if delta == 0:
            if not lo <= start <= hi: return None
            continue
        u, v = sorted(((lo-start)/delta, (hi-start)/delta))
        t0, t1 = max(t0, u), min(t1, v)
        if t0 > t1: return None
    def point(t):
        return tuple(float(np.clip((1-t)*start+t*end, lo, hi))
                     for start, end, (lo, hi) in zip(a, b, (x_range, y_range)))
    return point(t0), point(t1)


def display_levels(data, low, high, mode='Percentile'):
    """Resolve numerical cutoffs to physical intensity units (shared by graph and image)."""
    if not all(math.isfinite(v) for v in (low, high)) or low >= high:
        raise ValueError('Require finite low < high.')
    if mode == 'Percentile':
        if not 0 <= low < high <= 100:
            raise ValueError('Percentiles must be between 0 and 100.')
        finite = np.asarray(data)[np.isfinite(data)]
        if finite.size:
            low, high = np.percentile(finite, (low, high))
            if high == low:
                low, high = finite.min(), finite.max()
        else:
            low, high = 0., 1.
    elif mode != 'Intensity':
        raise ValueError('Unknown cutoff mode.')
    return float(low), float(high)


def tone_map(data, low, high, gamma=1., brightness=0., contrast=1.):
    """Map physical intensities to display values, without modifying input."""
    if not all(math.isfinite(v) for v in (low, high, gamma, brightness, contrast)):
        raise ValueError('Display values must be finite.')
    if low > high or gamma <= 0 or contrast <= 0:
        raise ValueError('Require low <= high, gamma > 0 and contrast > 0.')
    data = np.asarray(data, dtype=np.float64)
    finite = np.isfinite(data)
    with np.errstate(invalid='ignore', over='ignore'):
        normalized = (np.full(data.shape, .5) if high == low else
                      np.clip((data-low)/(high-low), 0., 1.))
        mapped = np.clip((normalized-.5)*contrast+.5+brightness, 0., 1.)**gamma
    return np.where(finite, mapped, np.nan)


def display_image(data, low=1, high=99.5, gamma=1, brightness=0, contrast=1, mode='Percentile'):
    """Display-only normalization; gamma < 1 brightens midtones."""
    lo, hi = display_levels(data, low, high, mode)
    return tone_map(data, lo, hi, gamma, brightness, contrast)


def tone_midpoint(low, high, brightness=0., contrast=1.):
    """Return the input position and pre-gamma value of a draggable midtone.

    Prefer the middle of the cutoff interval. If brightness/contrast clip it,
    choose a reachable, unsaturated midtone instead. None means gamma cannot
    change any point on the curve (or the data are uniform).
    """
    if high <= low or contrast <= 0:
        return None
    base = .5+brightness
    if 0. < base < 1.:
        return (low+(high-low)*.5, base)
    a = max(0., .5+brightness-.5*contrast)
    b = min(1., .5+brightness+.5*contrast)
    if b <= a:
        return None
    base = (a+b)*.5
    t = float(np.clip(.5+(base-.5-brightness)/contrast, 0., 1.))
    return low+(high-low)*t, base


def tone_gamma(base, output):
    """Invert output = base**gamma; keep dragging away from singular endpoints."""
    if not 0. < base < 1. or not math.isfinite(output):
        raise ValueError('Gamma handle must have an unsaturated input.')
    return float(np.clip(math.log(float(np.clip(output, 1e-6, 1.-1e-6)))/math.log(base), .01, 100.))


def tone_input_range(data_range, levels, fit=True):
    """Graph domain: a padded cutoff interval or full data range plus cutoffs."""
    low, high = levels
    if not fit or high <= low:
        low, high = min(low, data_range[0]), max(high, data_range[1])
    if high <= low:
        pad = max(abs(low)*.05, 1e-9)
    else:
        pad = (high-low)*.08
    return low-pad, high+pad


def tone_drag_cutoff(which, value, low, high, decimals=9):
    """Constrain a dragged cutoff to the numerical controls' precision and range."""
    gap = max(10.**(-decimals), abs(low)*1e-14, abs(high)*1e-14)
    if which == 'low':
        low = min(float(value), high-gap)
    elif which == 'high':
        high = max(float(value), low+gap)
    else:
        raise ValueError('Unknown cutoff handle.')
    return low, high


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



def real_levels(data):
    """Finite raw min/max; expand a constant range to show neutral gray."""
    a = np.asarray(data, dtype=np.float64)
    finite = a[np.isfinite(a)]
    if not finite.size:
        return 0., 1., 'No finite detector sums'
    lo, hi = float(finite.min()), float(finite.max())
    if lo == hi:
        delta = max(abs(lo)*.01, 1e-12)
        return lo-delta, hi+delta, f'Uniform sum: {lo:.6g}'
    return lo, hi, f'Sum {lo:.5g} to {hi:.5g} | {finite.size:,}/{a.size:,} finite'


def grayscale_bytes(data, low, high):
    """Display mapping only. No modification to the original array."""
    a = np.asarray(data, dtype=np.float64)
    with np.errstate(invalid='ignore', over='ignore'):
        a = np.clip((a-low)/(high-low), 0, 1)
    return np.ascontiguousarray(np.where(np.isfinite(a), a*255, 0).astype(np.uint8))


def roi_from_drag(shape, start, end, previous=None):
    ny, nx = shape
    x, y = end
    if previous is not None:
        ox, oy, w, h = previous
        return (int(np.clip(round(ox+x-start[0]), 0, nx-w)),
                int(np.clip(round(oy+y-start[1]), 0, ny-h)), w, h)
    ix = lambda v: int(np.clip(math.floor(v+.5), 0, nx-1))
    iy = lambda v: int(np.clip(math.floor(v+.5), 0, ny-1))
    xa, xb = sorted((ix(start[0]), ix(x)))
    ya, yb = sorted((iy(start[1]), iy(y)))
    return xa, ya, xb-xa+1, yb-ya+1


def detector_from_drag(shape, kind, start, end, old):
    qy, qx = shape
    cx, cy, ri, ro = old
    x, y = end
    if kind == 'move':
        cx = float(np.clip(cx+x-start[0], 0, qx-1))
        cy = float(np.clip(cy+y-start[1], 0, qy-1))
    elif kind == 'center':
        cx, cy = float(np.clip(x, 0, qx-1)), float(np.clip(y, 0, qy-1))
    elif kind == 'inner':
        ri = min(math.hypot(x-cx, y-cy), max(0., ro-.1))
    else:
        ro = max(ri+.1, math.hypot(x-cx, y-cy))
    return cx, cy, ri, ro


# Import Qt only when launching the GUI, so core functions remain usable in scripts.
def make_gui_classes():
    from PySide6 import QtCore as C, QtGui as G, QtWidgets as W
    Qt = C.Qt
    L = Qt.MouseButton.LeftButton
    R = Qt.MouseButton.RightButton
    M = Qt.MouseButton.MiddleButton
    SHIFT = Qt.KeyboardModifier.ShiftModifier
    CTRL = Qt.KeyboardModifier.ControlModifier
    ALT = Qt.KeyboardModifier.AltModifier
    ACCENT = {'real': '#f5b65b', 'diff': '#55d6e8'}

    class ImageView(W.QWidget):
        changed = C.Signal(object)
        finished = C.Signal()
        hovered = C.Signal(str)
        def __init__(self, kind):
            super().__init__()
            self.kind = kind
            self.shape = None
            self.geometry_value = None
            self.raw = None
            self.image = G.QImage()
            self.zoom = 1.
            self.pan = C.QPointF()
            self.drag = None
            self.pan_mode = False
            self.setMinimumSize(120, 120)
            self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Expanding)
            self.setMouseTracking(True)
            pixmap = G.QPixmap(25, 25)
            pixmap.fill(Qt.GlobalColor.transparent)
            painter = G.QPainter(pixmap)
            painter.setPen(G.QPen(G.QColor("#00BFFF"), 2))
            painter.drawLine(12, 0, 12, 24)
            painter.drawLine(0, 12, 24, 12)
            painter.end()
            self.blue_cursor = G.QCursor(pixmap, 12, 12)
            self.setCursor(self.blue_cursor)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        def set_shape(self, shape):
            self.shape = shape
            self.image = G.QImage()
            self.raw = None
            self.drag = None
            self.fit()

        def set_image(self, data, levels, raw):
            if self.shape != data.shape:
                self.set_shape(data.shape)
            self.raw = raw
            buf = grayscale_bytes(data, *levels)
            h, w = buf.shape
            # Align scan lines to 32 bits for Qt, including odd image widths.
            if w % 4:
                buf = np.pad(buf, ((0, 0), (0, (-w) % 4)), mode='constant')
            self.image = G.QImage(buf.data, w, h, buf.strides[0], G.QImage.Format.Format_Grayscale8).copy()
            self.update()

        def fit(self):
            self.zoom = 1.
            self.pan = C.QPointF()
            self.update()

        def scale(self):
            if self.shape is None:
                return 1.
            h, w = self.shape
            return max(.001, min(max(1, self.width()-16)/w, max(1, self.height()-16)/h)*self.zoom)

        def image_rect(self):
            h, w = self.shape
            s = self.scale()
            return C.QRectF((self.width()-w*s)/2+self.pan.x(), (self.height()-h*s)/2+self.pan.y(), w*s, h*s)

        def data_pos(self, p):
            rect = self.image_rect()
            return ((p.x()-rect.x())/self.scale()-.5, (p.y()-rect.y())/self.scale()-.5)

        def screen_pos(self, x, y):
            rect = self.image_rect()
            return C.QPointF(rect.x()+(x+.5)*self.scale(), rect.y()+(y+.5)*self.scale())

        def paintEvent(self, event):
            p = G.QPainter(self)
            p.fillRect(self.rect(), G.QColor('#0b0e13'))
            if self.shape is None:
                p.setPen(G.QColor('#8190a4'))
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, 'Open a dataset to begin')
                return
            rect = self.image_rect()
            p.fillRect(rect, G.QColor('#151b24'))
            if not self.image.isNull():
                p.setRenderHint(G.QPainter.RenderHint.SmoothPixmapTransform, False)
                p.drawImage(rect, self.image)
            else:
                p.setPen(G.QColor('#8190a4'))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'Calculating image...')
            if self.geometry_value is None:
                return
            p.setRenderHint(G.QPainter.RenderHint.Antialiasing, True)
            color = G.QColor(ACCENT[self.kind])
            pen = G.QPen(color, 1.7)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            s = self.scale()
            if self.kind == 'real':
                x, y, w, h = self.geometry_value
                a = self.screen_pos(x-.5, y-.5)
                r = C.QRectF(a.x(), a.y(), w*s, h*s)
                p.drawRect(r)
                p.setBrush(color)
                for point in (r.topLeft(), r.topRight(), r.bottomLeft(), r.bottomRight()):
                    p.drawRect(C.QRectF(point.x()-2.5, point.y()-2.5, 5, 5))
            else:
                cx, cy, ri, ro = self.geometry_value
                center = self.screen_pos(cx, cy)
                p.drawEllipse(center, ro*s, ro*s)
                if ri > 0:
                    pen.setStyle(Qt.PenStyle.DashLine)
                    p.setPen(pen)
                    p.drawEllipse(center, ri*s, ri*s)
                p.setPen(G.QPen(color, 1.3))
                p.drawLine(center+C.QPointF(-5, 0), center+C.QPointF(5, 0))
                p.drawLine(center+C.QPointF(0, -5), center+C.QPointF(0, 5))

        def mousePressEvent(self, event):
            if self.shape is None or self.geometry_value is None:
                return
            p = event.position()
            b, mods = event.button(), event.modifiers()
            if b == M or (b == L and (self.pan_mode or mods & ALT)):
                self.drag = ('pan', p, C.QPointF(self.pan))
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
                return
            if b not in (L, R) or not self.image_rect().contains(p):
                return
            x, y = self.data_pos(p)
            old = self.geometry_value
            if self.kind == 'real':
                ox, oy, w, h = old
                inside = ox-.5 <= x <= ox+w-.5 and oy-.5 <= y <= oy+h-.5
                kind = 'move' if b == R or (inside and not mods & CTRL) else 'draw'
                if b == L and not mods & CTRL and min(w, h)*self.scale() > 16:
                    # Corner handles resize around the opposite pixel.
                    corners = [(ox, oy), (ox+w-1, oy), (ox, oy+h-1), (ox+w-1, oy+h-1)]
                    edges = [(ox-.5, oy-.5), (ox+w-.5, oy-.5), (ox-.5, oy+h-.5), (ox+w-.5, oy+h-.5)]
                    distances = [math.hypot(x-a, y-b) for a, b in edges]
                    i = int(np.argmin(distances))
                    if distances[i]*self.scale() <= 7:
                        self.drag = ('draw', corners[3-i], old)
                        self.update_selection(p)
                        return
            else:
                cx, cy, ri, ro = old
                dist = math.hypot(x-cx, y-cy)
                tolerance = 7/self.scale()
                if b == R:
                    kind = 'inner' if mods & SHIFT else 'outer'
                elif ri > 0 and abs(dist-ri) <= tolerance and abs(dist-ri) < abs(dist-ro):
                    kind = 'inner'
                elif abs(dist-ro) <= tolerance:
                    kind = 'outer'
                else:
                    kind = 'move' if dist <= ro else 'center'
            self.drag = (kind, (x, y), old)
            self.update_selection(p)

        def update_selection(self, p):
            kind, start, old = self.drag
            if kind == 'pan':
                self.pan = old+p-start
                self.update()
                return
            end = self.data_pos(p)
            if self.kind == 'real':
                val = roi_from_drag(self.shape, start, end, old if kind == 'move' else None)
            else:
                val = detector_from_drag(self.shape, kind, start, end, old)
            self.changed.emit(val)

        def mouseMoveEvent(self, event):
            if self.shape is None:
                return
            p = event.position()
            if self.drag:
                self.update_selection(p)
            x, y = self.data_pos(p)
            ix, iy = math.floor(x+.5), math.floor(y+.5)
            if self.raw is not None and 0 <= iy < self.shape[0] and 0 <= ix < self.shape[1]:
                self.hovered.emit(f'x {ix}   y {iy}   |   {self.raw[iy, ix]:.6g}')
            else:
                self.hovered.emit('')

        def leaveEvent(self, event):
            self.hovered.emit('')

        def mouseReleaseEvent(self, event):
            if self.drag is not None:
                self.update_selection(event.position())
                was_pan = self.drag[0] == 'pan'
                self.drag = None
                self.setCursor(Qt.CursorShape.OpenHandCursor if self.pan_mode else self.blue_cursor)
                if not was_pan:
                    self.finished.emit()

        def wheelEvent(self, event):
            if self.shape is None:
                return
            p = event.position()
            x, y = self.data_pos(p)
            self.zoom = float(np.clip(self.zoom*1.2**(event.angleDelta().y()/120), .15, 100))
            self.pan += p-self.screen_pos(x, y)
            self.update()
            event.accept()

        def mouseDoubleClickEvent(self, event):
            if self.pan_mode or event.button() == M:
                self.fit()

    class RadialPlot(W.QWidget):
        """Lightweight native Qt line plot; no extra plotting dependencies."""
        def __init__(self):
            super().__init__()
            self.profile = None
            self.detector = None
            self.note = ''
            self.log_intensity = False
            self.x_limits = (None, None)
            self.y_limits = {False: (None, None), True: (None, None)}
            self.plot_rect = None
            self.plot_ranges = None
            self.axes_button = W.QToolButton(self, text='Axes...')
            self.axes_button.setToolTip('Set radius/intensity limits. Blank = automatic. Double-click plot to reset.')
            self.axes_button.clicked.connect(self.edit_axes)
            self.setMinimumHeight(130)
            self.setMinimumWidth(120)
            self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Expanding)

        def set_profile(self, profile, detector, note=''):
            self.profile, self.detector, self.note = profile, detector, note
            self.update()

        def set_log_intensity(self, enabled):
            self.log_intensity = bool(enabled)
            self.update()

        def set_axis_limits(self, x_limits=(None, None), y_limits=(None, None)):
            validate_profile_limits(x_limits, y_limits, self.log_intensity)
            if self.profile is not None:
                profile_axis_data(self.profile[0], self.profile[1], x_limits, y_limits, self.log_intensity)
            self.x_limits = tuple(x_limits)
            self.y_limits[self.log_intensity] = tuple(y_limits)
            self.update()

        def reset_axes(self):
            self.x_limits = (None, None)
            self.y_limits = {False: (None, None), True: (None, None)}
            self.update()

        def resizeEvent(self, event):
            size = self.axes_button.sizeHint()
            self.axes_button.setGeometry(max(0, self.width()-size.width()-6), 2, size.width(), 23)
            super().resizeEvent(event)

        def edit_axes(self):
            dialog = W.QDialog(self)
            dialog.setWindowTitle('Radial profile axes')
            layout = W.QVBoxLayout(dialog)
            note = W.QLabel('Leave any field blank for automatic scaling. Automatic intensity limits follow the visible radius range. Intensity values are in original units, including in log mode.')
            note.setWordWrap(True)
            layout.addWidget(note)
            form = W.QFormLayout()
            fields = []
            for label, value in zip(('Radius minimum (px)', 'Radius maximum (px)', 'Intensity minimum', 'Intensity maximum'), (*self.x_limits, *self.y_limits[self.log_intensity])):
                field = W.QLineEdit('' if value is None else repr(value))
                field.setPlaceholderText('Auto')
                form.addRow(label, field)
                fields.append(field)
            layout.addLayout(form)
            if self.log_intensity:
                layout.addWidget(W.QLabel('Log scale: intensity limits must be greater than zero.'))
            error = W.QLabel('')
            error.setStyleSheet('color: #ff9999;')
            error.setWordWrap(True)
            layout.addWidget(error)
            buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel | W.QDialogButtonBox.StandardButton.Reset)
            layout.addWidget(buttons)
            def apply():
                try:
                    values = [float(f.text()) if f.text().strip() else None for f in fields]
                    self.set_axis_limits(values[:2], values[2:])
                except (ValueError, OverflowError) as exc:
                    error.setText(str(exc))
                    return
                dialog.accept()
            def reset():
                self.reset_axes()
                dialog.accept()
            buttons.accepted.connect(apply)
            buttons.rejected.connect(dialog.reject)
            buttons.button(W.QDialogButtonBox.StandardButton.Reset).clicked.connect(reset)
            dialog.resize(390, dialog.sizeHint().height())
            dialog.exec()

        def wheelEvent(self, event):
            if self.plot_rect is None or self.plot_ranges is None or not self.plot_rect.contains(event.position()):
                event.ignore()
                return
            steps = event.angleDelta().y()/120
            if not steps:
                event.ignore()
                return
            factor = 1.25**float(np.clip(-steps, -10, 10))
            rect = self.plot_rect
            (xlo, xhi), (lo, hi) = self.plot_ranges
            fx = (event.position().x()-rect.left())/rect.width()
            fy = (rect.bottom()-event.position().y())/rect.height()
            def zoom(a, b, f):
                center = a+(b-a)*f
                return center+(a-center)*factor, center+(b-center)*factor
            modifiers = event.modifiers()
            x_limits, y_limits = self.x_limits, self.y_limits[self.log_intensity]
            try:
                if not (modifiers & CTRL):
                    a, b = zoom(xlo, xhi, fx)
                    x_limits = (max(0., a), b)
                if not (modifiers & SHIFT):
                    a, b = zoom(lo, hi, fy)
                    y_limits = (10.**a, 10.**b) if self.log_intensity else (a, b)
                self.set_axis_limits(x_limits, y_limits)
            except (ValueError, OverflowError):
                pass  # Ignore zoom beyond representable numeric ranges.
            event.accept()

        def mouseDoubleClickEvent(self, event):
            if event.button() == L:
                self.reset_axes()
                event.accept()
            else:
                super().mouseDoubleClickEvent(event)

        def paintEvent(self, event):
            self.plot_rect = self.plot_ranges = None
            p = G.QPainter(self)
            p.fillRect(self.rect(), G.QColor('#0b0e13'))
            p.setRenderHint(G.QPainter.RenderHint.Antialiasing, True)
            p.setPen(G.QColor('#a9b8ca'))
            title = 'RADIAL MEAN INTENSITY' + (' (LOG)' if self.log_intensity else '') + (' | '+self.note if self.note else '')
            title_width = max(1, self.width()-self.axes_button.width()-24)
            p.drawText(C.QRectF(10, 3, title_width, 20),
                       Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                       p.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, title_width))
            if self.profile is None or not np.isfinite(self.profile[1]).any():
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter,
                           'Waiting for finite diffraction data')
                return
            radius, mean, counts = self.profile
            try:
                mean, (xlo, xhi), (lo, hi) = profile_axis_data(radius, mean, self.x_limits, self.y_limits[self.log_intensity], self.log_intensity)
            except ValueError as exc:
                p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, str(exc))
                return
            def tick_label(v):
                if not self.log_intensity: return f'{v:.3g}'
                # Avoid overflow/underflow at the ends of the float64 range.
                if -300 <= v <= 300: return f'{10.0**v:.3g}'
                exponent = math.floor(v)
                return f'{10.0**(v-exponent):.3g}e{exponent:+d}'
            fm = p.fontMetrics()
            left = max(52, max(fm.horizontalAdvance(tick_label(v)) for v in np.linspace(lo, hi, 4))+13)
            rect = C.QRectF(left, 27, self.width()-left-12, self.height()-65)
            if rect.width() < 20 or rect.height() < 20: return
            self.plot_rect = rect
            self.plot_ranges = ((xlo, xhi), (lo, hi))
            def xp(v): return rect.left()+(v-xlo)/(xhi-xlo)*rect.width()
            def yp(v): return rect.bottom()-(v-lo)/(hi-lo)*rect.height()
            for i in range(4):
                v = lo+(hi-lo)*i/3
                y = yp(v)
                p.setPen(G.QPen(G.QColor('#263244'), 1))
                p.drawLine(C.QPointF(rect.left(), y), C.QPointF(rect.right(), y))
                p.setPen(G.QColor('#a9b8ca'))
                p.drawText(C.QRectF(1, y-8, left-7, 16), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, tick_label(v))
            p.setPen(G.QPen(G.QColor('#64748b'), 1))
            p.drawLine(rect.bottomLeft(), rect.bottomRight())
            p.drawLine(rect.bottomLeft(), rect.topLeft())
            nticks = max(2, min(5, int(rect.width()/72)+1))
            for i in range(nticks):
                v = xlo+(xhi-xlo)*i/(nticks-1)
                x = xp(v)
                p.drawLine(C.QPointF(x, rect.bottom()), C.QPointF(x, rect.bottom()+4))
                align = Qt.AlignmentFlag.AlignHCenter
                tick_rect = C.QRectF(x-36, rect.bottom()+5, 72, 15)
                if i == 0:
                    tick_rect.moveLeft(x); align = Qt.AlignmentFlag.AlignLeft
                elif i == nticks-1:
                    tick_rect.moveRight(x); align = Qt.AlignmentFlag.AlignRight
                p.drawText(tick_rect, align | Qt.AlignmentFlag.AlignVCenter, f'{v:.4g}')
            p.drawText(C.QRectF(rect.left(), rect.bottom()+20, rect.width(), 16),
                       Qt.AlignmentFlag.AlignCenter, 'Radius (px)')
            # Mark virtual detector radii, without restricting the average.
            if self.detector is not None:
                for r in self.detector[2:]:
                    if xlo < r < xhi:
                        pen = G.QPen(G.QColor('#f5b65b'), 1)
                        pen.setStyle(Qt.PenStyle.DashLine)
                        p.setPen(pen)
                        p.drawLine(C.QPointF(xp(r), rect.top()), C.QPointF(xp(r), rect.bottom()))
            p.save()
            p.setClipRect(rect)
            p.setPen(G.QPen(G.QColor(ACCENT['diff']), 1.6))
            path = G.QPainterPath()
            previous = None
            for r, v in zip(radius, mean):
                if not np.isfinite(v):
                    previous = None
                    continue
                current = (float(r), float(v))
                if xlo <= r <= xhi and lo <= v <= hi:
                    p.drawPoint(C.QPointF(xp(r), yp(v)))
                if previous is not None:
                    segment = clip_profile_segment(previous, current, (xlo, xhi), (lo, hi))
                    if segment is not None:
                        a, b = segment
                        path.moveTo(C.QPointF(xp(a[0]), yp(a[1])))
                        path.lineTo(C.QPointF(xp(b[0]), yp(b[1])))
                previous = current
            p.drawPath(path)
            p.restore()
            if not np.isfinite(mean).any():
                p.setPen(G.QColor('#a9b8ca'))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'No positive intensities for log scale' if self.log_intensity else 'No finite intensities')

    class ToneCurve(W.QWidget):
        """Histogram and draggable transfer function in physical intensity units."""
        edited = C.Signal(object)

        def __init__(self):
            super().__init__()
            self.finite = np.empty(0, dtype=np.float64)
            self.data_range = (0., 1.)
            self.mapping = None
            self.input_range = (0., 1.)
            self.fit_mode = True
            self.needs_fit = True
            self.drag = None
            self.hist_key = None
            self.hist = None
            self.setMinimumHeight(185)
            self.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Fixed)
            self.setMouseTracking(True)
            self.setToolTip('Drag dark/light handles horizontally to set intensity cutoffs. Drag cyan handle vertically to change gamma. Histogram heights use log counts.')

        def sizeHint(self):
            return C.QSize(230, 190)

        def set_data(self, data):
            self.finite = (np.asarray(data, dtype=np.float64)[np.isfinite(data)]
                           if data is not None else np.empty(0, dtype=np.float64))
            self.data_range = ((float(self.finite.min()), float(self.finite.max()))
                               if self.finite.size else (0., 1.))
            self.hist_key = None
            self.needs_fit = True
            if not self.finite.size:
                self.mapping = None
                self.drag = None
            self.update()

        def set_mapping(self, levels, gamma, brightness, contrast):
            self.mapping = (*levels, gamma, brightness, contrast)
            if self.drag is None:
                lo, hi = self.input_range
                if self.needs_fit or levels[0] < lo or levels[1] > hi:
                    self.fit_range(self.fit_mode)
            self.update()

        def fit_range(self, fit=True):
            self.fit_mode = bool(fit)
            if self.mapping is not None:
                self.input_range = tone_input_range(self.data_range, self.mapping[:2], self.fit_mode)
            self.needs_fit = False
            self.hist_key = None
            self.update()

        def plot_rect(self):
            return C.QRectF(32., 10., max(1., self.width()-44.), max(1., self.height()-48.))

        def screen_point(self, x, y):
            rect = self.plot_rect()
            lo, hi = self.input_range
            return C.QPointF(rect.left()+(x-lo)/(hi-lo)*rect.width(), rect.bottom()-y*rect.height())

        def handles(self):
            if self.mapping is None or not self.finite.size:
                return {}
            low, high, gamma, brightness, contrast = self.mapping
            if low == high:
                return {}
            ends = tone_map(np.array([low, high]), *self.mapping)
            result = {'low': self.screen_point(low, float(ends[0])),
                      'high': self.screen_point(high, float(ends[1]))}
            mid = tone_midpoint(low, high, brightness, contrast)
            if mid is not None:
                x, base = mid
                result['gamma'] = self.screen_point(x, base**gamma)
            return result

        def paintEvent(self, event):
            p = G.QPainter(self)
            p.setRenderHint(G.QPainter.RenderHint.Antialiasing)
            p.fillRect(self.rect(), G.QColor('#101720'))
            rect = self.plot_rect()
            p.setPen(G.QPen(G.QColor('#354154'), 1))
            p.drawRect(rect)
            if self.mapping is None or not self.finite.size:
                p.setPen(G.QColor('#a9b8ca'))
                p.drawText(rect, Qt.AlignmentFlag.AlignCenter, 'Waiting for diffraction')
                p.end()
                return
            xmin, xmax = self.input_range
            p.save()
            p.setClipRect(rect)
            if self.hist_key != self.input_range:
                counts, edges = np.histogram(self.finite, bins=80, range=self.input_range)
                self.hist = (np.log1p(counts.astype(float)), edges)
                self.hist_key = self.input_range
            counts, edges = self.hist
            peak = max(1., float(counts.max()))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(G.QColor('#39495e'))
            for count, a, b in zip(counts, edges[:-1], edges[1:]):
                left = self.screen_point(a, 0).x()
                right = self.screen_point(b, 0).x()
                h = count/peak*rect.height()*.88
                p.drawRect(C.QRectF(left, rect.bottom()-h, max(0., right-left), h))
            p.setPen(G.QPen(G.QColor('#435166'), 1))
            for t in (.25, .5, .75):
                p.drawLine(self.screen_point(xmin, t), self.screen_point(xmax, t))
            p.setPen(G.QPen(G.QColor('#78879a'), 1, Qt.PenStyle.DashLine))
            p.drawLine(self.screen_point(xmin, 0), self.screen_point(xmax, 1))
            low, high, gamma, brightness, contrast = self.mapping
            knots = [low, high]
            if high > low:
                knots += [low+(high-low)*float(np.clip(.5+(v-.5-brightness)/contrast, 0., 1.)) for v in (0., 1.)]
                knots += list(np.linspace(low, high, 128))
            x = np.unique(np.clip(np.r_[np.linspace(xmin, xmax, 180), knots], xmin, xmax))
            y = tone_map(x, *self.mapping)
            path = G.QPainterPath()
            for i, (a, b) in enumerate(zip(x, y)):
                point = self.screen_point(float(a), float(b))
                if i == 0: path.moveTo(point)
                else: path.lineTo(point)
            p.setPen(G.QPen(G.QColor('#55d6e8'), 2))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(path)
            p.restore()
            for name, point in self.handles().items():
                if not rect.adjusted(-1., -1., 1., 1.).contains(point): continue
                color = {'low': '#111820', 'high': '#f3f7fc', 'gamma': '#55d6e8'}[name]
                p.setPen(G.QPen(G.QColor('#f5b65b' if name == self.drag else '#a9b8ca'), 1.5))
                p.setBrush(G.QColor(color))
                p.drawEllipse(point, 5.5, 5.5)
            p.setPen(G.QColor('#a9b8ca'))
            font = p.font()
            font.setPixelSize(10)
            p.setFont(font)
            for y, label in [(0., '0'), (.5, '.5'), (1., '1')]:
                pos = self.screen_point(xmin, y)
                p.drawText(C.QRectF(0, pos.y()-7, 27, 14), Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)
            for t, align in [(0., Qt.AlignmentFlag.AlignLeft), (.5, Qt.AlignmentFlag.AlignHCenter), (1., Qt.AlignmentFlag.AlignRight)]:
                x = xmin+(xmax-xmin)*t
                # Separate label slots prevent overlap in a narrow inspector.
                w = rect.width()/3
                p.drawText(C.QRectF(rect.left()+2*t*w, rect.bottom()+6, w, 14), align | Qt.AlignmentFlag.AlignVCenter, f'{x:.3g}')
            p.drawText(C.QRectF(rect.left(), rect.bottom()+22, rect.width(), 15), Qt.AlignmentFlag.AlignCenter, 'Input intensity')
            p.end()

        def hit_handle(self, pos):
            handles = self.handles()
            rect = self.plot_rect().adjusted(-1., -1., 1., 1.)
            distances = [(math.hypot(pos.x()-p.x(), pos.y()-p.y()), name)
                         for name, p in handles.items() if rect.contains(p)]
            if not distances: return None
            distance, name = min(distances)
            return name if distance <= 12. else None

        def mousePressEvent(self, event):
            if event.button() == L:
                self.drag = self.hit_handle(event.position())
                if self.drag:
                    self.setCursor(Qt.CursorShape.SizeVerCursor if self.drag == 'gamma' else Qt.CursorShape.SizeHorCursor)
                    self.update()
                    event.accept()
                    return
            super().mousePressEvent(event)

        def mouseMoveEvent(self, event):
            if self.drag and self.mapping is not None and event.buttons() & L:
                rect = self.plot_rect()
                low, high, gamma, brightness, contrast = self.mapping
                if self.drag == 'gamma':
                    mid = tone_midpoint(low, high, brightness, contrast)
                    if mid is not None:
                        output = (rect.bottom()-event.position().y())/rect.height()
                        self.edited.emit(('gamma', tone_gamma(mid[1], output)))
                else:
                    t = float(np.clip((event.position().x()-rect.left())/rect.width(), 0., 1.))
                    lo, hi = self.input_range
                    value = lo+(hi-lo)*t
                    self.edited.emit((self.drag, value))
                event.accept()
                return
            handle = self.hit_handle(event.position())
            self.setCursor(Qt.CursorShape.SizeVerCursor if handle == 'gamma' else Qt.CursorShape.SizeHorCursor if handle else Qt.CursorShape.ArrowCursor)
            super().mouseMoveEvent(event)

        def mouseReleaseEvent(self, event):
            if event.button() == L and self.drag:
                self.drag = None
                self.unsetCursor()
                self.update()
                event.accept()
                return
            super().mouseReleaseEvent(event)


    class Section(W.QWidget):
        def __init__(self, title, expanded=True):
            super().__init__()
            layout = W.QVBoxLayout(self)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.setSpacing(5)
            self.header = W.QToolButton(text=title, checkable=True, checked=expanded)
            self.header.setObjectName('section')
            self.header.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
            self.header.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
            self.header.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Fixed)
            self.body = W.QWidget()
            self.form = W.QVBoxLayout(self.body)
            self.form.setContentsMargins(8, 2, 8, 8)
            self.form.setSpacing(6)
            layout.addWidget(self.header)
            layout.addWidget(self.body)
            self.body.setVisible(expanded)
            self.header.toggled.connect(self.toggle)
        def toggle(self, value):
            self.body.setVisible(value)
            self.header.setArrowType(Qt.ArrowType.DownArrow if value else Qt.ArrowType.RightArrow)

    class MainWindow(W.QMainWindow):
        def __init__(self):
            super().__init__()
            self.setWindowTitle(f'Read4D {VERSION} | 4D-STEM workspace')
            self.setMinimumSize(680, 420)
            self.source = None
            self.loading = None
            self.radial = None
            self.dragging = set()
            self.preview_completed = {}
            self.preview_data = {}
            self.cache_directory = default_cache_dir()
            self.raw = {'real': None, 'diff': None}
            self.roi = (0, 0, 1, 1)
            self.detector = (0., 0., 0., 1.)
            self.jobs = {}
            self.completed = {}
            self.dirty = set()
            self.serial = 0
            self.events = queue.Queue()
            self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix='read4d')
            self.syncing = False
            self.last_valid_detector = self.detector
            self.profile_data = None
            self.profile_center = None
            self.profile_result = None
            self.tone_levels_cache = None
            self.views, self.job_labels, self.stats, self.hover_labels, self.job_bars = {}, {}, {}, {}, {}
            self.build()
            self.poll_timer = C.QTimer(self, interval=35)
            self.poll_timer.timeout.connect(self.poll)
            self.poll_timer.start()
            self.live_timer = C.QTimer(self, interval=LIVE_UPDATE_MS)
            self.live_timer.timeout.connect(self.flush)
            self.live_timer.start()
            self.statusBar().showMessage('Open a tomo4D slice/subvolume or ARINA master file.')

        def label(self, text, name='muted', wrap=False):
            w = W.QLabel(text)
            w.setObjectName(name)
            w.setWordWrap(wrap)
            return w

        def button(self, text, callback, primary=False):
            b = W.QPushButton(text)
            if primary:
                b.setObjectName('primary')
            b.clicked.connect(callback)
            return b

        def build(self):
            toolbar = W.QToolBar('Workspace')
            toolbar.setMovable(False)
            self.addToolBar(toolbar)
            brand = self.label('  Read4D  ', 'brand')
            toolbar.addWidget(brand)
            toolbar.addSeparator()
            for text, cb, key in [('Open HDF5', self.open_file, 'Ctrl+O'), ('Demo', self.demo, None), ('Export arrays', self.save_arrays, 'Ctrl+S'), ('Cancel', self.cancel_jobs, None), ('Cache manager', self.manage_cache, None), ('Build radial cache', self.rebuild_radial, None)]:
                a = G.QAction(text, self)
                if key: a.setShortcut(G.QKeySequence(key))
                a.triggered.connect(cb)
                toolbar.addAction(a)
            spacer = W.QWidget()
            spacer.setSizePolicy(W.QSizePolicy.Policy.Expanding, W.QSizePolicy.Policy.Preferred)
            toolbar.addWidget(spacer)
            self.inspector_action = G.QAction('Inspector', self, checkable=True, checked=True)
            toolbar.addAction(self.inspector_action)
            fullscreen = G.QAction('Full screen', self, checkable=True)
            fullscreen.setShortcut(G.QKeySequence('F11'))
            fullscreen.toggled.connect(lambda on: self.showFullScreen() if on else self.showMaximized())
            toolbar.addAction(fullscreen)
            self.inspector_action.setShortcut(G.QKeySequence('Ctrl+I'))
            central = W.QWidget()
            self.setCentralWidget(central)
            main = W.QVBoxLayout(central)
            main.setContentsMargins(8, 6, 8, 6)
            main.setSpacing(6)
            self.info = self.label('NO DATASET  |  Open HDF5 or create a demo', 'dataset')
            self.progress_bar = W.QProgressBar()
            self.progress_bar.setRange(0, 100)
            self.progress_bar.setMaximumHeight(18)
            self.progress_bar.hide()
            self.statusBar().addPermanentWidget(self.progress_bar)
            self.info.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
            main.addWidget(self.info)
            self.workspace = W.QSplitter(Qt.Orientation.Horizontal)
            self.workspace.setChildrenCollapsible(False)
            main.addWidget(self.workspace, 1)
            self.image_split = W.QSplitter(Qt.Orientation.Horizontal)
            self.image_split.setChildrenCollapsible(False)
            self.workspace.addWidget(self.image_split)
            for k, title, subtitle in [('real', 'REAL SPACE', 'Virtual detector sum'), ('diff', 'DIFFRACTION', 'Mean over scan ROI')]:
                panel = W.QFrame(objectName='imagePanel')
                layout = W.QVBoxLayout(panel)
                layout.setContentsMargins(0, 0, 0, 0)
                layout.setSpacing(0)
                header = W.QWidget(objectName='imageHeader')
                row = W.QHBoxLayout(header)
                row.setContentsMargins(10, 5, 8, 5)
                title_label = self.label(title, 'imageTitle')
                title_label.setStyleSheet(f'color: {ACCENT[k]}; font-weight: 700;')
                row.addWidget(title_label)
                row.addStretch()
                view = self.views[k] = ImageView(k)
                pan = W.QToolButton(text='Pan', checkable=True)
                pan.toggled.connect(lambda on, v=view: self.set_pan(v, on))
                if k == 'diff':
                    self.clean_toggle = W.QToolButton(text='Clean pixels', checkable=True)
                    self.clean_toggle.setToolTip('Toggle burned-pixel cleaning (display only). Threshold is in the inspector.')
                    row.addWidget(self.clean_toggle)
                    self.profile_toggle = W.QToolButton(text='Radial', checkable=True)
                    self.profile_toggle.setToolTip('Show radial mean intensity below diffraction. Center follows the virtual detector.')
                    row.addWidget(self.profile_toggle)
                    self.profile_log = W.QToolButton(text='Log intensity', checkable=True)
                    self.profile_log.setToolTip('Use logarithmic intensity axis for the radial profile')
                    self.profile_log.hide()
                    row.addWidget(self.profile_log)
                row.addWidget(pan)
                row.addWidget(self.button('Fit', view.fit))
                layout.addWidget(header)
                if k == 'real':
                    image_row = W.QHBoxLayout()
                    image_row.setContentsMargins(0, 0, 0, 0)
                    image_row.setSpacing(0)
                    image_row.addWidget(view, 1)
                    self.z_panel = W.QWidget(objectName='zPanel')
                    self.z_panel.setFixedWidth(58)
                    z_layout = W.QVBoxLayout(self.z_panel)
                    z_layout.setContentsMargins(4, 8, 4, 8)
                    z_layout.setSpacing(4)
                    self.z_label = self.label('Z', 'imageTitle')
                    self.z_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    z_layout.addWidget(self.z_label)
                    self.z_value = self.label('0', 'small')
                    self.z_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    z_layout.addWidget(self.z_value)
                    self.z_slider = W.QSlider(Qt.Orientation.Vertical)
                    self.z_slider.setRange(0, 0)
                    self.z_slider.setTracking(True)
                    self.z_slider.setToolTip('Z index within saved subvolume (0-based). Use arrow keys or drag.')
                    z_layout.addWidget(self.z_slider, 1, Qt.AlignmentFlag.AlignHCenter)
                    self.z_range = self.label('0–0', 'small')
                    self.z_range.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    z_layout.addWidget(self.z_range)
                    self.z_slider.valueChanged.connect(self.change_z)
                    self.z_slider.sliderReleased.connect(self.finish_z)
                    image_row.addWidget(self.z_panel)
                    self.z_panel.hide()
                    layout.addLayout(image_row, 1)
                else:
                    self.diff_split = W.QSplitter(Qt.Orientation.Vertical)
                    self.diff_split.setChildrenCollapsible(False)
                    self.diff_split.addWidget(view)
                    self.profile_plot = RadialPlot()
                    self.profile_plot.setToolTip('Mean intensity in 1-pixel annuli. Wheel: zoom both axes; Shift: radius only; Ctrl: intensity only. Double-click: reset axes. Dashed amber lines mark detector radii.')
                    self.diff_split.addWidget(self.profile_plot)
                    self.diff_split.setStretchFactor(0, 3)
                    self.diff_split.setStretchFactor(1, 1)
                    self.profile_plot.hide()
                    self.profile_toggle.toggled.connect(self.toggle_profile)
                    self.profile_log.toggled.connect(self.profile_plot.set_log_intensity)
                    layout.addWidget(self.diff_split, 1)
                footer = W.QWidget(objectName='imageFooter')
                f = W.QVBoxLayout(footer)
                f.setContentsMargins(9, 5, 9, 5)
                f.setSpacing(2)
                self.job_labels[k] = self.label(subtitle, 'small')
                self.stats[k] = self.label('No data', 'small')
                self.hover_labels[k] = self.label(' ', 'small')
                for label in (self.job_labels[k], self.stats[k], self.hover_labels[k]):
                    label.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
                    f.addWidget(label)
                bar = self.job_bars[k] = W.QProgressBar()
                bar.setRange(0, 100)
                bar.setTextVisible(False)
                bar.setFixedHeight(5)
                bar.hide()
                f.addWidget(bar)
                layout.addWidget(footer)
                self.image_split.addWidget(panel)
                view.changed.connect(lambda val, k=k: self.drag_change(k, val))
                view.finished.connect(lambda k=k: self.drag_finish(k))
                view.hovered.connect(lambda s, k=k: self.hover_labels[k].setText(s or ' '))
            self.image_split.setStretchFactor(0, 1)
            self.image_split.setStretchFactor(1, 1)
            self.inspector = W.QScrollArea(objectName='inspector')
            self.inspector.setWidgetResizable(True)
            self.inspector.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
            self.inspector.setMinimumWidth(220)
            self.inspector.setMaximumWidth(420)
            self.workspace.addWidget(self.inspector)
            self.workspace.setStretchFactor(0, 1)
            self.workspace.setStretchFactor(1, 0)
            self.workspace.setSizes([1000, 260])
            self.inspector_action.toggled.connect(self.inspector.setVisible)
            content = W.QWidget()
            self.inspector.setWidget(content)
            side = W.QVBoxLayout(content)
            side.setContentsMargins(8, 8, 8, 8)
            side.setSpacing(8)
            top = W.QHBoxLayout()
            top.addWidget(self.label('INSPECTOR', 'imageTitle'))
            top.addStretch()
            top.addWidget(self.button('Tone curve', self.show_tone_curve))
            top.addWidget(self.button('Hide', lambda: self.inspector_action.setChecked(False)))
            side.addLayout(top)
            roi_section = Section('01  Scan region')
            side.addWidget(roi_section)
            self.roi_fields = self.fields(roi_section.form, [('X', 0), ('Y', 0), ('Width', 1), ('Height', 1)], True, self.apply_roi)
            roi_section.form.addWidget(self.button('Whole scan', self.whole_scan))
            detector_section = Section('02  Virtual detector')
            side.addWidget(detector_section)
            self.det_kind = W.QComboBox()
            self.det_kind.addItems(['Disk (BF)', 'Ring (DF)'])
            detector_section.form.addWidget(self.det_kind)
            self.det_fields = self.fields(detector_section.form, [('Center X', 0), ('Center Y', 0), ('Inner R', 0), ('Outer R', 1)], False, self.apply_detector)
            self.det_fields[2].setMinimum(0.)
            self.det_fields[3].setMinimum(.000001)
            self.det_kind.currentIndexChanged.connect(self.change_kind)
            detector_section.form.addWidget(self.button('Full detector', self.full_detector))
            clean_section = Section('03  Diffraction pixel cleaning')
            side.addWidget(clean_section)
            self.clean = W.QCheckBox('Clean burned pixels')
            clean_section.form.addWidget(self.clean)
            self.threshold = self.fields(clean_section.form, [('Threshold', 8)], False, self.refresh_diff)[0]
            self.threshold.setRange(.1, 1000)
            self.clean.toggled.connect(self.refresh_diff)
            self.clean.toggled.connect(self.clean_toggle.setChecked)
            self.clean_toggle.toggled.connect(self.clean.setChecked)
            self.clean_stats = self.label('Display only | off', 'small', True)
            clean_section.form.addWidget(self.clean_stats)
            display_section = self.display_section = Section('04  Diffraction display', False)
            side.addWidget(display_section)
            self.tone_curve = ToneCurve()
            display_section.form.addWidget(self.label('Intensity transfer | 0 black, 1 white', 'small', True))
            display_section.form.addWidget(self.tone_curve)
            range_row = W.QHBoxLayout()
            range_row.setSpacing(4)
            range_row.addWidget(self.button('Fit levels', lambda: self.tone_curve.fit_range(True)))
            range_row.addWidget(self.button('Full range', lambda: self.tone_curve.fit_range(False)))
            display_section.form.addLayout(range_row)
            display_section.form.addWidget(self.label('Drag dark/light handles for cutoffs; cyan for gamma. Cutoff dragging switches to Intensity mode. Histogram uses log counts.', 'small', True))
            self.tone_curve.edited.connect(self.apply_tone_edit)
            self.mode = W.QComboBox()
            self.mode.addItems(['Percentile', 'Intensity'])
            display_section.form.addWidget(self.mode)
            self.display_fields = self.fields(display_section.form, [('Low', 1), ('High', 99.5), ('Gamma', 1), ('Brightness', 0), ('Contrast', 1)], False, self.refresh_tone)
            for field in self.display_fields[:2]: field.setDecimals(9)
            self.display_fields[2].setMinimum(.000001)
            self.display_fields[4].setMinimum(.000001)
            self.mode.currentIndexChanged.connect(self.switch_mode)
            display_section.form.addWidget(self.button('Reset display', self.reset_display))
            help_section = Section('Mouse controls', False)
            side.addWidget(help_section)
            help_section.form.addWidget(self.label('Scan: drag outside ROI to draw, inside to move, corners to resize. Ctrl+drag redraws. Right drag moves.\n\nDiffraction: drag center or ring edge; right drag sets outer radius, Shift+right sets inner radius.\n\nWheel zooms. Middle or Alt+left drag pans. Fit resets view. Ctrl+I toggles inspector.', 'small', True))
            side.addStretch()

        def fields(self, layout, specs, integer, callback):
            grid = W.QGridLayout()
            grid.setHorizontalSpacing(6)
            grid.setVerticalSpacing(3)
            result = []
            for i, (name, value) in enumerate(specs):
                col, row = i%2, (i//2)*2
                grid.addWidget(self.label(name, 'small'), row, col)
                w = W.QSpinBox() if integer else W.QDoubleSpinBox()
                w.setRange(0, 2147483647) if integer else w.setRange(-1e15, 1e15)
                if not integer:
                    w.setDecimals(6)
                    w.setSingleStep(.5)
                w.setValue(value)
                w.setKeyboardTracking(True)
                w.setMinimumWidth(0)
                w.setSizePolicy(W.QSizePolicy.Policy.Ignored, W.QSizePolicy.Policy.Fixed)
                grid.addWidget(w, row+1, col)
                result.append(w)
                w.valueChanged.connect(lambda _, cb=callback: cb())
            grid.setColumnStretch(0, 1)
            grid.setColumnStretch(1, 1)
            layout.addLayout(grid)
            return result

        def show_tone_curve(self):
            self.inspector_action.setChecked(True)
            self.display_section.header.setChecked(True)
            C.QTimer.singleShot(0, lambda: self.inspector.ensureWidgetVisible(self.tone_curve, 0, 12))

        def set_pan(self, view, on):
            view.pan_mode = on
            view.setCursor(Qt.CursorShape.OpenHandCursor if on else view.blue_cursor)

        def open_file(self):
            name, _ = W.QFileDialog.getOpenFileName(self, 'Open 4D-STEM dataset', '', 'HDF5 (*.h5 *.hdf5 *.hdf);;All files (*)')
            if name: self.load(name)

        def demo(self):
            name, _ = W.QFileDialog.getSaveFileName(self, 'Create synthetic dataset', 'read4D_demo.h5', 'HDF5 (*.h5)')
            if not name: return
            try:
                create_demo(name)
                self.load(name)
            except Exception as exc:
                W.QMessageBox.critical(self, 'Demo creation failed', str(exc))

        def loading_options(self, source):
            dialog = W.QDialog(self)
            dialog.setWindowTitle('Open 4D-STEM dataset')
            dialog.resize(560, 360)
            layout = W.QVBoxLayout(dialog)
            size = math.prod(source.volume_shape)*source.dtype.itemsize
            dims = ('\nVolume (Z, Y, X, QY, QX): ' + ' × '.join(map(str, source.volume_shape))
                    if source.depth is not None else '')
            layout.addWidget(self.label(f'{source.path.name}{dims}\nUncompressed size: {gib(size)} | Safe RAM budget: {gib(ram_budget())}', 'dataset', True))
            mode = W.QComboBox()
            mode.addItems(['Automatic (RAM or SSD)', 'Preload into RAM', 'Decompress to local SSD', 'Direct HDF5 access'])
            layout.addWidget(self.label('Loading mode'))
            layout.addWidget(mode)
            layout.addWidget(self.label('Local SSD cache folder (choose a local drive, not the network drive):', wrap=True))
            row = W.QHBoxLayout()
            folder = W.QLineEdit(str(self.cache_directory))
            def browse():
                name = W.QFileDialog.getExistingDirectory(dialog, 'Local cache directory', folder.text())
                if name: folder.setText(name)
            row.addWidget(folder, 1)
            row.addWidget(self.button('Browse', browse))
            layout.addLayout(row)
            disk_label = self.label('', wrap=True)
            layout.addWidget(disk_label)
            def update_space(*_):
                try:
                    path = Path(folder.text()).expanduser().absolute()
                    while not path.exists() and path != path.parent: path = path.parent
                    free = shutil.disk_usage(path).free
                    disk_label.setText(f'Available disk space: {gib(free)} | New cache needs {gib(size)} plus reserve.')
                except OSError:
                    disk_label.setText('Disk space could not be determined.')
            folder.textChanged.connect(update_space)
            update_space()
            keep = W.QCheckBox('Keep decompressed SSD cache for future sessions')
            keep.setChecked(True)
            layout.addWidget(keep)
            radial = W.QCheckBox('Precalculate exact radial integrals at the initial detector center')
            layout.addWidget(radial)
            layout.addWidget(self.label('Radial caching is optional, uses extra RAM (up to 4 GiB), and accelerates radius changes only. For volumes it covers the selected Z plane only. If too large, ordinary integration is used.', wrap=True))
            buttons = W.QDialogButtonBox(W.QDialogButtonBox.StandardButton.Ok | W.QDialogButtonBox.StandardButton.Cancel)
            buttons.accepted.connect(dialog.accept)
            buttons.rejected.connect(dialog.reject)
            layout.addWidget(buttons)
            if dialog.exec() != W.QDialog.DialogCode.Accepted: return None
            return ('auto', 'ram', 'ssd', 'direct')[mode.currentIndex()], Path(folder.text()).expanduser().absolute() if folder.text().strip() else default_cache_dir(), keep.isChecked(), radial.isChecked()

        def manage_cache(self):
            if self.loading:
                self.statusBar().showMessage('Wait for loading to finish before managing the cache.')
                return
            directory = self.cache_directory
            files = list(directory.glob('read4d-*.npy')) if directory.exists() else []
            # Never delete the current dataset or temporary/partial files.
            active = getattr(self.source, 'cache_path', None)
            files = [p for p in files if re.fullmatch(r'read4d-[0-9a-f]{64}\.npy', p.name) and p != active]
            size = 0
            for p in files:
                try: size += p.stat().st_size
                except OSError: pass
            if W.QMessageBox.question(self, 'Cache manager', f'{directory}\n{len(files)} inactive persistent caches, {gib(size)}.\nDelete these caches? Original HDF5 files are not affected.') != W.QMessageBox.StandardButton.Yes: return
            failures = 0
            for p in files:
                try: p.unlink(missing_ok=True)
                except OSError: failures += 1
            self.statusBar().showMessage(f'Cache cleanup finished; {failures} files could not be removed.')

        def rebuild_radial(self):
            if self.source is None or self.loading: return
            if not isinstance(self.source, CachedSource):
                self.statusBar().showMessage('Open with RAM or SSD caching before building radial integrals.')
                return
            self.cancel_jobs()
            self.radial = None
            self.start_loading(self.source, 'direct', self.cache_directory, False, True, radial_only=True)

        def load(self, filename, mode=None):
            try:
                source = inspect_source(filename)
                if source.scan_shape is None:
                    n = source.frames
                    guess = math.isqrt(n)
                    while n % guess: guess -= 1
                    width, ok = W.QInputDialog.getInt(self, 'ARINA scan dimensions', f'{n:,} frames. Enter scan width (X); height is inferred. Verify against acquisition settings.', guess, 1, min(n, 2147483647))
                    if not ok: return
                    source = source.with_width(width)
                with h5py.File(source.path, 'r') as f:
                    next(source.blocks(f, 0, 1))
            except Exception as exc:
                W.QMessageBox.critical(self, 'Cannot open dataset', f'{exc}\n\nFor compressed ARINA data, install hdf5plugin and keep all linked files together.')
                return
            options = self.loading_options(source) if mode is None else (mode, self.cache_directory, False, False)
            if options is None: return
            self.cancel_jobs()
            self.cache_directory = options[1]
            self.start_loading(source, *options)

        def start_loading(self, source, mode, directory, persist, radial, radial_only=False):
            self.serial += 1
            serial = self.serial
            cancel = threading.Event()
            center = self.detector[:2] if radial_only else tuple((n-1)/2 for n in source.detector_shape[::-1])
            self.z_slider.setEnabled(False)
            self.progress_bar.setValue(0)
            self.progress_bar.show()
            self.statusBar().showMessage('Preparing dataset...')
            def work():
                start_time = time.monotonic()
                last = -1
                stage = 'Reading / decompressing'
                def progress(fraction):
                    nonlocal last
                    percent = int(fraction*100)
                    if percent != last:
                        last = percent
                        elapsed = time.monotonic()-start_time
                        eta = elapsed*(1-fraction)/fraction if fraction > 0 else None
                        self.events.put(('load', serial, 'progress', (stage, percent, eta)))
                try:
                    cached = source if radial_only else prepare_source(source, mode, directory, persist, cancel, progress)
                    radial_cache, note = None, ''
                    if radial and not isinstance(cached, CachedSource):
                        note = 'Radial cache skipped: choose RAM or SSD loading.'
                    elif radial:
                        stage = 'Building radial integrals'
                        start_time = time.monotonic()
                        last = -1
                        try:
                            radial_cache = build_radial(cached, center, cancel, progress)
                        except (MemoryError, ValueError) as exc:
                            note = str(exc)
                    check_cancel(cancel)
                    self.events.put(('load', serial, 'result', (cached, radial_cache, note, radial_only)))
                except CancelledError:
                    self.events.put(('load', serial, 'cancelled', None))
                except Exception as exc:
                    self.events.put(('load', serial, 'error', str(exc)))
            future = self.pool.submit(work)
            self.loading = serial, cancel, future

        def activate_source(self, source, radial, note):
            self.completed.clear()
            self.preview_completed.clear()
            self.preview_data.clear()
            self.dragging.clear()
            self.source = source
            self.radial = radial
            self.raw = {'real': None, 'diff': None}
            self.clear_profile()
            ny, nx, qy, qx = source.shape
            self.update_dataset_info()
            blocker = C.QSignalBlocker(self.z_slider)
            self.z_slider.setRange(0, (source.depth or 1)-1)
            self.z_slider.setValue(source.z_index)
            del blocker
            self.z_panel.setVisible(source.depth is not None)
            self.z_slider.setEnabled(source.depth is not None and source.depth > 1)
            self.z_value.setText(str(source.z_index))
            self.z_range.setText(f'0–{(source.depth or 1)-1}')
            self.roi = (nx//2, ny//2, 1, 1)
            self.detector = ((qx-1)/2, (qy-1)/2, 0., max(1., min(qx, qy)/8))
            self.last_valid_detector = self.detector
            for k, shape in [('real', (ny, nx)), ('diff', (qy, qx))]:
                self.views[k].set_shape(shape)
                self.stats[k].setText('Waiting for calculation')
            self.sync_geometry()
            self.reset_display()
            self.dirty.update(('real', 'diff'))
            self.flush()
            self.statusBar().showMessage(note or ('Dataset and radial cache ready.' if radial is not None else 'Dataset ready. Drag selections or edit coordinates. Wheel zooms; middle drag pans.'))

        def update_dataset_info(self):
            source = self.source
            ny, nx, qy, qx = source.shape
            z = f'   |   Z {source.z_index}/{source.depth-1}' if source.depth is not None else ''
            self.info.setText(f'{source.path.name}   |   {source.kind}{z}   |   Scan {nx} x {ny}   |   Diffraction {qx} x {qy}   |   {source.dtype}   |   {getattr(source, "mode", "Direct HDF5")}')
            self.info.setToolTip(str(source.path))

        def change_z(self, z):
            if self.source is None or self.source.depth is None or self.loading or z == self.source.z_index:
                return
            # Each worker holds its own immutable plane view. Drop old job
            # serials and clear results immediately so no stale Z data can be
            # displayed or exported as the newly selected plane.
            self.cancel_jobs()
            self.source = self.source.with_z(z)
            self.radial = None
            self.completed.clear()
            self.preview_completed.clear()
            self.preview_data.clear()
            self.raw = {'real': None, 'diff': None}
            self.clear_profile()
            for k, view in self.views.items():
                view.image = G.QImage()
                view.raw = None
                view.update()
                self.stats[k].setText(f'Waiting for Z {z}')
                self.job_labels[k].setText(f'Updating Z {z}...')
                self.hover_labels[k].setText(' ')
            self.z_value.setText(str(z))
            self.update_dataset_info()
            if self.z_slider.isSliderDown():
                self.dragging.update(('real', 'diff'))
            self.dirty.update(('real', 'diff'))
            # Existing live timer coalesces rapid changes; no full-volume
            # read or cache rebuild is needed for a new Z plane.
            self.statusBar().showMessage(f'Z {z} selected | radial cache can be rebuilt for this plane.')

        def finish_z(self):
            if self.source is None or self.source.depth is None or self.loading: return
            self.dragging.difference_update(('real', 'diff'))
            self.dirty.update(('real', 'diff'))
            self.flush()

        def sync_geometry(self, fields=True):
            self.syncing = True
            try:
                if fields:
                    for w, val in zip(self.roi_fields, self.roi): w.setValue(val)
                    for w, val in zip(self.det_fields, self.detector): w.setValue(val)
                self.det_kind.setCurrentIndex(int(self.detector[2] > 0))
            finally:
                self.syncing = False
            for k, val in [('real', self.roi), ('diff', self.detector)]:
                self.views[k].geometry_value = val
                self.views[k].update()
            self.refresh_profile()

        def apply_roi(self):
            if self.syncing or self.source is None or self.loading: return
            x, y, w, h = (v.value() for v in self.roi_fields)
            ny, nx = self.source.scan_shape
            if not (0 <= x < nx and 0 <= y < ny and 1 <= w <= nx-x and 1 <= h <= ny-y):
                self.statusBar().showMessage('ROI must be inside the scan; edit the fields to a valid rectangle.')
                return
            self.roi = x, y, w, h
            self.sync_geometry(fields=False)
            self.dirty.add('diff')

        def apply_detector(self):
            if self.syncing or self.source is None or self.loading: return
            val = tuple(v.value() for v in self.det_fields)
            try:
                if not detector_mask(self.source.detector_shape, *val).any():
                    raise ValueError('Detector contains no pixels.')
            except ValueError as exc:
                self.statusBar().showMessage(str(exc))
                return
            self.detector = self.last_valid_detector = val
            self.sync_geometry(fields=False)
            self.dirty.add('real')

        def change_kind(self, index):
            if self.syncing or self.source is None or self.loading: return
            cx, cy, ri, ro = self.detector
            val = cx, cy, ro/2 if index else 0., ro
            if detector_mask(self.source.detector_shape, *val).any():
                self.detector = self.last_valid_detector = val
                self.dirty.add('real')
            self.sync_geometry()

        def whole_scan(self):
            if self.source and not self.loading:
                ny, nx = self.source.scan_shape
                self.roi = (0, 0, nx, ny)
                self.sync_geometry()
                self.dirty.add('diff')
                self.flush()

        def full_detector(self):
            if self.source and not self.loading:
                qy, qx = self.source.detector_shape
                cx, cy = (qx-1)/2, (qy-1)/2
                self.detector = self.last_valid_detector = (cx, cy, 0., max(1., math.hypot(cx, cy)+.01))
                self.sync_geometry()
                self.dirty.add('real')
                self.flush()

        def drag_change(self, k, val):
            if self.source is None or self.loading: return
            self.dragging.add('diff' if k == 'real' else 'real')
            if k == 'real':
                if val == self.roi: return
                self.roi = val
                self.dirty.add('diff')
            else:
                if val == self.detector: return
                self.detector = val
                self.dirty.add('real')
            self.sync_geometry()

        def drag_finish(self, k):
            if self.source is None or self.loading: return
            self.dragging.discard('diff' if k == 'real' else 'real')
            if k == 'diff' and not detector_mask(self.source.detector_shape, *self.detector).any():
                self.detector = self.last_valid_detector
                self.sync_geometry()
                self.statusBar().showMessage('Empty detector; restored last valid selection.')
            self.dirty.add('diff' if k == 'real' else 'real')
            self.flush()

        def geometry_for(self, k):
            return self.detector if k == 'real' else self.roi

        def flush(self):
            if self.source is None or self.loading: return
            for k in tuple(self.dirty):
                geometry = self.geometry_for(k)
                preview = k in self.dragging and (self.source.frames > 1024 if k == 'real' else geometry[2]*geometry[3] > 1024)
                if self.radial is not None and k == 'real' and geometry[:2] == self.radial.center:
                    preview = False
                if k in self.jobs:
                    _, cancel, _, old, old_preview = self.jobs[k]
                    # Let short previews finish, but interrupt outdated full jobs.
                    if (not old_preview and old != geometry) or (old_preview and not preview):
                        cancel.set()
                    continue
                if k == 'real':
                    mask = detector_mask(self.source.detector_shape, *geometry)
                    if not mask.any(): continue
                    self.last_valid_detector = geometry
                self.dirty.discard(k)
                if self.completed.get(k) == geometry and not preview: continue
                if preview and self.preview_completed.get(k) == geometry: continue
                self.calculate(k, geometry, preview)

        def calculate(self, k, geometry, preview=False):
            source, radial = self.source, self.radial
            self.serial += 1
            serial = self.serial
            cancel = threading.Event()
            self.job_bars[k].setValue(0)
            self.job_bars[k].show()
            self.job_labels[k].setText('Preview calculation...' if preview else 'Calculating... | previous image shown')
            def work():
                last = -1
                start_time = time.monotonic()
                def progress(fraction):
                    nonlocal last
                    percent = int(fraction*100)
                    if percent != last:
                        last = percent
                        elapsed = time.monotonic()-start_time
                        eta = elapsed*(1-fraction)/fraction if fraction else None
                        self.events.put((k, serial, 'progress', (percent, eta)))
                try:
                    if k == 'real':
                        result = radial.image(geometry) if radial is not None else None
                        if result is None:
                            mask = detector_mask(source.detector_shape, *geometry)
                            result = virtual_preview(source, mask, 4, cancel, progress) if preview else virtual_image(source, mask, cancel, progress)
                    else:
                        result = diffraction_preview(source, geometry, 4, cancel, progress) if preview else average_diffraction(source, geometry, cancel, progress)
                    check_cancel(cancel)
                    self.events.put((k, serial, 'result', result))
                except CancelledError:
                    self.events.put((k, serial, 'cancelled', None))
                except Exception as exc:
                    self.events.put((k, serial, 'error', str(exc)))
            future = self.pool.submit(work)
            self.jobs[k] = serial, cancel, future, geometry, preview

        def poll(self):
            for _ in range(500):
                try: k, serial, kind, value = self.events.get_nowait()
                except queue.Empty: break
                if k == 'load':
                    if not self.loading or self.loading[0] != serial: continue
                    if kind == 'progress':
                        stage, percent, eta = value
                        self.progress_bar.setValue(percent)
                        self.statusBar().showMessage(f'{stage}: {percent}%' + (f' | ETA {eta:.0f} s' if eta is not None else ''))
                        continue
                    self.loading = None
                    self.progress_bar.hide()
                    self.z_slider.setEnabled(self.source is not None and (self.source.depth or 0) > 1)
                    if kind == 'result':
                        source, radial, note, radial_only = value
                        if radial_only:
                            self.radial = radial
                            self.statusBar().showMessage(note or 'Radial cache ready for current detector center.')
                            self.dirty.update(('real', 'diff'))
                        else:
                            self.activate_source(source, radial, note)
                    elif kind == 'error':
                        if self.source is not None: self.sync_geometry()
                        W.QMessageBox.critical(self, 'Loading failed', value)
                    else:
                        if self.source is not None: self.sync_geometry()
                        self.statusBar().showMessage('Loading cancelled.')
                    continue
                if k not in self.jobs or self.jobs[k][0] != serial: continue
                if kind == 'progress':
                    percent, eta = value
                    self.job_bars[k].setValue(percent)
                    prefix = 'Preview' if self.jobs[k][4] else 'Calculating'
                    self.job_labels[k].setText(f'{prefix} {percent}%' + (f' | ETA {eta:.0f} s' if eta is not None else ''))
                    continue
                _, cancel, _, geometry, preview = self.jobs.pop(k)
                self.job_bars[k].hide()
                if cancel.is_set(): kind = 'cancelled'
                if kind == 'result':
                    if preview:
                        self.preview_completed[k] = geometry
                        self.preview_data[k] = value
                        # Never export the sampled image as full-resolution data.
                        self.completed.pop(k, None)
                    else:
                        self.raw[k] = value
                        self.completed[k] = geometry
                        self.preview_completed.pop(k, None)
                        self.preview_data.pop(k, None)
                    if k == 'real':
                        lo, hi, text = real_levels(value)
                        self.views[k].set_image(value, (lo, hi), value)
                        self.stats[k].setText(text)
                    else:
                        self.refresh_diff()
                    self.job_labels[k].setText('Preview (4x sampling)' if preview else 'Ready' if geometry == self.geometry_for(k) else 'Updating selection...')
                elif kind == 'error':
                    self.job_labels[k].setText('Calculation failed')
                    self.statusBar().showMessage(f'{k}: {value}')
                    self.stats[k].setText(str(value))
                    self.stats[k].setToolTip(str(value))
                else:
                    self.job_labels[k].setText('Cancelled | previous image shown')
                if geometry != self.geometry_for(k) or (preview and k not in self.dragging):
                    self.dirty.add(k)
                elif kind == 'result':
                    self.dirty.discard(k)
            # Timer coalesces changes; only one active job per view.

        def diffraction_for_display(self):
            data = self.preview_data.get('diff', self.raw['diff'])
            if not self.clean.isChecked():
                self.clean_stats.setText('Display only | off')
                return data
            if data is None:
                self.clean_stats.setText('Waiting for diffraction')
                return None
            cleaned, mask = clean_burned_pixels(data, self.threshold.value())
            self.clean_stats.setText(f'{mask.sum():,} pixels replaced | display only')
            return cleaned

        def clear_profile(self):
            self.profile_data = self.profile_center = self.profile_result = None
            self.profile_plot.set_profile(None, None)
            self.tone_levels_cache = None
            self.tone_curve.set_data(None)

        def toggle_profile(self, on):
            self.profile_plot.setVisible(on)
            self.profile_log.setVisible(on)
            if on:
                height = self.diff_split.height()
                self.diff_split.setSizes([max(120, int(height*.73)), max(130, int(height*.27))])
                self.refresh_profile()

        def refresh_profile(self):
            if not self.profile_toggle.isChecked(): return
            if self.profile_data is None:
                self.profile_plot.set_profile(None, None)
                return
            center = tuple(self.detector[:2])
            if center != self.profile_center or self.profile_result is None:
                try:
                    self.profile_result = radial_profile(self.profile_data, *center)
                    self.profile_center = center
                except ValueError as exc:
                    self.profile_plot.set_profile(None, None, str(exc))
                    return
            preview = 'diff' in self.preview_data
            geometry = self.preview_completed.get('diff') if preview else self.completed.get('diff')
            note = 'cleaned' if self.clean.isChecked() else 'raw'
            if preview: note += ' | preview'
            if geometry != self.roi: note += ' | previous ROI'
            self.profile_plot.set_profile(self.profile_result, self.detector, note)

        def refresh_diff(self, *_):
            """A new physical diffraction image or new cleaning settings."""
            if self.syncing: return
            try:
                data = self.diffraction_for_display()
                if data is None:
                    self.clear_profile()
                    return
                # Profile and histogram use physical intensities before tone mapping.
                self.profile_data = data
                self.profile_center = self.profile_result = None
                self.tone_levels_cache = None
                self.tone_curve.set_data(data)
                self.refresh_profile()
                finite = self.tone_curve.finite
                self.stats['diff'].setText(f'Mean intensity {finite.min():.5g} to {finite.max():.5g}' if finite.size else 'No finite diffraction values')
                self.refresh_tone()
            except ValueError as exc:
                self.statusBar().showMessage(str(exc))

        def refresh_tone(self, *_):
            """Display-only changes: no HDF5 access, cleaning or profile recalculation."""
            if self.syncing or self.profile_data is None: return
            try:
                low, high, gamma, brightness, contrast = (v.value() for v in self.display_fields)
                mode = self.mode.currentText()
                key = (low, high, mode)
                if self.tone_levels_cache is None or self.tone_levels_cache[0] != key:
                    levels = display_levels(self.profile_data, low, high, mode)
                    self.tone_levels_cache = (key, levels)
                else:
                    levels = self.tone_levels_cache[1]
                a = tone_map(self.profile_data, *levels, gamma, brightness, contrast)
                self.views['diff'].set_image(a, (0., 1.), self.preview_data.get('diff', self.raw['diff']))
                self.tone_curve.set_mapping(levels, gamma, brightness, contrast)
            except ValueError as exc:
                self.statusBar().showMessage(str(exc))

        def apply_tone_edit(self, edit):
            if self.syncing or self.profile_data is None or self.tone_curve.mapping is None:
                return
            which, value = edit
            if which == 'gamma':
                self.display_fields[2].setValue(value)
                return
            low, high = self.tone_curve.mapping[:2]
            low, high = tone_drag_cutoff(which, value, low, high, self.display_fields[0].decimals())
            self.syncing = True
            try:
                # The graph's x-axis is in physical units, even in Percentile mode.
                # Switching both fields together preserves the other effective cutoff.
                self.mode.setCurrentText('Intensity')
                self.display_fields[0].setValue(low)
                self.display_fields[1].setValue(high)
            finally:
                self.syncing = False
            self.refresh_tone()

        def switch_mode(self, *_):
            if self.syncing: return
            lo, hi = 1., 99.5
            if self.mode.currentText() == 'Intensity':
                finite = self.tone_curve.finite
                lo, hi = (float(finite.min()), float(finite.max())) if finite.size else (0., 1.)
                if hi == lo: hi = lo+max(1., abs(lo)*.01)
            self.syncing = True
            try:
                self.display_fields[0].setValue(lo)
                self.display_fields[1].setValue(hi)
            finally: self.syncing = False
            self.refresh_tone()
            self.tone_curve.fit_range(True)

        def reset_display(self):
            self.syncing = True
            try:
                self.mode.setCurrentIndex(0)
                for w, v in zip(self.display_fields, (1., 99.5, 1., 0., 1.)): w.setValue(v)
            finally: self.syncing = False
            self.refresh_tone()
            self.tone_curve.fit_range(True)

        def cancel_jobs(self):
            self.dirty.clear()
            self.dragging.clear()
            if self.loading:
                _, cancel, future = self.loading
                cancel.set()
                future.cancel()
                self.loading = None
                self.progress_bar.hide()
                self.statusBar().showMessage('Loading cancelled.')
                self.z_slider.setEnabled(self.source is not None and (self.source.depth or 0) > 1)
                if self.source is not None: self.sync_geometry()
            for k, (_, cancel, future, _, _) in self.jobs.items():
                cancel.set()
                future.cancel()
                self.job_labels[k].setText('Cancelled | previous image shown')
                self.job_bars[k].hide()
            self.jobs.clear()

        def save_arrays(self):
            if self.source is None or self.loading or self.jobs or self.dirty or any(self.completed.get(k) != self.geometry_for(k) for k in self.raw):
                self.statusBar().showMessage('Wait for both current calculations before exporting.')
                return
            name, _ = W.QFileDialog.getSaveFileName(self, 'Export raw arrays', 'read4D_images.npz', 'NumPy archive (*.npz)')
            if name:
                try:
                    z_meta = dict(z_index=self.source.z_index, z_count=self.source.depth) if self.source.depth is not None else {}
                    np.savez_compressed(name, real_space=self.raw['real'], diffraction=self.raw['diff'], detector=self.detector, roi=self.roi, source=str(self.source.path), **z_meta)
                    self.statusBar().showMessage(f'Saved raw arrays: {name}')
                except OSError as exc:
                    W.QMessageBox.critical(self, 'Export failed', str(exc))

        def closeEvent(self, event):
            self.poll_timer.stop()
            self.live_timer.stop()
            self.cancel_jobs()
            self.pool.shutdown(wait=False, cancel_futures=True)
            event.accept()

    return MainWindow


STYLE = '''
QWidget { background: #171d27; color: #e4eaf3; font-size: 12px; }
QMainWindow, QSplitter { background: #10151e; }
QToolBar { background: #1b2330; border: 0; border-bottom: 1px solid #303b4b; spacing: 6px; padding: 7px; }
QToolBar::separator { background: #354154; width: 1px; margin: 3px; }
QToolButton, QPushButton { background: #263244; border: 1px solid #39485d; border-radius: 5px; padding: 5px 9px; }
QToolButton:hover, QPushButton:hover { background: #35475d; border-color: #6486a5; }
QToolButton:checked { background: #204451; border-color: #55d6e8; color: #a4f2ff; }
QToolButton#section { background: #222d3c; border: 0; border-radius: 4px; text-align: left; padding: 7px; font-weight: 600; color: #b9d4eb; }
QToolButton#section:hover { background: #2c3b4d; }
QPushButton#primary { background: #156779; border-color: #2696a9; }
QLabel#brand { font-size: 20px; font-weight: 750; color: #f3f7fc; }
QLabel#dataset { color: #a7b9cd; padding: 5px 8px; background: #1b2431; border-radius: 4px; }
QLabel#imageTitle { font-size: 12px; font-weight: 700; }
QLabel#muted, QLabel#small { color: #a9b8ca; }
QLabel#small { font-size: 11px; }
QFrame#imagePanel { border: 1px solid #354154; border-radius: 5px; }
QWidget#imageHeader, QWidget#imageFooter { background: #1b2431; }
QWidget#zPanel { background: #1b2431; border-left: 1px solid #354154; }
QSlider::groove:vertical { background: #354154; width: 5px; border-radius: 2px; }
QSlider::handle:vertical { background: #f5b65b; height: 15px; margin: 0 -5px; border-radius: 4px; }
QSlider::handle:vertical:hover { background: #ffd08b; }
QSpinBox, QDoubleSpinBox, QComboBox { background: #101720; border: 1px solid #39485d; border-radius: 4px; padding: 4px 5px; selection-background-color: #246b81; min-height: 18px; }
QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus { border-color: #55d6e8; }
QComboBox QAbstractItemView { background: #222d3c; selection-background-color: #31596b; }
QCheckBox { spacing: 7px; padding: 3px 0; }
QCheckBox::indicator { width: 16px; height: 16px; }
QScrollArea#inspector { border: 1px solid #354154; border-radius: 5px; }
QScrollBar:vertical { background: #131a24; width: 9px; margin: 0; }
QScrollBar::handle:vertical { background: #48596e; border-radius: 4px; min-height: 28px; }
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
QSplitter::handle { background: #303b4b; width: 5px; }
QSplitter::handle:hover { background: #55d6e8; }
QStatusBar { background: #151c27; color: #a9b8ca; font-size: 11px; }
'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', nargs='?', help='HDF5 file to open')
    parser.add_argument('--make-demo', metavar='FILE', help='Create synthetic HDF5 slice and exit')
    args = parser.parse_args()
    if args.make_demo:
        create_demo(args.make_demo)
        return
    from PySide6 import QtWidgets as W, QtGui as G, QtCore as C
    app = W.QApplication([])
    app.setApplicationName('Read4D')
    app.setStyle('Fusion')
    app.setFont(G.QFont('Segoe UI', 10))
    palette = G.QPalette()
    for role, color in [('Window', '#171d27'), ('WindowText', '#e4eaf3'), ('Base', '#101720'), ('AlternateBase', '#222d3c'), ('Text', '#e4eaf3'), ('Button', '#263244'), ('ButtonText', '#e4eaf3'), ('Highlight', '#246b81'), ('HighlightedText', '#ffffff'), ('ToolTipBase', '#222d3c'), ('ToolTipText', '#e4eaf3')]:
        palette.setColor(getattr(G.QPalette.ColorRole, role), G.QColor(color))
    app.setPalette(palette)
    app.setStyleSheet(STYLE)
    window = make_gui_classes()()
    window.showMaximized()
    if args.file:
        C.QTimer.singleShot(100, lambda: window.load(args.file))
    return app.exec()


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except Exception:
        import sys, traceback
        error = traceback.format_exc()
        try:
            log = Path(__file__).resolve().with_name('read4D_error.log')
            log.write_text(error, encoding='utf-8')
        except OSError:
            log = None
        if sys.stderr is not None:
            print(error, file=sys.stderr)
        try:
            from PySide6.QtWidgets import QApplication, QMessageBox
            app = QApplication.instance() or QApplication([])
            QMessageBox.critical(None, 'Read4D startup error', error + (f'\nLog: {log}' if log else ''))
        except Exception:
            pass
        raise SystemExit(1)
