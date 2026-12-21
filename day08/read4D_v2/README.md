# Read4D 2.3 | 4D-STEM workspace

A CPU-only 4D-STEM viewer with a new Qt desktop interface. The workspace is inspired by NOVENA's side-by-side image/diffraction workflow, not a copy of its software. The existing v1.6 HDF5 reading, detector integration, diffraction averaging and pixel-cleaning functions are retained.

The latest version is in read4D_v2.3

## Windows setup

1. Extract all files from the ZIP into your existing Read4D folder (or a new folder). Replace the old `install.bat`, `run_read4D.bat` and `requirements.txt`. You can keep earlier Python versions.
2. Double-click `install.bat` once. It reuses `.venv` if present and installs psutil for memory checks and pins Qt to PySide6-Essentials 6.8.3 (the previously suggested Windows compatibility workaround). Python 3.10–3.13, 64-bit, is recommended. An internet connection is needed for installation.
3. Double-click `run_read4D.bat` to launch `read4D_v2.1.py` without a persistent console. If Python raises a startup exception, check `read4D_error.log` in the program folder.

No GPU, CUDA, Matplotlib or Tkinter is required for this version. Old packages in an existing virtual environment need not be removed.

## Loading and performance (new in 2.1)

After selecting an HDF5 file and, if needed, specifying ARINA scan width, choose a loading mode:

- **Automatic**: reuse a valid persistent SSD cache if available; otherwise choose RAM when the uncompressed data fit the safe memory budget, or SSD when they do not. The RAM budget is at most 65% of available memory, leaving at least 2 GiB free. It is an estimate, not a guarantee against other programs allocating memory.
- **RAM**: read and decompress once into a NumPy array. The original dtype is retained, including float16 for tomo4D slices.
- **SSD**: stream decompressed data into a local, uncompressed NumPy `.npy` memory map. Recommended for large network-drive files. Choose a local drive with sufficient free space. The default on Windows is `%LOCALAPPDATA%\Read4D\arrays`. A new cache needs the uncompressed size plus 0.5 GiB of free-space reserve. The dialog displays the estimate and free disk space.
- **Direct HDF5**: no cache; read the original file for each calculation, as in 2.0.

Keep the persistent-cache checkbox enabled to reuse SSD caches on later launches. The source path, size, modification/creation timestamps, linked ARINA file metadata, shape and dtype identify the cache. Source changes invalidate it. This is a metadata check, not a full content hash; use completed, immutable acquisitions and delete a cache if the original was replaced without changing metadata. Virtual HDF5 datasets or external raw storage are not eligible for persistent reuse. A custom cache folder must be selected again after restarting. Temporary session caches are deleted on normal release/exit. If a crash leaves `read4d-part-*.npy` files, remove them manually only after all Read4D instances are closed. **Cache manager** deletes inactive persistent caches in the selected folder, never the source HDF5. Active caches are excluded.

The loader runs in the background with progress and estimated remaining time. Metadata inspection and the initial compression check still happen before the loading dialog. Cancel stops at the next read/block boundary; an ongoing HDF5 read cannot be interrupted instantly. A failed or cancelled partial cache is not published as a reusable cache.

Once cached, both virtual detector integration and diffraction ROI averaging read only the decompressed array. The detector uses vectorized block sums with float64 accumulation. During drags of large selections, every fourth scan position in both directions is sampled (approximately 1/16 of positions), and the preview is marked. Full-resolution calculation follows mouse release. Small selections are calculated exactly even while dragging. Obsolete full jobs are cancelled cooperatively. Previews are never exported as exact arrays. SSD previews may still need to read more physical bytes than the sampled positions, and direct HDF5 previews may decompress whole chunks.

Optional **Precalculate exact radial integrals** builds a float64 cumulative sum over unique squared-distance bins at the initial detector center. At the same center, changing radii uses cached differences instead of rereading patterns. No radius rounding is used; ordinary floating-point summation differences are possible. This cache is session-only, requires finite data, and is limited to 4 GiB or the safe available-memory budget, whichever is smaller. If it does not fit, normal cached integration remains available. Moving the center falls back to ordinary integration; use **Build radial cache** to rebuild for the new center. Radial caching requires RAM or SSD loading.

For a 10.9 GB compressed network file, start with SSD mode and keep the cache. The first load can still take minutes. The uncompressed size, SSD speed, detector size and available RAM determine subsequent performance; no fixed speedup is guaranteed. The original HDF5 is never modified.

## Workspace

- Opens maximized. Real space and diffraction occupy the central workspace; their widths can be changed by dragging the divider. Each view preserves pixel aspect ratio.
- The right inspector is scrollable and has collapsible sections. Drag its divider to resize it, or use **Inspector** / Ctrl+I to hide it entirely. F11 toggles full-screen mode.
- **Clean pixels** in the diffraction header is synchronized with the inspector's **Clean burned pixels** checkbox. It remains accessible even when the inspector is hidden. Threshold is in section 03. The default is off; sensitivity 8 is the previous default.
- Real space displays the raw detector sums with automatic linear min/max grayscale scaling, as in v1.4–1.6. No manual real-space brightness or contrast controls.
- Diffraction display controls are in section 04 (collapsed initially). They retain percentile/intensity cutoffs, gamma, brightness and contrast. Changes apply automatically.
- Footer text reports calculation status, intensity range and raw pixel values under the cursor. A preview may represent the previous selection while the latest calculation is running.

## Mouse and keyboard

| Action | Real space | Diffraction |
| --- | --- | --- |
| Left drag | Draw a rectangle outside the current ROI; move inside; resize at visible corners | Move detector inside; move center outside; drag near an edge to resize |
| Ctrl + left drag | Draw a new rectangle even inside the current ROI | — |
| Right drag | Move existing ROI | Set outer radius |
| Shift + right drag | — | Set inner radius |
| Wheel | Zoom at cursor | Zoom at cursor |
| Middle drag or Alt + left drag | Pan | Pan |
| Pan toggle | Left drag pans instead of selecting | Left drag pans instead of selecting |
| Fit | Reset zoom and pan | Reset zoom and pan |

The numerical geometry fields and selection outlines are synchronized. Valid selections automatically recalculate in the background during a drag or numeric edit. The newest selection is coalesced rather than queuing every intermediate position. Large selections use sampled previews during dragging and exact calculations after release. Large disk-backed datasets may still not update at interactive frame rates.

## Data and export

Supports tomo4D slice files (numbered row datasets), ARINA master files with linked data files, and single 4D cubes with `(scan_y, scan_x, q_y, q_x)` ordering. For ARINA stacks, specify the scan width; ordinary raster ordering is assumed. Keep the master and all linked files together. LZ4 and bitshuffle filters are registered through `hdf5plugin`.

Use **Demo** to create a synthetic dataset. Use **Export arrays** to save the current raw detector image, raw ROI mean, geometry and source path to NPZ. Burned-pixel cleaning is a display-only local outlier filter; it does not change exported data or detector integration. It can remove genuine sharp diffraction features, so use conservatively.

## Validation

`python -m pytest -q` runs numerical and file-reading tests plus an optional offscreen Qt smoke test. In the development environment, 29 tests passed; 3 were skipped (Qt runtime and two compression tests) because the packages are unavailable. Tests cover lossless caching, cache reuse and invalidation (including ARINA external links), cancellation, temporary-file cleanup, memory checks, sampled previews, and radial sums. A local synthetic 70.2 MB gzip tomo4D-style file took 0.467 s for direct integration, 0.572 s for SSD preload, 0.028 s for cached full integration and 0.002 s for a sampled preview; these are single-run local measurements with a warm OS cache, not predictions for a 10.9 GB network file. The Qt interface and Windows batch files have not been runtime-tested in this environment. The pinned Qt version is a compatibility attempt, not a confirmed solution to the earlier DLL error. Keep the working version as a fallback.

Reference for interface inspiration: https://www.dectris.com/support/downloads/software/novena-software
