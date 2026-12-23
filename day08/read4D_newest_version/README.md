# Read4D 2.4 | 4D-STEM workspace

A CPU-only 4D-STEM viewer with a new Qt desktop interface. The workspace is inspired by NOVENA's side-by-side image/diffraction workflow, not a copy of its software. The existing v1.6 HDF5 reading, detector integration, diffraction averaging and pixel-cleaning functions are retained.

## Windows setup

1. Extract all files from the ZIP into your existing Read4D folder (or a new folder). Replace the old `install.bat`, `run_read4D.bat` and `requirements_v2.4.txt`. You can keep earlier Python versions.
2. If v2.3 already runs, skip installation: dependencies are unchanged. Otherwise double-click `install.bat` once. It reuses `.venv` if present and installs psutil for memory checks and pins Qt to PySide6-Essentials 6.8.3 (the previously suggested Windows compatibility workaround). Python 3.10–3.13, 64-bit, is recommended. An internet connection is needed for installation.
3. Double-click `run_read4D.bat` to launch `read4D_v2.4.py` without a persistent console. If Python raises a startup exception, check `read4D_error.log` in the program folder.

No GPU, CUDA, Matplotlib or Tkinter is required for this version. Old packages in an existing virtual environment need not be removed.

## Loading and performance (retained from 2.1)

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

## New in 2.2: tomo4D subvolumes

Read4D recognizes tomo4D `--save_vol` files automatically. Each numbered Y-row dataset has shape `(Nz, Nx, NKy, NKx)`; the full logical array is `(Z, Y, X, QY, QX)`. Ordinary tomo4D slice rows remain three-dimensional. A single dense 5D dataset is also supported, assuming the same Z-first logical axis order. Mixed row ranks, inconsistent shapes/dtypes, and missing row numbers are rejected.

- A narrow vertical Z slider appears beside the real-space viewer for volumes only. It starts at `Nz // 2` (the higher-index middle plane for an even number of slices). Z indices are zero-based relative to the saved subvolume; the original reconstruction Z offset is not recorded by the tomo4D writer.
- Changing Z recalculates both the virtual detector image and the mean diffraction of the existing ROI on that XY plane. Detector and ROI geometry, display settings, zoom and pan are retained. Outdated calculations are cancelled and previous-plane images are cleared to prevent confusion. Large selections use sampled previews during dragging and full calculations after release. The slider also responds to keyboard arrow keys when focused.
- RAM/SSD modes preload the **whole volume**, preserving dtype and placing each Z plane contiguously in the cache. The loading dialog estimates the full uncompressed volume size. The cache is reused when switching Z and across sessions when persistent caching is enabled. Direct mode reads only the selected plane (HDF5 may decompress larger chunks).
- Radial integrals are for the current plane only. They are invalidated when Z changes; use **Build radial cache** if desired on the new plane. This avoids the potentially huge memory cost of radial caches for every plane.
- Exported NPZ files for volumes include `z_index` and `z_count` alongside the existing raw arrays and geometry. Ordinary slice exports are unchanged.

Large volumes may require substantial SSD space. Choose SSD mode for network files if the full decompressed volume fits on your local drive; use Direct mode if it does not. Original HDF5 files are never modified.

## New in 2.3: radial diffraction profile

Click **Radial** in the diffraction header to show or hide the curve below the diffraction image. It is off by default. Drag the horizontal divider to resize the plot independently of the real-space viewer. The blue crosshair from the updated 2.2 release is retained.

The curve is the mean intensity of the current 2D ROI-averaged diffraction image in one-pixel-wide annuli `[r, r+1)`, plotted at bin midpoints `r+0.5`. The center is the exact virtual detector center, including fractional coordinates. All recorded diffraction pixels are eligible, regardless of the inner and outer detector radii; dashed amber lines indicate those radii when they lie inside the plotted range. Finite pixels are averaged, negative intensities are retained, and empty bins appear as gaps. At large radii the mean uses only the recorded portion of the annulus. Radius is in diffraction pixels, not calibrated reciprocal-space units.

The profile follows the current ROI, Z plane, and detector center. It uses the unnormalized diffraction intensity (after optional display-only burned-pixel cleaning), not the gamma/brightness/contrast-adjusted image. It labels sampled previews and previous-ROI data while new calculations are pending. No new HDF5 reads or volume cache builds are required to compute a curve; moving only the radii reuses the profile and moves the dashed markers. Existing raw NPZ export is unchanged. No additional dependencies are required.

The radial plot also retains the v2.3 updates: **Log intensity** uses a logarithmic Y axis (nonpositive values are omitted from the display). **Axes...** sets independent radius and intensity limits; blank fields are automatic. Wheel zooms both axes, Shift+wheel zooms radius only, Ctrl+wheel zooms intensity only, and double-click resets the axes. Intensity limits are entered in original units even in log mode. Automatic intensity limits follow the visible radius range.

## New in 2.4: interactive diffraction tone curve

Click **Tone curve** at the top of the right inspector, or expand section 04 **Diffraction display**. The histogram and transfer function appear in the existing scrollable inspector, not in either image viewer. The panel is collapsed initially. No additional packages are required.

- The horizontal axis is physical input intensity; the vertical axis is normalized display brightness (0 black, 1 white). Histogram bar heights are logarithmic pixel counts for visibility. The cyan line is the actual mapping, including the existing brightness and contrast settings.
- Drag the dark **low** and light **high** handles horizontally to set the input intensity cutoffs. The handles cannot cross. If the mode was Percentile, the first cutoff drag switches to Intensity mode and converts both effective cutoffs to physical units, retaining the other cutoff. The numerical fields reflect the change.
- Drag the cyan midpoint vertically to change gamma. Dragging up brightens midtones (gamma < 1 from the neutral curve); dragging down darkens them. Gamma-only dragging preserves the selected cutoff mode. If extreme brightness/contrast clips all intensities, there is no useful gamma handle; reset or adjust those numerical controls. A constant image has no distinct draggable cutoff handles until nonidentical intensity cutoffs are entered manually.
- **Fit levels** zooms the graph around the current effective low/high cutoffs; **Full range** includes the full finite data range and both cutoffs. The graph domain stays fixed during a drag. If the full range is dominated by a bright central beam, enter narrower cutoffs numerically and click Fit levels for precise adjustment.
- All existing numerical display controls still work and update the graph. **Reset display** restores the original percentile cutoffs (1, 99.5), gamma 1, brightness 0, contrast 1, and fits the graph to those levels.

Tone changes redraw the existing diffraction image immediately. They do not read HDF5, rebuild a cache, re-run burned-pixel cleaning or recalculate the radial profile. The histogram uses the current physical diffraction image after optional pixel cleaning, before tone mapping. The raw exported arrays, virtual detector image, radial profile, ROI geometry, and original data are unaffected. The same curve works on previews and full-resolution diffraction images.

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

Supports tomo4D slice and subvolume files (numbered row datasets), ARINA master files with linked data files, single 4D cubes with `(scan_y, scan_x, q_y, q_x)` ordering, and single 5D cubes with `(z, scan_y, scan_x, q_y, q_x)` ordering. For ARINA stacks, specify the scan width; ordinary raster ordering is assumed. Keep the master and all linked files together. LZ4 and bitshuffle filters are registered through `hdf5plugin`.

Use **Demo** to create a synthetic dataset. Use **Export arrays** to save the current raw detector image, raw ROI mean, geometry and source path to NPZ. Burned-pixel cleaning is a display-only local outlier filter; it does not change exported data or detector integration. It can remove genuine sharp diffraction features, so use conservatively.

## Validation

`python -m pytest -q` runs numerical and file-reading tests plus optional offscreen Qt smoke tests. In the development environment, **71 passed and 7 skipped** (five Qt tests and two compression tests) because the optional packages are unavailable. The new numerical tests check agreement between the transfer curve and display mapping, percentile and intensity cutoffs, gamma inversion with brightness/contrast, uniform and invalid data, cutoff constraints and graph domains. The new offscreen Qt drag/synchronization test is included but could not be executed here. The existing tests cover radial profiles and axes, direct/RAM/SSD volume access, per-plane detector and ROI calculations, previews, radial integrals, cache reuse and invalidation, cancellation and malformed layouts. Native Windows batch execution, Qt runtime behavior and experimental data remain unverified. The pinned Qt version is unchanged.

Reference for interface inspiration: https://www.dectris.com/support/downloads/software/novena-software
