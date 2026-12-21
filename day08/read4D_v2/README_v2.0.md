# Read4D 2.0 | 4D-STEM workspace

A CPU-only 4D-STEM viewer with a new Qt desktop interface. The workspace is inspired by NOVENA's side-by-side image/diffraction workflow, not a copy of its software. The existing v1.6 HDF5 reading, detector integration, diffraction averaging and pixel-cleaning functions are retained.

## Windows setup

1. Extract all files from the ZIP into your existing Read4D folder (or a new folder). Replace the old `install.bat`, `run_read4D.bat` and `requirements.txt`. You can keep earlier Python versions.
2. Double-click `install.bat` once. It reuses `.venv` if present and installs the new Qt dependency (`PySide6-Essentials`). Python 3.10–3.13, 64-bit, is recommended. An internet connection is needed for installation.
3. Double-click `run_read4D.bat` to launch `read4D_v2.0.py` without a persistent console. If Python raises a startup exception, check `read4D_error.log` in the program folder.

No GPU, CUDA, Matplotlib or Tkinter is required for this version. Old packages in an existing virtual environment need not be removed.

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

The numerical geometry fields and selection outlines are synchronized. Valid selections automatically recalculate in the background during a drag or numeric edit. The newest selection is coalesced rather than queuing every intermediate position. A final calculation follows release if necessary. Large disk-backed datasets may not update at interactive frame rates.

## Data and export

Supports tomo4D slice files (numbered row datasets), ARINA master files with linked data files, and single 4D cubes with `(scan_y, scan_x, q_y, q_x)` ordering. For ARINA stacks, specify the scan width; ordinary raster ordering is assumed. Keep the master and all linked files together. LZ4 and bitshuffle filters are registered through `hdf5plugin`.

Use **Demo** to create a synthetic dataset. Use **Export arrays** to save the current raw detector image, raw ROI mean, geometry and source path to NPZ. Burned-pixel cleaning is a display-only local outlier filter; it does not change exported data or detector integration. It can remove genuine sharp diffraction features, so use conservatively.

## Validation

`python -m pytest -q` runs numerical and file-reading tests plus an optional offscreen Qt smoke test. In the development environment, 13 tests passed; 3 were skipped (Qt runtime and two compression tests) because the required packages could not be downloaded. The new GUI is therefore not yet visually or interactively verified, and the Windows batch files and experimental datasets have not been tested. Keep the working v1.6 as a fallback.

Reference for interface inspiration: https://www.dectris.com/support/downloads/software/novena-software
