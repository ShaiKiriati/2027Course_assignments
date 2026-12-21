# Read4D v1

A desktop 4D-STEM reader for tomo4D reconstructed slices and DECTRIS ARINA acquisitions. CPU-only; no CUDA, CuPy, or GPU required. Written in Python with Tkinter, Matplotlib, NumPy, h5py and hdf5plugin.

## Install and run

Python 3.10+ recommended. On Windows, use PowerShell or Command Prompt from this directory:

```powershell
py -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe read4D.py
```

On Linux/macOS:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python read4D.py
```

Tkinter is included with standard Windows/macOS Python installers. On Debian/Ubuntu, install `python3-tk` and `python3-venv` if needed (`sudo apt install python3-tk python3-venv`). A graphical desktop is required. A file path can be passed as the first argument to open it directly.

## Open data

- **tomo4D:** select a reconstructed slice `.h5`. The reader recognizes the original format: root datasets named by real-space row (`0000`, `0001`, etc.), each shaped `(Nx, Nqy, Nqx)`. Rows are sorted numerically. Volume files with 4D rows are rejected. Display coordinates are local zero-based indices even if the first stored row number is not zero.
- **ARINA:** select the `*_master.h5` file. Keep its numbered HDF5 data files in their original relative locations. The reader follows the master file's `/entry/data/data_XXXXXX` links in numerical order. It registers LZ4 and bitshuffle-LZ4 HDF5 filters through `hdf5plugin`. Selecting a numbered data file redirects to the matching master when found. Enter the actual scan width (X) when prompted; height is calculated from the number of frames. The suggested width is only a factor near the square root, not acquisition metadata. Frames are assumed to be in ordinary row-major raster order (X changes fastest), without flyback frames, serpentine scanning or multiple acquisitions. No implicit Y flip is performed.
- **Generic HDF5:** a single 4D dataset shaped `(Ny, Nx, Nqy, Nqx)` is also accepted, except numbered tomo4D volume rows.

## Controls

Two linked images are displayed: real space on the left and diffraction on the right.

| Image | Mouse | Action |
|---|---|---|
| Real space | Left click/drag | Center the current point or rectangle at the cursor |
| Real space | Right drag | Draw a new rectangular ROI; right click selects a single pixel |
| Diffraction | Left click/drag | Move the detector center |
| Diffraction | Right drag | Change outer radius |
| Diffraction | Shift + right drag | Change inner radius (switches to ring mode) |

Both selections can also be edited numerically; press Enter or the relevant Apply button. ROI X/Y are the top-left pixel and width/height are positive integer pixel counts. Detector coordinates and radii are in diffraction pixels; center and radii may be fractional. Disk mode sets the inner radius to zero. Full detector selects a disk encompassing every detector pixel. Whole scan averages all patterns. Overlays update while dragging, and calculations start on mouse release. The previous image remains visible until the new result is ready. Cancel calculations stops pending work between read blocks.

## Display settings

Each image has independent settings. Low and High are either percentiles (0–100) or raw intensity cutoffs. Gamma below 1 brightens midtones, above 1 darkens them. Brightness is an additive offset on the normalized scale (0 = neutral); contrast is a multiplier around 0.5 (1 = neutral). Press Apply display or Enter. Reset restores defaults. Display settings never modify the scientific arrays.

The virtual detector sums all diffraction pixels whose centers lie within the disk or annulus. The diffraction image is the arithmetic mean of all patterns in the selected real-space rectangle. Accumulation uses float64, preserving negative reconstructed values and avoiding integer overflow. No detector bad-pixel, saturation, flat-field, background, calibration or scan-distortion correction is automatically applied; use corrected data where appropriate. Nonfinite values propagate in the calculations and are excluded from display percentile estimation.

## Memory and export

Read4D streams blocks from disk rather than loading the entire 4D array into RAM. Calculations run in worker threads. Large or compressed datasets may take time to recompute the full virtual image, especially on network storage. Memory is bounded by the block size, HDF5 chunk caches and output arrays, rather than total dataset size. Source files are opened read-only. Save image arrays exports a `.npz` containing raw (not display-adjusted) `real_space`, `diffraction`, `detector` (cx, cy, inner, outer), `roi` (x, y, width, height), and `source`.

## Demo and tests

Use **Create demo...** in the application, or run:

```bash
python read4D.py --make-demo demo.h5
python read4D.py demo.h5
```

The synthetic file has an elliptical inclusion and diffraction patterns with a central beam, a ring and spots. It is not experimental data. The command refuses to overwrite an existing demo file.

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Tests cover the tomo4D row format, linked ARINA master with multiple unevenly sized data files, generic cubes, detector sums, ROI means, cancellation, missing links, volume rejection and display controls. Two additional tests generate LZ4 and bitshuffle-LZ4 compressed ARINA-style data when hdf5plugin is installed. The development environment lacked hdf5plugin and network access, so those two tests were skipped here. Real instrument files have not yet been tested. A GUI smoke test was run under a virtual X display.

## References

- Assignment: https://github.com/ShaiKiriati/2027Course_assignments/blob/main/day08/README.md
- DECTRIS HDF5 layout: https://www.dectris.com/en/support/downloads/header-docs/hdf5/
- Compression filters: https://hdf5plugin.readthedocs.io/en/stable/usage.html
