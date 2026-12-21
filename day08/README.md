# Read4D
interactive 4DSTEM reader that can read different formats of 4DSTEM datasets. Current version is in: read4D_v2/read4D_v2.3/

## Supported data types

 - .h5, as saved by tomo4D (in v1, only slices, not volumes)
 - hdf5 (h5 master and numbered h5 data files) as saved by DECTRIS ARINA (both bslz4 and lz4)

## features

- choose file to load
- apply virtual detector (ring/disk) to diffraction to generate real-space image (by setting the numbers or by dragging)
- move marker/area across the real-space image to display this area's averaged diffraction (by setting the numbers or by dragging)
- change gamma, brightness/contrast and cutoffs for both images

## Version Guide
|Version | 	Main changes|
| --- | --- |
|v1.0	| Initial implementation according to the GitHub README. Tkinter GUI, HDF5 reading for ARINA and tomo4D datasets, virtual bright-field and dark-field detectors, rectangular ROI selection, image display adjustments and data export.|
|v1.1	| Automatic application of numerical selection parameters. Improved mouse-based ROI selection. Automatic recalculation without pressing Apply after entering values.|
|v1.2	| Introduced automatic brightness and contrast adjustment for the real-space image whenever the virtual detector changes, using percentile-based normalization. Added an option to disable automatic adjustment.|
|v1.3	| Attempted to fix the blank real-space image by using actual intensity cutoffs instead of percentile values. Added intensity diagnostics and fallback normalization.|
|v1.4	| Removed all real-space brightness, contrast and gamma controls. Switched to direct grayscale display of integrated detector values with automatic min-max scaling. Successfully resolved the blank real-space image issue.|
|v1.5	| Added optional burned-pixel cleaning for diffraction patterns using neighboring pixel medians and an adjustable sensitivity threshold. Introduced live image recalculation while dragging either ROI.|
|v1.6	| Moved burned-pixel cleaning controls above the images to prevent them from being hidden. Made the window size adaptive. However, this resulted in excessively small images.|
|v2.0	| Complete GUI redesign inspired by NOVENA. Replaced Tkinter and Matplotlib rendering with PySide6 (Qt). Introduced a dark theme, large image viewers, collapsible and scrollable inspector, independent zooming and panning, full-screen mode and improved interactive selections. Retained the previous data-processing functionality.|
|v2.1 | Major performance optimization for large datasets and network drives. Introduced RAM and local SSD caching, moving HDF5 reading and decompression to the loading stage. Added persistent cache reuse, automatic loading-mode selection, radial integral precalculation, low-resolution previews while dragging, full-resolution calculation upon release, cancellation of obsolete calculations, progress indicators with estimated remaining time, and cache management. Pinned Qt to 6.8.3 to address the DLL compatibility issue.|
|v2.2 | Added support for 5D tomo4D subvolumes, with automatic recognition of 4D versus 5D datasets. Introduced a vertical Z-slice slider next to the real-space image, automatically initialized to the middle slice. Both real-space and diffraction images update when changing Z, while preserving ROI geometry, detector geometry, zoom and pan. Extended RAM and SSD caching to support entire volumes, with contiguous Z-slice storage for efficient access. Added the selected Z index to exported data. Changed the crosshair cursor to light blue for improved visibility.|
|v2.3 | Added an optional radial intensity profile in a resizable, collapsible panel below the diffraction image. Radial averaging uses the virtual detector center, including fractional-pixel coordinates, and updates automatically when changing the detector center, real-space ROI or Z slice. Added markers indicating the inner and outer detector radii. Supports both linear and logarithmic intensity scales. Respects burned-pixel cleaning while remaining independent of brightness, contrast and gamma adjustments. Calculates the profile from the existing diffraction image without additional HDF5 reading.|
