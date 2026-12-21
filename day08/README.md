### Read4D
interactive 4DSTEM reader that can read different formats of 4DSTEM datasets

## Supported data types

 - .h5, as saved by tomo4D (in v1, only slices, not volumes)
 - hdf5 (h5 master and numbered h5 data files) as saved by DECTRIS ARINA (both bslz4 and lz4)

## features

- choose file to load
- apply virtual detector (ring/disk) to diffraction to generate real-space image (by setting the numbers or by dragging)
- move marker/area across the real-space image to display this area's averaged diffraction (by setting the numbers or by dragging)
- change gamma, brightness/contrast and cutoffs for both images
