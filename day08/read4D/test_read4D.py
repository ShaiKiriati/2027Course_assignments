import threading
from concurrent.futures import CancelledError
import h5py
import numpy as np
import pytest
from read4D import (inspect_source, detector_mask, virtual_image, average_diffraction,
                    display_image, create_demo)


@pytest.fixture
def cube():
    return np.arange(3*5*6*8, dtype=np.uint16).reshape(3, 5, 6, 8)


def make_master(tmp_path, cube, compression=None):
    frames = cube.reshape(-1, *cube.shape[-2:])
    master = tmp_path / 'scan_master.h5'
    with h5py.File(master, 'w') as f:
        group = f.create_group('entry/data')
        # Deliberately insert in reverse order, with uneven file boundaries.
        for i, (start, stop) in reversed(list(enumerate([(0, 4), (4, 11), (11, 15)], 1))):
            name = f'scan_data_{i:06}.h5'
            with h5py.File(tmp_path / name, 'w') as part:
                part.create_dataset('entry/data/data', data=frames[start:stop], compression=compression)
            group[f'data_{i:06}'] = h5py.ExternalLink(name, '/entry/data/data')
    return master


def check_results(source, cube):
    assert source.shape == cube.shape
    mask = detector_mask(source.detector_shape, 3.2, 2.1, 1.2, 3.5)
    np.testing.assert_allclose(virtual_image(source, mask), cube[:, :, mask].sum(axis=-1, dtype=np.float64))
    np.testing.assert_allclose(average_diffraction(source, (1, 0, 3, 3)), cube[:, 1:4].mean(axis=(0, 1), dtype=np.float64))
    np.testing.assert_allclose(average_diffraction(source, (4, 2, 1, 1)), cube[2, 4])


def test_tomo_rows(tmp_path, cube):
    path = tmp_path / 'slice.h5'
    data = cube.astype(np.float16)/7 - 20
    with h5py.File(path, 'w') as f:
        for y in (2, 0, 1):
            f.create_dataset(f'{y+10:04}', data=data[y], compression='gzip')
    source = inspect_source(path)
    assert source.kind == 'tomo4D slice'
    check_results(source, data)


def test_master(tmp_path, cube):
    path = make_master(tmp_path, cube)
    source = inspect_source(path)
    assert source.scan_shape is None
    with pytest.raises(ValueError):
        source.with_width(4)
    check_results(source.with_width(5), cube)
    assert inspect_source(tmp_path/'scan_data_000002.h5').path == path


@pytest.mark.parametrize('codec', ['lz4', 'bslz4'])
def test_compressed_master(tmp_path, cube, codec):
    plugin = pytest.importorskip('hdf5plugin')
    compression = plugin.LZ4() if codec == 'lz4' else plugin.Bitshuffle(cname='lz4')
    path = make_master(tmp_path, cube, compression)
    check_results(inspect_source(path).with_width(5), cube)


def test_missing_link(tmp_path, cube):
    path = make_master(tmp_path, cube)
    (tmp_path/'scan_data_000002.h5').unlink()
    with pytest.raises(ValueError, match='Cannot resolve'):
        inspect_source(path)


def test_cube(tmp_path, cube):
    path = tmp_path/'cube.h5'
    with h5py.File(path, 'w') as f:
        f['nested/data'] = cube
    check_results(inspect_source(path), cube)


def test_volume_rejected(tmp_path):
    path = tmp_path/'volume.h5'
    with h5py.File(path, 'w') as f:
        f['0000'] = np.zeros((2, 3, 4, 5))
    with pytest.raises(ValueError, match='volumes'):
        inspect_source(path)


def test_detector():
    disk = detector_mask((5, 5), 2, 2, 0, 1)
    ring = detector_mask((5, 5), 2, 2, 1, 1.1)
    assert disk.sum() == 5 and ring.sum() == 4
    with pytest.raises(ValueError):
        detector_mask((5, 5), 2, 2, 2, 1)


def test_display():
    data = np.array([[-1., 0., 1., np.nan]])
    original = data.copy()
    np.testing.assert_allclose(display_image(data, -1, 1, mode='Intensity'), [[0, .5, 1, np.nan]], equal_nan=True)
    np.testing.assert_allclose(display_image(data, -1, 1, gamma=.5, mode='Intensity'), [[0, np.sqrt(.5), 1, np.nan]], equal_nan=True)
    np.testing.assert_array_equal(data, original)
    assert np.isfinite(display_image(np.ones((2, 2)))).all()
    with pytest.raises(ValueError):
        display_image(data, 90, 10)


def test_cancel_and_roi_validation(tmp_path, cube):
    source = inspect_source(make_master(tmp_path, cube)).with_width(5)
    cancel = threading.Event(); cancel.set()
    with pytest.raises(CancelledError):
        virtual_image(source, np.ones(source.detector_shape, dtype=bool), cancel)
    with pytest.raises(ValueError):
        average_diffraction(source, (4, 2, 2, 1))


def test_demo(tmp_path):
    path = tmp_path/'demo.h5'
    create_demo(path)
    assert inspect_source(path).shape == (40, 56, 64, 64)
