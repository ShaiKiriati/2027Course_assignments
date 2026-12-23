import threading
from concurrent.futures import CancelledError
import h5py
import numpy as np
import pytest
import importlib.util
import sys
from pathlib import Path
spec = importlib.util.spec_from_file_location('read4d_v2', Path(__file__).with_name('read4D_v2.4.py'))
app_module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = app_module
spec.loader.exec_module(app_module)
from read4d_v2 import (inspect_source, detector_mask, virtual_image, average_diffraction,
                    display_image, create_demo, clean_burned_pixels, real_levels,
                    grayscale_bytes, roi_from_drag, detector_from_drag)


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


def test_single_row_volume(tmp_path):
    path = tmp_path/'volume.h5'
    with h5py.File(path, 'w') as f:
        f['0010'] = np.zeros((2, 3, 4, 5))
    source = inspect_source(path)
    assert source.kind == 'tomo4D subvolume'
    assert source.volume_shape == (2, 1, 3, 4, 5)
    assert source.z_index == 1
    assert source.with_z(0).shape == (1, 3, 4, 5)
    with pytest.raises(IndexError): source.with_z(2)
    with pytest.raises(IndexError): source.with_z(-1)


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


def test_cleaning():
    data = np.full((12, 12), 100.)
    data[3, 3] = 10000
    data[8, 8] = 0
    clean, mask = clean_burned_pixels(data)
    assert mask.sum() == 2
    assert np.all(clean == 100)
    assert data[3, 3] == 10000 and data[8, 8] == 0


def test_real_scaling():
    a = np.array([[0., 1., 2., np.nan]])
    lo, hi, _ = real_levels(a)
    np.testing.assert_array_equal(grayscale_bytes(a, lo, hi), [[0, 127, 255, 0]])
    for v in (0., -2., 3.):
        a = np.full((2, 2), v)
        lo, hi, _ = real_levels(a)
        assert np.all(np.abs(grayscale_bytes(a, lo, hi).astype(int)-127) <= 1)
    lo, hi, _ = real_levels(np.full((2, 2), np.nan))
    assert (lo, hi) == (0, 1)


def test_roi_geometry():
    assert roi_from_drag((10, 20), (4, 6), (1, 2)) == (1, 2, 4, 5)
    assert roi_from_drag((10, 20), (0, 0), (30, 30)) == (0, 0, 20, 10)
    assert roi_from_drag((10, 20), (5, 5), (6, 7), (3, 3, 4, 4)) == (4, 5, 4, 4)
    assert roi_from_drag((10, 20), (5, 5), (30, 30), (3, 3, 4, 4)) == (16, 6, 4, 4)


def test_detector_geometry():
    old = (5., 6., 2., 4.)
    assert detector_from_drag((20, 20), 'move', (6, 6), (9, 7), old) == (8., 7., 2., 4.)
    assert detector_from_drag((20, 20), 'center', (6, 6), (9, 7), old) == (9., 7., 2., 4.)
    assert detector_from_drag((20, 20), 'outer', (9, 6), (12, 6), old) == (5., 6., 2., 7.)
    assert detector_from_drag((20, 20), 'inner', (7, 6), (8, 6), old) == (5., 6., 3., 4.)


def test_qt_workspace(tmp_path, cube, monkeypatch):
    # Runs when the optional GUI dependencies are installed. No real monitor needed.
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6 import QtWidgets as W, QtCore as C, QtTest as T
    import time
    app = W.QApplication.instance() or W.QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet(app_module.STYLE)
    window = app_module.make_gui_classes()()
    window.resize(1366, 768)
    window.show()
    path = tmp_path/'cube.h5'
    with h5py.File(path, 'w') as f: f['data'] = cube
    def wait_for(predicate):
        end = time.monotonic()+5
        while time.monotonic() < end:
            app.processEvents()
            if predicate(): return
            T.QTest.qWait(20)
        assert predicate()
    try:
        window.load(path, mode="direct")
        wait_for(lambda: not window.loading and not window.jobs and not window.dirty)
        assert not window.views['real'].image.isNull()
        assert not window.views['diff'].image.isNull()
        assert window.clean_toggle.isVisible()
        assert window.views['real'].width() > 400
        window.clean_toggle.setChecked(True)
        assert window.clean.isChecked()
        window.inspector_action.setChecked(False)
        app.processEvents()
        assert not window.inspector.isVisible()
        assert window.views['real'].width() > 500
        # Live update before release, not only after a drag ends.
        view = window.views['real']
        p1 = view.screen_pos(0, 0).toPoint()
        p2 = view.screen_pos(1, 1).toPoint()
        T.QTest.mousePress(view, C.Qt.MouseButton.LeftButton, pos=p1)
        T.QTest.mouseMove(view, p2, 30)
        wait_for(lambda: window.completed.get('diff') == (0, 0, 2, 2))
        np.testing.assert_allclose(window.raw['diff'], cube[:2, :2].mean(axis=(0, 1)))
        T.QTest.mouseRelease(view, C.Qt.MouseButton.LeftButton, pos=p2)
        window.full_detector()
        wait_for(lambda: not window.loading and not window.jobs and not window.dirty)
        np.testing.assert_allclose(window.raw['real'], cube.sum(axis=(2, 3)))
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('mode', ['ram', 'ssd'])
@pytest.mark.parametrize('layout', ['rows', 'master', 'cube'])
def test_cache_lossless_and_no_hdf5_reads(tmp_path, cube, monkeypatch, mode, layout):
    data = cube.astype(np.float16)/7-20 if layout == 'rows' else cube
    if layout == 'master':
        source = inspect_source(make_master(tmp_path, data)).with_width(5)
    else:
        path = tmp_path/'data.h5'
        with h5py.File(path, 'w') as f:
            if layout == 'rows':
                for y in range(len(data)): f.create_dataset(f'{y:04}', data=data[y], compression='gzip')
            else: f['data'] = data
        source = inspect_source(path)
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 2*1024**3)
    cached = app_module.prepare_source(source, mode, tmp_path/'cache')
    np.testing.assert_array_equal(cached.array.reshape(data.shape), data)
    assert cached.dtype == data.dtype
    def no_hdf5(*args, **kwargs): raise AssertionError('Unexpected HDF5 read')
    monkeypatch.setattr(h5py, 'File', no_hdf5)
    check_results(cached, data)


def test_persistent_reuse_and_invalidation(tmp_path, cube, monkeypatch):
    path = tmp_path/'data.h5'
    with h5py.File(path, 'w') as f: f['data'] = cube
    source = inspect_source(path)
    cache = tmp_path/'cache'
    a = app_module.prepare_source(source, 'ssd', cache)
    assert a.mode == 'SSD'
    b = app_module.prepare_source(source, 'ssd', cache)
    assert b.mode == 'SSD (reused)' and a.cache_path == b.cache_path
    with h5py.File(path, 'r+') as f: f['data'][0,0,0,0] = 999
    c = app_module.prepare_source(inspect_source(path), 'ssd', cache)
    assert c.cache_path != a.cache_path and c.array[0,0,0] == 999


def test_external_link_change_invalidates_cache(tmp_path, cube):
    path = make_master(tmp_path, cube)
    source = inspect_source(path).with_width(5)
    a = app_module.prepare_source(source, 'ssd', tmp_path/'cache')
    with h5py.File(tmp_path/'scan_data_000001.h5', 'r+') as f: f['entry/data/data'][0,0,0] = 999
    b = app_module.prepare_source(source, 'ssd', tmp_path/'cache')
    assert a.cache_path != b.cache_path and b.array[0,0,0] == 999


def test_cache_cancellation_and_session_cleanup(tmp_path, cube):
    import gc
    path = tmp_path/'data.h5'
    with h5py.File(path, 'w') as f: f['data'] = cube
    source = inspect_source(path)
    directory = tmp_path/'cache'
    cancel = threading.Event()
    with pytest.raises(CancelledError):
        app_module.prepare_source(source, 'ssd', directory, True, cancel, lambda _: cancel.set())
    assert not list(directory.iterdir())
    cached = app_module.prepare_source(source, 'ssd', directory, False)
    path = cached.cache_path
    assert path.exists()
    del cached
    gc.collect()
    assert not path.exists()


def test_auto_mode_and_ram_guard(tmp_path, cube, monkeypatch):
    path = tmp_path/'data.h5'
    with h5py.File(path, 'w') as f: f['data'] = cube
    source = inspect_source(path)
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 0)
    assert app_module.prepare_source(source, 'auto', tmp_path/'cache').mode == 'SSD'
    with pytest.raises(MemoryError): app_module.prepare_source(source, 'ram')
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 1024**3)
    assert app_module.prepare_source(source, 'auto').mode == 'RAM'


@pytest.mark.parametrize('mode', ['direct', 'ram', 'ssd'])
def test_previews_and_radial(tmp_path, monkeypatch, mode):
    rng = np.random.default_rng(11)
    data = rng.normal(size=(9, 13, 7, 10)).astype(np.float16)
    path = tmp_path/'data.h5'
    with h5py.File(path, 'w') as f:
        for y in range(len(data)): f.create_dataset(f'{y:04}', data=data[y], compression='gzip')
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 2*1024**3)
    source = app_module.prepare_source(inspect_source(path), mode, tmp_path/'cache')
    center = (4.5, 3.)
    radial = app_module.build_radial(source, center)
    for inner, outer in [(0, 1.5), (1.5, 3.5), (2.2, 5.7), (0, 99)]:
        geometry = (*center, inner, outer)
        mask = detector_mask(source.detector_shape, *geometry)
        expected = data[:, :, mask].sum(axis=-1, dtype=np.float64)
        np.testing.assert_allclose(radial.image(geometry), expected, atol=1e-10)
        np.testing.assert_allclose(virtual_image(source, mask), expected, atol=1e-10)
        np.testing.assert_allclose(app_module.virtual_preview(source, mask), expected[::4, ::4].repeat(4, 0).repeat(4, 1)[:9,:13])
    assert radial.image((4., 3., 0., 2.)) is None
    np.testing.assert_allclose(app_module.diffraction_preview(source, (1, 2, 11, 7)), data[2:9:4,1:12:4].mean(axis=(0,1), dtype=np.float64))


def test_nonfinite_detector_and_radial_guard(tmp_path, monkeypatch):
    path = tmp_path/'data.h5'
    data = np.ones((2, 2, 4, 4), dtype=np.float16)
    data[:,:,0,0] = np.nan
    with h5py.File(path, 'w') as f: f['data'] = data
    source = inspect_source(path)
    mask = detector_mask(source.detector_shape, 2, 2, 0, 1)
    np.testing.assert_array_equal(virtual_image(source, mask), np.full((2,2), 5.))
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 2*1024**3)
    with pytest.raises(ValueError, match='finite'): app_module.build_radial(source, (2,2))
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 0)
    with pytest.raises(MemoryError): app_module.build_radial(source, (2,2))


def test_auto_prefers_existing_ssd_cache(tmp_path, cube, monkeypatch):
    path = tmp_path/'data.h5'
    with h5py.File(path, 'w') as f: f['data'] = cube
    source = inspect_source(path)
    a = app_module.prepare_source(source, 'ssd', tmp_path/'cache')
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 2*1024**3)
    b = app_module.prepare_source(source, 'auto', tmp_path/'cache')
    assert b.mode == 'SSD (reused)' and a.cache_path == b.cache_path


def test_preview_across_chunk_boundaries(tmp_path, monkeypatch):
    data = np.arange(7*17*5*6, dtype=np.float16).reshape(7,17,5,6)
    path = tmp_path/'rows.h5'
    with h5py.File(path, 'w') as f:
        for y in range(len(data)):
            f.create_dataset(f'{y:04}', data=data[y], chunks=(3,5,6), compression='gzip')
    monkeypatch.setattr(app_module, 'BLOCK_BYTES', 5*6*8*5)
    source = inspect_source(path)
    mask = detector_mask(source.detector_shape, 2., 2., 0., 2.)
    expected = data[:,:,mask].sum(axis=-1, dtype=np.float64)
    np.testing.assert_allclose(app_module.virtual_preview(source, mask), expected[::4,::4].repeat(4,0).repeat(4,1)[:7,:17])
    np.testing.assert_allclose(app_module.diffraction_preview(source, (2,1,14,6)), data[1:7:4,2:16:4].mean(axis=(0,1), dtype=np.float64))


@pytest.fixture
def volume():
    # Asymmetric axes, signed values, and unique Z patterns expose axis swaps.
    rng = np.random.default_rng(172)
    return (rng.normal(size=(5, 3, 5, 6, 8))*10 + np.arange(5)[:,None,None,None,None]*50).astype(np.float16)


def write_volume(path, volume, layout='rows'):
    with h5py.File(path, 'w') as f:
        if layout == 'rows':
            for y in reversed(range(volume.shape[1])):
                f.create_dataset(f'{y+17:04}', data=volume[:,y], chunks=(2,2,3,4), compression='gzip')
        else:
            f.create_dataset('volume', data=volume, compression='gzip')
    return path


@pytest.mark.parametrize('layout', ['rows', 'cube'])
@pytest.mark.parametrize('mode', ['direct', 'ram', 'ssd'])
def test_volume_planes(tmp_path, volume, monkeypatch, layout, mode):
    path = write_volume(tmp_path/'volume.h5', volume, layout)
    source = inspect_source(path)
    assert source.volume_shape == volume.shape
    assert source.z_index == 2
    assert source.frames == 15
    monkeypatch.setattr(app_module, 'ram_budget', lambda: 2*1024**3)
    progress = []
    cached = app_module.prepare_source(source, mode, tmp_path/'cache', progress=progress.append)
    if mode != 'direct':
        assert progress[-1] == 1 and progress == sorted(progress)
        np.testing.assert_array_equal(cached._storage.reshape(volume.shape), volume)
        def no_hdf5(*args, **kwargs): raise AssertionError('Unexpected HDF5 read')
        monkeypatch.setattr(h5py, 'File', no_hdf5)
    for z in [2, 0, 4, 1, 3]:
        plane = cached.with_z(z)
        check_results(plane, volume[z])
        assert plane.z_index == z
        mask = detector_mask(plane.detector_shape, 3.5, 2.5, 0, 3)
        expected = volume[z][:,:,mask].sum(axis=-1, dtype=np.float64)
        np.testing.assert_allclose(app_module.virtual_preview(plane, mask), expected[::4,::4].repeat(4,0).repeat(4,1)[:3,:5])
        np.testing.assert_allclose(app_module.diffraction_preview(plane, (0,0,5,3)), volume[z,::4,::4].mean(axis=(0,1), dtype=np.float64))
    assert cached.z_index == 2  # original worker view is immutable
    radial = app_module.build_radial(cached.with_z(4), (3.5, 2.5))
    np.testing.assert_allclose(radial.image((3.5,2.5,0,3)), volume[4][:,:,mask].sum(axis=-1, dtype=np.float64))


def test_volume_cache_reuse(tmp_path, volume):
    path = write_volume(tmp_path/'volume.h5', volume)
    source = inspect_source(path)
    cache = tmp_path/'cache'
    a = app_module.prepare_source(source, 'ssd', cache)
    b = app_module.prepare_source(source.with_z(0), 'ssd', cache)
    assert b.mode == 'SSD (reused)' and a.cache_path == b.cache_path
    np.testing.assert_array_equal(b.array.reshape(volume[0].shape), volume[0])
    assert a.z_index == 2 and b.z_index == 0
    with h5py.File(path, 'r+') as f: f['0017'][0,0,0,0] = 999
    c = app_module.prepare_source(inspect_source(path), 'ssd', cache)
    assert c.cache_path != a.cache_path
    assert c.with_z(0).array[0,0,0] == 999


def test_volume_temporary_cache_lifetime(tmp_path, volume):
    import gc
    source = inspect_source(write_volume(tmp_path/'volume.h5', volume))
    root = app_module.prepare_source(source, 'ssd', tmp_path/'cache', False)
    path = root.cache_path
    a = root.with_z(0)
    b = a.with_z(4)
    del root, a
    gc.collect()
    assert path.exists()
    check_results(b, volume[4])
    del b
    gc.collect()
    assert not path.exists()


def test_volume_cancel_and_budget(tmp_path, volume, monkeypatch):
    source = inspect_source(write_volume(tmp_path/'volume.h5', volume))
    cancel = threading.Event()
    directory = tmp_path/'cache'
    with pytest.raises(CancelledError):
        app_module.prepare_source(source, 'ssd', directory, True, cancel, lambda _: cancel.set())
    assert not list(directory.iterdir())
    # One plane fits, but the entire volume does not.
    monkeypatch.setattr(app_module, 'ram_budget', lambda: volume[0].nbytes*2)
    with pytest.raises(MemoryError): app_module.prepare_source(source, 'ram')
    assert app_module.prepare_source(source, 'auto', directory).mode == 'SSD'


@pytest.mark.parametrize('problem', ['mixed', 'shape', 'dtype', 'gap'])
def test_invalid_volume(tmp_path, problem):
    path = tmp_path/'bad.h5'
    with h5py.File(path, 'w') as f:
        f['0010'] = np.zeros((3,5,6,8), dtype=np.float16)
        shape = {'mixed': (5,6,8), 'shape': (2,5,6,8)}.get(problem, (3,5,6,8))
        f['0012' if problem == 'gap' else '0011'] = np.zeros(shape, dtype=np.float32 if problem == 'dtype' else np.float16)
    with pytest.raises(ValueError): inspect_source(path)


def test_qt_z_slider(tmp_path, volume, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6 import QtWidgets as W, QtTest as T
    import time
    app = W.QApplication.instance() or W.QApplication([])
    window = app_module.make_gui_classes()()
    window.resize(1366,768)
    window.show()
    def wait():
        end = time.monotonic()+5
        while time.monotonic() < end:
            app.processEvents()
            if not window.loading and not window.jobs and not window.dirty: return
            T.QTest.qWait(20)
        assert False, 'Timed out waiting for GUI calculations'
    try:
        path = write_volume(tmp_path/'volume.h5', volume)
        window.load(path, mode='direct')
        wait()
        assert window.z_panel.isVisible() and window.z_slider.value() == 2
        assert window.z_slider.maximum() == 4
        window.full_detector()
        window.whole_scan()
        wait()
        roi, detector = window.roi, window.detector
        for z in [0,4,1]:
            window.z_slider.setValue(z)
            wait()
            assert window.source.z_index == z
            assert window.roi == roi and window.detector == detector
            np.testing.assert_allclose(window.raw['real'], volume[z].sum(axis=(2,3), dtype=np.float64))
            np.testing.assert_allclose(window.raw['diff'], volume[z].mean(axis=(0,1), dtype=np.float64))
        # Rapid changes must never allow an old result to win.
        window.z_slider.setValue(3)
        window.flush()
        window.z_slider.setValue(0)
        wait()
        np.testing.assert_allclose(window.raw['real'], volume[0].sum(axis=(2,3), dtype=np.float64))
        path = tmp_path/'slice.h5'
        with h5py.File(path, 'w') as f: f['data'] = volume[0]
        window.load(path, mode='direct')
        wait()
        assert not window.z_panel.isVisible()
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('center', [(2., 1.), (2.25, 1.7), (0., 0.), (-3.2, 4.5)])
def test_radial_profile_reference(center):
    data = np.arange(35, dtype=float).reshape(5, 7)-18
    data[0, 0] = np.nan
    data[2, 3] = np.inf
    cx, cy = center
    radii, means, counts = app_module.radial_profile(data, cx, cy)
    yy, xx = np.indices(data.shape)
    distance = np.hypot(xx-cx, yy-cy)
    assert radii[0] == np.floor(distance.min())+.5
    assert radii[-1] == np.floor(distance.max())+.5
    for r, mean, count in zip(radii, means, counts):
        vals = data[(distance >= r-.5) & (distance < r+.5) & np.isfinite(data)]
        assert count == len(vals)
        if len(vals):
            np.testing.assert_allclose(mean, vals.mean())
        else:
            assert np.isnan(mean)
    assert counts.sum() == np.isfinite(data).sum()


def test_radial_profile_known_rings():
    yy, xx = np.indices((11, 13))
    ring = np.floor(np.hypot(xx-6, yy-5))
    radii, means, counts = app_module.radial_profile(3*ring-2, 6, 5)
    np.testing.assert_allclose(means[counts > 0], 3*(radii[counts > 0]-.5)-2)
    assert counts[0] == 1


def test_radial_profile_empty_bins_and_invalid_data():
    a = np.full((7, 7), np.nan)
    a[3, 3] = -4
    a[3, 6] = 9
    r, mean, counts = app_module.radial_profile(a, 3, 3)
    np.testing.assert_array_equal(counts, [1, 0, 0, 1, 0])
    np.testing.assert_allclose(mean, [-4, np.nan, np.nan, 9, np.nan], equal_nan=True)
    _, mean, counts = app_module.radial_profile(np.full((2, 3), np.inf), 0, 0)
    assert np.isnan(mean).all() and not counts.any()


@pytest.mark.parametrize('data,center', [(np.zeros((0, 3)), (0, 0)), (np.zeros(4), (0, 0)), (np.zeros((3, 3)), (np.nan, 0))])
def test_radial_profile_invalid(data, center):
    with pytest.raises(ValueError):
        app_module.radial_profile(data, *center)


def test_qt_radial_profile(tmp_path, volume, monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6 import QtWidgets as W, QtTest as T
    import time
    app = W.QApplication.instance() or W.QApplication([])
    window = app_module.make_gui_classes()()
    window.resize(1366, 768)
    window.show()
    def wait():
        end = time.monotonic()+5
        while time.monotonic() < end:
            app.processEvents()
            if not window.loading and not window.jobs and not window.dirty: return
            T.QTest.qWait(20)
        pytest.fail('Timed out waiting for GUI calculations')
    def check():
        expected = app_module.radial_profile(window.raw['diff'], *window.detector[:2])
        for actual, want in zip(window.profile_plot.profile, expected):
            np.testing.assert_allclose(actual, want, equal_nan=True)
    try:
        window.load(write_volume(tmp_path/'profile.h5', volume), mode='direct')
        wait()
        assert not window.profile_plot.isVisible()
        window.profile_toggle.setChecked(True)
        app.processEvents()
        assert window.profile_plot.isVisible()
        check()
        # Moving the center updates immediately, before any real-space read.
        window.det_fields[0].setValue(1.25)
        check()
        window.whole_scan()
        wait()
        check()
        window.z_slider.setValue(0)
        assert window.profile_plot.profile is None
        wait()
        check()
        window.clean.setChecked(True)
        cleaned, _ = clean_burned_pixels(window.raw['diff'], window.threshold.value())
        for actual, want in zip(window.profile_plot.profile, app_module.radial_profile(cleaned, *window.detector[:2])):
            np.testing.assert_allclose(actual, want, equal_nan=True)
        # Force a paint, then hide and restore the optional plot.
        assert not window.profile_plot.grab().isNull()
        window.profile_toggle.setChecked(False)
        assert not window.profile_plot.isVisible()
        window.profile_toggle.setChecked(True)
        assert window.profile_plot.isVisible()
    finally:
        window.close()
        app.processEvents()


def test_profile_axes_auto_and_visible_range():
    r = np.arange(5)+.5
    y = np.array([1000., 10., 20., 30., 5.])
    out, xr, yr = app_module.profile_axis_data(r, y)
    assert xr == (0., 5.) and yr == (5., 1000.)
    out, xr, yr = app_module.profile_axis_data(r, y, (1., 4.), (None, 25.))
    assert xr == (1., 4.) and yr == (10., 25.)
    np.testing.assert_array_equal(out, y)


def test_profile_axes_log_original_units():
    r = np.arange(5)+.5
    y = np.array([1000., 0., -2., 10., 100.])
    out, xr, yr = app_module.profile_axis_data(r, y, (1., None), (1., 100.), True)
    assert xr == (1., 5.) and yr == (0., 2.)
    np.testing.assert_allclose(out, [3., np.nan, np.nan, 1., 2.], equal_nan=True)
    np.testing.assert_array_equal(y, [1000., 0., -2., 10., 100.])
    _, _, yr = app_module.profile_axis_data(r, y, (1., None), log=True)
    assert yr == (1., 2.)


@pytest.mark.parametrize('x,y,log', [((4,2),(None,None),False), ((-1,None),(None,None),False), ((None,0),(None,None),False), ((None,None),(0,1),True), ((None,None),(None,-1),True), ((None,None),(2,1),False), ((None,None),(None,np.inf),False), ((None,None),(np.nan,None),False)])
def test_profile_axes_invalid(x,y,log):
    with pytest.raises(ValueError):
        app_module.validate_profile_limits(x,y,log)


def test_profile_axes_one_sided_outside_data():
    r = np.arange(3)+.5
    y = np.array([10.,20.,30.])
    _, xr, yr = app_module.profile_axis_data(r,y,(8.,None),(None,2.))
    assert xr[0] == 8 and xr[1] > 8
    assert yr[1] == 2 and yr[0] < 2
    _, _, yr = app_module.profile_axis_data(r, -y, log=True)
    assert yr == (0.,1.)


def test_profile_segment_clipping():
    clip = app_module.clip_profile_segment
    assert clip((0,0),(10,10),(2,8),(3,6)) == ((3.,3.),(6.,6.))
    assert clip((0,0),(1,1),(2,8),(3,6)) is None
    assert clip((0,5),(10,5),(2,8),(3,6)) == ((2.,5.),(8.,5.))
    a,b = clip((0,1e8),(1,0),(0,1),(0,10))
    np.testing.assert_allclose(a,(.9999999,10.),atol=1e-7)
    assert b == (1.,0.)


def test_qt_radial_axes(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    pytest.importorskip('PySide6')
    from PySide6 import QtWidgets as W
    app = W.QApplication.instance() or W.QApplication([])
    window = app_module.make_gui_classes()()
    try:
        window.resize(1366,768)
        window.show()
        window.profile_toggle.setChecked(True)
        plot = window.profile_plot
        r = np.arange(5)+.5
        profile = (r,np.array([1000.,10.,20.,30.,5.]),np.ones(5))
        plot.set_profile(profile,(0.,0.,1.,3.))
        plot.set_axis_limits((1.,4.),(None,25.))
        app.processEvents()
        assert not plot.grab().isNull()
        assert plot.axes_button.isVisible()
        assert plot.plot_ranges == ((1.,4.),(10.,25.))
        plot.set_log_intensity(True)
        plot.set_axis_limits((1.,4.),(1.,100.))
        assert not plot.grab().isNull()
        assert plot.plot_ranges == ((1.,4.),(0.,2.))
        plot.set_profile(profile,(0.,0.,1.,2.))
        assert plot.x_limits == (1.,4.) and plot.y_limits[True] == (1.,100.)
        plot.set_log_intensity(False)
        assert plot.y_limits[False] == (None,25.)
        plot.reset_axes()
        assert plot.x_limits == (None,None) and all(v == (None,None) for v in plot.y_limits.values())
    finally:
        window.close()
        app.processEvents()


@pytest.mark.parametrize('mode,low,high', [('Percentile', 1., 99.5), ('Intensity', -2., 9.)])
def test_tone_curve_matches_display(mode, low, high):
    data = np.array([[-3., -2., 0., 2.], [4., 9., 15., np.nan]])
    original = data.copy()
    levels = app_module.display_levels(data, low, high, mode)
    expected_levels = np.percentile(data[np.isfinite(data)], [low, high]) if mode == 'Percentile' else (low, high)
    np.testing.assert_allclose(levels, expected_levels)
    gamma, brightness, contrast = .42, .12, 1.35
    a = np.clip((data-levels[0])/(levels[1]-levels[0]), 0, 1)
    expected = np.clip((a-.5)*contrast+.5+brightness, 0, 1)**gamma
    np.testing.assert_allclose(app_module.tone_map(data, *levels, gamma, brightness, contrast), expected, equal_nan=True)
    np.testing.assert_allclose(display_image(data, low, high, gamma, brightness, contrast, mode), expected, equal_nan=True)
    np.testing.assert_array_equal(data, original)


@pytest.mark.parametrize('brightness,contrast', [(0., 1.), (.2, 1.5), (.7, 2.), (-.7, 2.)])
def test_tone_gamma_handle(brightness, contrast):
    low, high = -3., 20.
    x, base = app_module.tone_midpoint(low, high, brightness, contrast)
    assert low <= x <= high and 0 < base < 1
    for gamma in (.2, .7, 1., 2., 4.):
        output = base**gamma
        np.testing.assert_allclose(app_module.tone_map(np.array([x]), low, high, gamma, brightness, contrast), [output])
        np.testing.assert_allclose(app_module.tone_gamma(base, output), gamma)


def test_tone_gamma_clipped_and_constant():
    assert app_module.tone_midpoint(0., 1., 2., 1.) is None
    assert app_module.tone_midpoint(0., 1., -2., 1.) is None
    assert app_module.tone_midpoint(1., 1.) is None
    assert app_module.tone_gamma(.5, 0.) > 1.
    assert app_module.tone_gamma(.5, 1.) < 1.
    data = np.array([[2., 2., np.nan]])
    levels = app_module.display_levels(data, 1., 99.5)
    assert levels == (2., 2.)
    np.testing.assert_allclose(app_module.tone_map(data, *levels), [[.5, .5, np.nan]], equal_nan=True)
    assert app_module.display_levels(np.array([np.nan]), 1., 99.5) == (0., 1.)
    assert app_module.display_levels(np.array([0.]*1000+[100.]), 1., 99.5) == (0., 100.)


def test_tone_fit_range_and_cutoff_constraints():
    data_range = (-1., 1000000.)
    levels = (0., 5.)
    fit = app_module.tone_input_range(data_range, levels, True)
    full = app_module.tone_input_range(data_range, levels, False)
    assert fit[0] < 0 < 5 < fit[1] < 10
    assert full[0] < -1 and full[1] > 1000000
    assert app_module.tone_input_range((0., 0.), (0., 0.))[0] < 0
    assert app_module.tone_drag_cutoff('low', 2., 0., 5.) == (2., 5.)
    assert app_module.tone_drag_cutoff('high', 4., 0., 5.) == (0., 4.)
    lo, hi = app_module.tone_drag_cutoff('low', 6., 0., 5.)
    assert lo < hi == 5.
    lo, hi = app_module.tone_drag_cutoff('high', -1., 0., 5.)
    assert 0. == lo < hi


def test_qt_tone_curve_drag_and_sync(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM', 'offscreen')
    pytest.importorskip('PySide6')
    from PySide6 import QtWidgets as W, QtCore as C, QtGui as G, QtTest as T
    app = W.QApplication.instance() or W.QApplication([])
    window = app_module.make_gui_classes()()
    try:
        window.resize(1366, 768)
        window.show()
        data = np.arange(100, dtype=float).reshape(10, 10)
        window.raw['diff'] = data
        window.profile_toggle.setChecked(True)
        window.refresh_diff()
        window.show_tone_curve()
        app.processEvents()
        graph = window.tone_curve
        assert graph.isVisible() and not graph.grab().isNull()
        assert window.mode.currentText() == 'Percentile'
        np.testing.assert_allclose(graph.mapping[:2], np.percentile(data, [1., 99.5]))
        profile = window.profile_result
        old_image = window.views['diff'].image.copy()
        # Fail if tone-only changes re-read, re-clean, or re-average diffraction.
        def unexpected(*args, **kwargs):
            pytest.fail('Tone edit must not recalculate physical data')
        monkeypatch.setattr(window, 'diffraction_for_display', unexpected)
        monkeypatch.setattr(app_module, 'radial_profile', unexpected)
        monkeypatch.setattr(h5py, 'File', unexpected)
        def drag(name, target):
            start = graph.handles()[name].toPoint()
            T.QTest.mousePress(graph, C.Qt.MouseButton.LeftButton, pos=start)
            assert graph.drag == name
            move = G.QMouseEvent(C.QEvent.Type.MouseMove, C.QPointF(target), C.Qt.MouseButton.NoButton,
                                 C.Qt.MouseButton.LeftButton, C.Qt.KeyboardModifier.NoModifier)
            W.QApplication.sendEvent(graph, move)
            T.QTest.mouseRelease(graph, C.Qt.MouseButton.LeftButton, pos=target.toPoint())
            app.processEvents()
        mid = graph.handles()['gamma']
        rect = graph.plot_rect()
        drag('gamma', C.QPointF(mid.x(), rect.bottom()-.8*rect.height()))
        assert .2 < window.display_fields[2].value() < .5
        assert window.mode.currentText() == 'Percentile'
        assert window.views['diff'].image != old_image
        assert window.profile_result is profile
        high = graph.mapping[1]
        drag('low', graph.screen_point(20., 0.))
        assert window.mode.currentText() == 'Intensity'
        assert abs(window.display_fields[0].value()-20.) < 1e-6
        assert abs(window.display_fields[1].value()-high) < 1e-6
        window.display_fields[2].setValue(2.)
        assert graph.mapping[2] == 2.
        window.display_fields[3].setValue(.1)
        assert graph.mapping[3] == .1
        window.display_fields[4].setValue(1.2)
        assert graph.mapping[4] == 1.2
        graph.fit_range(False)
        assert graph.input_range[0] < 0 and graph.input_range[1] > 99
        window.reset_display()
        assert graph.mapping[2:] == (1., 0., 1.)
        assert window.mode.currentText() == 'Percentile'
        assert window.profile_result is profile and not window.jobs
        np.testing.assert_array_equal(window.raw['diff'], data)
    finally:
        window.close()
        app.processEvents()
