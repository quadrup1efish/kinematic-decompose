import runpy
from pathlib import Path

import h5py
import numpy as np
import pytest
from numpy.testing import assert_allclose

from kinematic_decompose.analysis.catalog._storage import CATALOG_DTYPE
from kinematic_decompose.analysis.gas_circularization import _crossing


def test_crossing_status():
    r = np.array([1., 2., 3.])
    assert_allclose(_crossing(r, np.array([10., 10., 10.]), 25)[0], 2.5)
    assert _crossing(r, np.array([10., 10., 10.]), 35)[1] == 'no_crossing'
    assert _crossing(r, np.array([10., 20., 1.]), 25)[1] == 'multiple_crossings'


def test_batch_resume_and_failure(tmp_path, monkeypatch):
    batch = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'scripts/tng_gas_circularization.py'))
    path = tmp_path / 'catalog.h5'
    rows = np.zeros(2, dtype=CATALOG_DTYPE)
    rows['snapNum'], rows['subfindID'] = 99, [10, 11]
    with h5py.File(path, 'w') as h5:
        h5.create_dataset('catalog', data=rows, maxshape=(None,))
        for sid in (10, 11):
            h5.create_group(f'99/{sid}')

    fail = True

    def measure(base, snap, sid, options):
        if sid == 10 and fail:
            raise ValueError('missing gas')
        return {'n_disk': 30, 'radius_kpc': np.arange(3)}

    compute, merge = batch['compute'], batch['merge']
    monkeypatch.setitem(compute.__globals__, '_measure_target', measure)
    sidecar = tmp_path / 'results.sqlite'
    assert compute('.', path, sidecar) == (1, 0, 1)
    with pytest.raises(ValueError, match='failed target'):
        merge(sidecar, path, apply=True)
    fail = False
    assert compute('.', path, sidecar) == (1, 1, 0)
    assert merge(sidecar, path) == 2
    with h5py.File(path, 'r') as h5:
        assert 'n_disk' not in h5['99/11'].attrs
    assert merge(sidecar, path, apply=True) == 2
    assert merge(sidecar, path, apply=True) == 2
    with h5py.File(path, 'r') as h5:
        assert 'gas_circularization' not in h5['99/10']
        result = h5['99/11'].attrs
        assert result['n_disk'] == 30 and 'radius_kpc' not in result
        table = h5['catalog']
        assert isinstance(table, h5py.Dataset)
        assert np.array_equal(rows, table[:])
