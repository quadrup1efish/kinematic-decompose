import pickle

import h5py
import numpy as np
import pytest

from kinematic_decompose.analysis import catalog as public_catalog
from kinematic_decompose.analysis.catalog import _decomposition, _snapshot, _storage, catalog


def test_unsupported_summary_dtype_is_not_modified(tmp_path):
    path = tmp_path / 'legacy.h5'
    with h5py.File(path, 'w') as h5:
        h5['catalog'] = [1]
    with pytest.raises(ValueError, match='no in-place migration'):
        catalog.batch_compute('mock', [(99, 7)], path)
    with h5py.File(path, 'r') as h5:
        assert set(h5) == {'catalog'}
        np.testing.assert_array_equal(h5['catalog'][:], [1])


def test_public_import():
    assert public_catalog.build_catalog is catalog.build_catalog


def test_full_snapshot_particle_fields_follow_evolution_setting():
    without_evolution = _snapshot._full_snapshot_particle_fields(track_evolution=False)
    with_evolution = _snapshot._full_snapshot_particle_fields(track_evolution=True)

    common_star_fields = [
        'Coordinates', 'Velocities', 'Masses', 'GFM_StellarFormationTime'
    ]
    assert without_evolution['star'] == common_star_fields
    assert with_evolution['star'] == common_star_fields + [
        'ParticleIDs', 'GFM_InitialMass'
    ]
    assert without_evolution['gas'] == ['Coordinates', 'Masses']
    assert without_evolution['dm'] == ['Coordinates']


def test_deferred_shape_property_is_marked_without_evaluation():
    class Record:
        def __init__(self):
            for name in ('mass', 'krot', 'beta', 'AM', 'vel_disp', 'vr_disp',
                         'vR_disp', 'vz_disp', 'v_circ', 'v_rot', 'ke', 'r50',
                         'R50', 'z50', 't50', 'Mdyn', 'Mass_frac'):
                setattr(self, name, 1.0)

        @property
        def shape(self):
            pytest.fail('Deferred shape must not be evaluated')

    sim = type('Sim', (), {})()
    for name in ('s', 'disk', 'colddisk', 'warmdisk', 'spheroid', 'bulge',
                 'halo', 'counter_rotating_disk'):
        setattr(sim, name, Record())
    result = _decomposition.save_structure_properties(sim, include_shape=False)
    assert result['star']['shape'].shape == (3,)
    assert np.isnan(result['star']['shape']).all()


def test_sb_diagnostic_batch_updates_and_resumes_catalog_row(monkeypatch, tmp_path):
    path = tmp_path / 'diagnostics.h5'
    with h5py.File(path, 'w') as h5:
        ds = h5.create_dataset('catalog', shape=(0,), maxshape=(None,),
                               dtype=_storage.CATALOG_DTYPE)
        row = np.zeros(1, dtype=_storage.CATALOG_DTYPE)
        row['snapNum'], row['subfindID'] = 99, 7
        row['s_b'] = np.nan
        ds.resize(1, axis=0)
        ds[:] = row
        grp = h5.require_group('99/7')
        grp.attrs.update(_complete=True, _s_b_status='pending',
                         _s_b_method='SubhaloVel_global_proxy')

    calls = []
    monkeypatch.setattr(catalog, 'measure_subhalovel_velocity_offset',
                        lambda *args, **kwargs: calls.append(args) or {
                            'valid': True, 's_b': .25,
                            'v_total': np.array([1., 2., 3.])})
    assert catalog.run_sb_batch('mock', path, targets=[(99, 7)]) == (1, 0, 0)
    assert calls == [('mock', 99, 7)]
    with h5py.File(path, 'r') as h5:
        assert h5['99/7/s_b'][()] == pytest.approx(.25)
        assert h5['99/7'].attrs['_s_b_status'] == 'complete'
        catalog_rows = h5['catalog'][:]
        assert catalog_rows[0]['s_b'] == pytest.approx(.25)

    monkeypatch.setattr(catalog, 'measure_subhalovel_velocity_offset',
                        lambda *args, **kwargs: pytest.fail('Completed diagnostic must skip'))
    assert catalog.run_sb_batch('mock', path, targets=[(99, 7)]) == (0, 1, 0)


@pytest.mark.parametrize('radius', [200., 0.])
def test_store_catalog_velocities(monkeypatch, tmp_path, radius):
    def load_single(base, snap, *, subhaloID=None, haloID=None):
        assert (base, snap) == ('mock', 21)
        if subhaloID is not None:
            assert subhaloID == 7
            return {'SubhaloVmax': 180., 'SubhaloGrNr': 42}
        assert haloID == 42
        return {'Group_M_Crit200': 80., 'Group_R_Crit200': radius}

    monkeypatch.setattr(_snapshot.groupcat, 'loadSingle', load_single)
    monkeypatch.setattr(_snapshot.groupcat, 'loadHeader', lambda *args: {'Time': .25})
    path = tmp_path / 'velocities.h5'
    with h5py.File(path, 'w') as h5:
        _snapshot._write_catalog_velocities(h5.require_group('21/7'), 'mock', 21, 7)
    with h5py.File(path, 'r+') as h5:
        grp = h5['21/7']
        assert grp['vmax'][()] == 180.
        if radius:
            mass_msun = 80e10 / .6774
            radius_pkpc = .25 * radius / .6774
            assert grp['v200c'][()] == pytest.approx(np.sqrt(4.30094e-6 * mass_msun / radius_pkpc))
        else:
            assert np.isnan(grp['v200c'][()])
        _storage._clear_snapshot_payload(grp)
        assert 'vmax' not in grp and 'v200c' not in grp


@pytest.mark.parametrize('use_legacy_cache', [False, True])
def test_traceback_writes_existing_schema(monkeypatch, tmp_path, use_legacy_cache):
    path = tmp_path / 'catalog.h5'
    buckets = ([[] for _ in range(100)], [[] for _ in range(100)])
    buckets[0][21].append(np.uint64(2**63 + 1))
    buckets[1][99].append(np.uint64(2**63 + 2))
    options = {}
    if use_legacy_cache:
        (tmp_path / '7_stellar_assembly.pkl').write_bytes(
            pickle.dumps(dict(iord_in=buckets[0], iord_ex=buckets[1])))
        options['stellar_assembly_dir'] = tmp_path

    def assembly(base, sid):
        assert not use_legacy_cache
        return buckets

    def store(h5, snap, sid, base, **options):
        assert options['iord_in'] == buckets[0] and options['iord_ex'] == buckets[1]
        assert np.asarray(options['iord_in'][21]).dtype == np.dtype('uint64')
        grp = h5.require_group(f'{snap}/{sid}')
        grp.attrs.update(_method='trace', _stellar_mass=5.0, _n_particles=2)
        structure = {'star': {'mass': 5.0}}
        _storage.write_snapshot_data(grp, structure)
        grp.create_group('sfh')
        _storage._commit_snapshot(h5, snap, sid, grp, structure)
        return grp, True, 0

    monkeypatch.setattr(catalog, 'compute_stellar_assembly', assembly)
    monkeypatch.setattr(catalog, 'load_sorted_tree', lambda *a: [(99, 7)])
    monkeypatch.setattr(catalog, 'compute_and_store', store)
    header_calls = []

    def header(base, snap):
        assert base == 'mock'
        header_calls.append(snap)
        return {'Time': snap / 99, 'Omega0': 1., 'OmegaLambda': 0., 'HubbleParam': .7}

    monkeypatch.setattr(catalog.il.groupcat, 'loadHeader', header)
    assert catalog.build_catalog('mock', path, z0_targets=[7, 7],
                                 **options) == (0, 0, 0)

    def unexpected_assembly(*args):
        pytest.fail('A completed trace must not need stellar assembly')

    monkeypatch.setattr(catalog, 'read_in_ex_situ', unexpected_assembly)
    monkeypatch.setattr(catalog, 'compute_stellar_assembly', unexpected_assembly)
    monkeypatch.setattr(catalog, 'load_sorted_tree',
                        lambda *args: pytest.fail('A completed trace must not load its tree'))
    assert catalog.run_traceback('mock', 7, path, **options)
    with h5py.File(path) as h5:
        assert h5['catalog'].dtype == _storage.CATALOG_DTYPE
        assert set(h5) == {'99', 'catalog', 'time_14'}
        assert h5['catalog'][0]['traceback_complete']
        assert h5['99/7'].attrs['_traceback_complete']
        assert h5['99/7/star/mass'][()] == 5
        expected = (2 / 3) * 9.77792 / .7 * (np.array(catalog.SNAPSHOTS) / 99)**1.5
        np.testing.assert_allclose(h5['time_14'][:], expected, rtol=2e-5)
        assert header_calls == list(catalog.SNAPSHOTS)
        assert h5['99/7/evolution/star/AM'].shape == (14, 3)


def test_main_branch_includes_snapshots_13_and_17(monkeypatch):
    monkeypatch.setattr(catalog.il.sublink, 'loadTree', lambda *a, **kw: {
        'SnapNum': [99, 21, 17, 13, 12], 'SubfindID': [7, 8, 9, 10, 11],
    })
    assert catalog.load_sorted_tree('mock', 7) == [(13, 10), (17, 9), (21, 8), (99, 7)]


def test_twelve_snapshot_catalog_is_not_modified(tmp_path):
    path = tmp_path / 'old_grid.h5'
    with h5py.File(path, 'w') as h5:
        h5.create_dataset('catalog', shape=(0,), maxshape=(None,), dtype=_storage.CATALOG_DTYPE)
        h5['time_12'] = np.arange(12)
    with pytest.raises(ValueError, match='use a new output path'):
        catalog.batch_compute('mock', [(13, 7)], path)
    with h5py.File(path, 'r') as h5:
        assert set(h5) == {'catalog', 'time_12'}
        assert len(h5['catalog']) == 0
        np.testing.assert_array_equal(h5['time_12'][:], np.arange(12))


def test_backfills_formed_mass_fractions_without_changing_snapshot_mass(tmp_path):
    from types import SimpleNamespace

    from kinematic_decompose.analysis.catalog import _evolution as evolution

    def stars(ids, ages, masses):
        return dict(iord=np.array(ids), tform=np.array(ages), GFM_InitialMass=np.array(masses))

    galaxy = SimpleNamespace(
        star=stars([1, 2, 3, 4, 5], [.4, .8, 1.2, .3, .6], [2., 6., 5., 20., 2.]),
        colddisk=stars([1, 3], [.4, 1.2], [2., 5.]),
        warmdisk=stars([5], [.6], [2.]),
        bulge=stars([2, 4], [.8, .3], [6., 20.]),
    )
    structures = ['star', 'bulge', 'halo', 'colddisk', 'warmdisk']
    galaxy.halo = stars([], [], [])
    evo = evolution.init_evolution_arrays(structures, 5)
    evo['colddisk']['mass'][4] = 3.
    accum = evolution.init_accumulators()
    accum['pending_formed_mass_backfill'].extend([13, 17])
    ages = {13: .6, 17: 1.}
    slots = {13: 1, 17: 2}
    iord_in = [[] for _ in range(26)]
    iord_in[13] = [1, 5]
    iord_in[17] = [2]
    iord_in[25] = [3]
    evolution._backfill_formed_mass_fractions(evo, galaxy, accum, structures, 25,
                                              iord_in, slots, ages.__getitem__)
    assert not accum['pending_formed_mass_backfill']
    # A subsequent full frame must not replace the first available labels.
    evolution._backfill_formed_mass_fractions(evo, galaxy, accum, structures, 33,
                                              iord_in, slots, ages.__getitem__)
    with h5py.File(tmp_path / 'history.h5', 'w') as h5:
        _storage.write_evolution_data(h5, evo, structures)
        np.testing.assert_allclose(h5['colddisk/formed_mass_fraction_backfill'][:],
                                   [np.nan, .5, .2, np.nan, np.nan])
        np.testing.assert_allclose(h5['warmdisk/formed_mass_fraction_backfill'][1:3], [.5, .2])
        np.testing.assert_allclose(h5['bulge/formed_mass_fraction_backfill'][1:3], [0., .6])
        np.testing.assert_array_equal(h5['star/formed_mass_fraction_source_snap'][:],
                                      [-1, 25, 25, -1, -1])
        np.testing.assert_allclose(h5['colddisk/mass'][:], [np.nan] * 4 + [3.])


def test_direct_assembly_failure_does_not_write_catalog_payload(monkeypatch, tmp_path):
    def fail(*args):
        raise OSError('assembly unavailable')

    monkeypatch.setattr(catalog, 'compute_stellar_assembly', fail)
    monkeypatch.setattr(catalog, 'load_sorted_tree', lambda *args: [(99, 7)])
    path = tmp_path / 'catalog.h5'
    with pytest.raises(OSError, match='assembly unavailable'):
        catalog.run_traceback('mock', 7, path)
    with h5py.File(path, 'r') as h5:
        assert not list(h5)


@pytest.mark.parametrize('failure_stage', ['assembly', 'tree', 'snapshot'])
def test_batch_trace_failure_is_recorded_and_next_target_runs(monkeypatch, tmp_path,
                                                               failure_stage):
    path = tmp_path / 'catalog.h5'
    calls = []
    failing = True

    def assembly(base, sid):
        if failing and sid == 7 and failure_stage == 'assembly':
            raise FileNotFoundError('missing cache')
        return [], []

    def tree(base, sid):
        if failing and sid == 7 and failure_stage == 'tree':
            return []
        return [(21, sid + 100), (25, 207), (99, sid)] if sid == 7 else [(21, sid + 100), (99, sid)]

    def store(h5, snap, sid, base, **kw):
        calls.append((snap, sid))
        if failing and sid == 207 and failure_stage == 'snapshot':
            raise ValueError('bad particle data')
        grp = h5.require_group(f'{snap}/{sid}')
        grp.attrs.update(_method='trace', _stellar_mass=5., _n_particles=2)
        structure = {'star': {'mass': 5.}}
        _storage.write_snapshot_data(grp, structure)
        grp.require_group('sfh')
        _storage._commit_snapshot(h5, snap, sid, grp, structure)
        return grp, True, 0

    monkeypatch.setattr(catalog, '_snapshot_age_lookup', lambda _: float)
    monkeypatch.setattr(catalog, 'compute_stellar_assembly', assembly)
    monkeypatch.setattr(catalog, 'load_sorted_tree', tree)
    monkeypatch.setattr(catalog, 'compute_and_store', store)
    assert catalog.build_catalog('mock', path, z0_targets=[7, 8],
                                 snapshot_targets=[(33, 9)]) == (1, 0, 0)
    assert (99, 7) not in calls and calls[-3:] == [(21, 108), (99, 8), (33, 9)]
    with h5py.File(path, 'r') as h5:
        bad = h5['99/7'].attrs
        assert not bad['_traceback_complete']
        assert bad['_traceback_failed_snap'] == (25 if failure_stage == 'snapshot' else -1)
        assert bad['_traceback_failed_subfind_id'] == (207 if failure_stage == 'snapshot' else -1)
        assert str(bad['_traceback_error']).startswith(failure_stage + ':')
        if failure_stage == 'snapshot':
            assert h5['21/107'].attrs['_complete']
        assert h5['99/8'].attrs['_traceback_complete']
        assert h5['33/9'].attrs['_complete']

    failing = False
    assert catalog.build_catalog('mock', path, z0_targets=[7]) == (0, 0, 0)
    with h5py.File(path, 'r') as h5:
        assert h5['99/7'].attrs['_traceback_complete']
        assert '_traceback_error' not in h5['99/7'].attrs


def test_batch_trace_does_not_swallow_output_error(monkeypatch, tmp_path):
    path = tmp_path / 'catalog.h5'
    monkeypatch.setattr(catalog, 'compute_stellar_assembly', lambda *args: ([], []))
    monkeypatch.setattr(catalog, 'load_sorted_tree', lambda base, sid: [(99, sid)])

    def fail(*args, **kwargs):
        raise OSError('write failed')

    monkeypatch.setattr(catalog, 'compute_and_store', fail)
    with pytest.raises(OSError, match='write failed'):
        catalog.build_catalog('mock', path, z0_targets=[7, 8])
    with h5py.File(path, 'r') as h5:
        assert not h5['99/7'].attrs['_traceback_complete']
        assert '99/8' not in h5


def test_batch_routes_full_and_trace(monkeypatch, tmp_path):
    calls = []

    def load_single(base, snap, *, subhaloID):
        assert base == 'mock'
        calls.append((snap, subhaloID))
        return {'SubhaloLenType': [2000, 3000, 0, 0, 1000 if subhaloID == 7 else 999, 0]}

    def unexpected_snapshot(*args, **kwargs):
        pytest.fail('Routing must not load snapshot particles')

    def branch(name):
        def process(*args, **kwargs):
            calls.append(name)
        return process

    monkeypatch.setattr(_snapshot.groupcat, 'loadSingle', load_single)
    monkeypatch.setattr(_snapshot, 'Snapshot', unexpected_snapshot)
    monkeypatch.setattr(_snapshot, '_full_decompose', branch('full'))
    monkeypatch.setattr(_snapshot, '_trace_sfh', branch('trace'))
    assert catalog.batch_compute('mock', [(13, 7), (17, 8), (12, 7)],
                                 tmp_path / 'batch.h5') == (2, 0, 0)
    assert calls == [(13, 7), 'full', (17, 8), 'trace']


def test_chunked_catalog_write(tmp_path):
    values = np.arange(1200000, dtype=np.float64).reshape(-1, 2)[::-1]
    with h5py.File(tmp_path / 'blocks.h5', 'w') as f:
        for data in (values, values[::-1], values[:0], np.int32(5)):
            _storage._write_dataset(f, 'x', data)
            expected = _storage.normalize_array(data)
            assert f['x'].dtype == expected.dtype
            np.testing.assert_array_equal(f['x'][()], expected)


def test_aperture_properties_match_individual_properties(monkeypatch):
    import pynbody
    from pynbody.array import SimArray
    from kinematic_decompose.PyTNG import extension

    rng = np.random.default_rng(13)
    sim = pynbody.new(star=128, dm=20)
    sim['pos'] = SimArray(rng.normal(size=(len(sim), 3)), 'kpc')
    sim['vel'] = SimArray(rng.normal(size=(len(sim), 3)), 'km s^-1')
    sim['mass'] = SimArray(rng.uniform(.1, 2., len(sim)), 'Msol')
    obj = sim.star[np.arange(0, 128, 2)]
    calls = []
    original = extension._mass_percentile

    def counted(obj, field, *args, **kwargs):
        calls.append(field)
        return original(obj, field, *args, **kwargs)

    monkeypatch.setattr(extension, '_mass_percentile', counted)
    actual = _decomposition._aperture_properties(obj)
    assert calls == ['r', 'R']
    for key, value in actual.items():
        expected = getattr(obj, key)
        np.testing.assert_array_equal(np.asarray(value), np.asarray(expected))
        assert getattr(value, 'units', None) == getattr(expected, 'units', None), key


def test_grouped_medians_share_four_sorts_and_match_component_properties(monkeypatch):
    import pynbody
    from pynbody.array import SimArray

    rng = np.random.default_rng(177)
    sim = pynbody.new(star=256)
    sim['pos'] = SimArray(rng.normal(size=(len(sim), 3)), 'kpc')
    sim['mass'] = SimArray(rng.uniform(.1, 2., len(sim)), 'Msol')
    sim['tform'] = SimArray(rng.integers(1, 10, len(sim)).astype(float), 'Gyr')
    sim['label'] = rng.choice([-1, 0, 1, 2, 3, 7], len(sim))
    expected = {name: {field: getattr(getattr(sim, name), field)
                       for field in ('r50', 'R50', 'z50', 't50')}
                for name in ('star', 'disk', 'spheroid', 'bulge', 'halo', 'colddisk', 'warmdisk')}
    calls = []
    argsort = np.argsort

    def counted(values):
        calls.append(len(values))
        return argsort(values)

    monkeypatch.setattr(np, 'argsort', counted)
    actual = _decomposition._grouped_medians(sim.star)
    assert calls == [len(sim)] * 4
    assert actual['counter_rotating_disk'] == {}
    for name, fields in expected.items():
        for field, value in fields.items():
            assert actual[name][field] == value
            assert actual[name][field].units == value.units


@pytest.mark.parametrize('wide_mass_range', [False, True])
def test_float32_medians_match_full_sort(wide_mass_range):
    import pynbody
    from pynbody.array import SimArray

    rng = np.random.default_rng(52)
    sim = pynbody.new(star=4096)
    pos = rng.normal(size=(len(sim), 3))
    pos[0] *= 1e6
    sim['pos'] = SimArray(pos, 'kpc')
    mass = rng.uniform(.5, 2., len(sim)).astype(np.float32)
    if wide_mass_range:
        mass[0] = 1.e-20
    sim['mass'] = SimArray(mass, 'Msol')
    sim['tform'] = SimArray(rng.integers(0, 5, len(sim)).astype(float), 'Gyr')
    sim['label'] = rng.integers(-1, 5, len(sim))
    actual = _decomposition._grouped_medians(sim.star)
    for name, fields in actual.items():
        obj = getattr(sim, name)
        for key in ('r50', 'R50', 'z50', 't50'):
            expected = getattr(obj, key)
            assert fields[key] == expected
            assert fields[key].units == expected.units


def test_stellar_fields_match_indexed_subsnap():
    import pynbody
    from pynbody.array import SimArray

    rng = np.random.default_rng(221)
    sim = pynbody.new(star=512, dm=20)
    sim['pos'] = SimArray(rng.normal(size=(len(sim), 3)), 'kpc')
    sim['vel'] = SimArray(rng.normal(size=(len(sim), 3)), 'km s^-1')
    sim['mass'] = SimArray(rng.uniform(.1, 2., len(sim)), 'Msol')
    sim.s['label'] = rng.integers(-1, 5, len(sim.s))
    for name in (*_decomposition._SHAPE_LABELS, 'disk', 'spheroid'):
        index = _decomposition._component_index(np.asarray(sim.s['label']), name)
        fields = _decomposition._StellarFields(sim.s, index)
        obj = getattr(sim, name)
        for key in ('mass', 'krot', 'beta', 'AM', 'Mass_frac'):
            value, expected = getattr(fields, key), getattr(obj, key)
            np.testing.assert_array_equal(value, expected)
            assert getattr(value, 'units', None) == getattr(expected, 'units', None)
