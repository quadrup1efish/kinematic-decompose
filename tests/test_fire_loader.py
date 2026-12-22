"""FIRE adapter contract and a real GizmoAnalysis multi-file read."""
from types import SimpleNamespace

import numpy as np
import pynbody
import pytest
from pynbody import units

from kinematic_decompose.fire import _to_pynbody, load_galaxy, resolve_softening


def test_softening_uses_run_and_snapshot_metadata(tmp_path):
    run = tmp_path / 'm12i_res7100'
    run.mkdir()
    props = resolve_softening(run, 600, scale_factor=1.)
    assert props['eps'].in_units('pc') == pytest.approx(4.)
    assert props['fire_softening_plummer']['dm'].in_units('pc') == pytest.approx(40.)
    assert resolve_softening(run, 50, scale_factor=.25) == {}
    assert resolve_softening(tmp_path, 600, scale_factor=1.) == {}
    (run / 'softening.json').write_text(
        '{"plummer_equivalent_pkpc": {"600": {"star": 0.005}}}')
    assert resolve_softening(run, 600, scale_factor=1.)['eps'].in_units('pc') == pytest.approx(5.)


class ParticleCatalog(dict):
    host: dict
    info: dict
    snapshot: dict


def test_catalog_conversion_preserves_particle_data():
    species = {
        'position': np.array([[19, 5, 5], [1, 5, 5], [2, 5, 5], [8, 5, 5.]]),
        'velocity': np.array([[11., 22, 33]] * 4),
        'mass': np.array([1., 9., 3., 7.]),
        'id': np.arange(4, dtype=np.uint64) + np.uint64(2**55),
    }
    part = ParticleCatalog(star=species, dark=species, dark2=species)
    part.host = {'position': [[0, 5, 5]], 'velocity': [[1, 2, 3]]}
    part.info = {'cosmological': True, 'box.length': 20, 'hubble': 0.7,
                 'omega_matter': 0.3, 'omega_lambda': 0.7}
    part.snapshot = {'scalefactor': 0.5, 'redshift': 1, 'index': 50}

    with pytest.warns(RuntimeWarning, match='3 low-resolution'):
        snap = _to_pynbody(part, 1, 0)
    assert isinstance(snap, pynbody.snapshot.SimSnap)
    assert len(snap.g) == 0
    assert snap.properties['a'] == 0.5
    assert snap.properties['boxsize'].in_units('kpc') == 10
    assert snap.properties['fire_lowres_dm_count'] == 3
    assert snap.properties['fire_lowres_dm_mass'].in_units('Msol') == 13
    assert 'mDM' not in snap.properties and 'eps' not in snap.properties
    assert len(snap[pynbody.filt.Sphere('0.75 kpc')]) == 4
    for fam in (snap.s, snap.dm):
        assert fam['pos'].units == units.kpc
        assert fam['vel'].units == units.km / units.s
        assert fam['mass'].units == units.Msol
        np.testing.assert_array_equal(fam['pos'], [[-.5, 0, 0], [.5, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(fam['vel'], [[10, 20, 30]] * 3)
        np.testing.assert_array_equal(fam['mass'], [1, 9, 3])
        assert fam['iord'].dtype == np.uint64
        np.testing.assert_array_equal(fam['iord'], species['id'][:3])
    np.testing.assert_array_equal(species['position'][:, 0], [19, 1, 2, 8])
    np.testing.assert_array_equal(species['velocity'], [[11, 22, 33]] * 4)
    with pytest.raises(ValueError, match='host_index=1'):
        _to_pynbody(part, 1, 1)
    with pytest.raises(ValueError, match='no stellar particles'):
        _to_pynbody(part, 0.1, 0)


@pytest.mark.parametrize('radius', [0, -1, np.inf, np.nan])
def test_invalid_radius_rejected_before_reading(tmp_path, radius):
    with pytest.raises(ValueError, match='radius_kpc'):
        load_galaxy(tmp_path, 50, radius_kpc=radius)


def test_missing_host_is_not_silently_guessed():
    part = SimpleNamespace(info={'cosmological': True}, host={})
    with pytest.raises(ValueError, match='host_index=0'):
        _to_pynbody(part, 10, 0)


def test_real_reader_at_nonzero_redshift(tmp_path):
    pytest.importorskip('gizmo_analysis')
    h5py = pytest.importorskip('h5py')
    directory = tmp_path / 'output' / 'snapdir_050'
    directory.mkdir(parents=True)
    rng = np.random.default_rng(42)
    # A symmetric stellar core and an exterior particle in each shard.
    core = rng.uniform(-0.1, 0.1, size=(128, 3))
    for i in range(2):
        with h5py.File(directory / f'snapshot_050.{i}.hdf5', 'w') as file:
            header = file.create_group('Header')
            header.attrs.update(dict(
                Time=.25, Redshift=3., HubbleParam=.625, Omega0=.3, OmegaLambda=.7,
                BoxSize=200., NumFilesPerSnapshot=2,
                NumPart_ThisFile=[129, 129, 0, 0, 129, 0],
                NumPart_Total=[258, 258, 0, 0, 258, 0],
                MassTable=np.zeros(6), Flag_Metals=0,
            ))
            for pt in (0, 1, 4):
                group = file.create_group(f'PartType{pt}')
                delta = np.vstack(((-1)**i * core, [[50., 0., 0.]]))
                group['Coordinates'] = 100 + delta
                group['Velocities'] = np.broadcast_to([20., 40., 60.], (129, 3)).copy()
                group['Masses'] = np.full(129, 1e-6)
                group['ParticleIDs'] = np.arange(129) + 1000 * pt + 129 * i
    snap = load_galaxy(tmp_path, 50, radius_kpc=1)
    assert snap.properties['z'] == 3
    assert all(len(fam) == 256 for fam in (snap.s, snap.g, snap.dm))
    for fam in (snap.s, snap.g, snap.dm):
        np.testing.assert_allclose(fam['pos'] - fam['pos'].mean(axis=0),
                                   0.4 * np.vstack((core, -core)), atol=1e-10)
        np.testing.assert_allclose(fam['vel'], 0, atol=1e-10)
        np.testing.assert_allclose(fam['mass'], 1.6e4)
    np.testing.assert_allclose(snap.properties['fire_host_velocity'], [10, 20, 30])
    np.testing.assert_array_equal(snap.s['iord'], np.r_[4000:4128, 4129:4257])
