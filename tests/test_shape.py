import numpy as np
import pynbody
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from kinematic_decompose.PyTNG.extension import _get_shape, _shape
from kinematic_decompose.analysis.catalog._decomposition import _grouped_global_shapes


def test_shape_solves_indexed_particles_once(monkeypatch):
    rng = np.random.default_rng(42)
    root = pynbody.new(star=512)
    root['pos'] = rng.normal(size=(512, 3)) * [3, 2, 1]
    root['mass'] = rng.uniform(0.5, 2, 512)
    stars = root.star[np.arange(0, 512, 2)]
    pos, mass = np.asarray(stars['pos']), np.asarray(stars['mass'])
    eigenvalues = np.linalg.eigvalsh(pos.T @ (pos * mass[:, None]))[::-1]
    expected = np.sqrt(eigenvalues / np.cbrt(eigenvalues.prod()))
    calls = []

    def count_solver(solver):
        def wrapped(tensor):
            calls.append(tensor.shape)
            return solver(tensor)
        return wrapped

    for name in ('eigh', 'eigvalsh'):
        monkeypatch.setattr(np.linalg, name, count_solver(getattr(np.linalg, name)))
    assert_allclose(stars.shape, expected, rtol=1e-6)
    assert calls == [(3, 3)]


def test_shape_preserves_near_sphere_snap_to_unity():
    assert_array_equal(_shape({'pos': np.diag([1.002, 1.001, 1.0]),
                               'mass': np.ones(3)}), np.ones(3))


def test_shape_preserves_nan_for_empty_and_exactly_planar_inputs():
    for pos in (np.empty((0, 3)), np.diag([3.0, 2.0, 0.0])):
        with np.errstate(all='raise'):
            assert np.isnan(_shape({'pos': pos, 'mass': np.ones(len(pos))})).all()


def test_shape_ignores_nonfinite_position_rows_as_before():
    pos = np.vstack((np.diag([3.0, 2.0, 1.0]), [np.inf, 0, 0]))
    assert_allclose(_shape({'pos': pos, 'mass': np.ones(4)}),
                    np.array([3, 2, 1]) / np.cbrt(6))


def test_reduced_shape_of_rotated_ellipsoid_ignores_particle_radii():
    directions = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1)
                           for c in (-1, 1)])
    rotation = np.linalg.qr(np.random.default_rng(42).normal(size=(3, 3)))[0]
    axes = np.array([3., 2., 1.])
    pos = (directions * axes) @ rotation
    pos *= np.arange(1, 9)[:, None]
    stars = pynbody.new(star=9).star
    stars['pos'] = np.vstack([pos, np.zeros(3)])
    stars['mass'] = 1
    get_shape = getattr(stars, 'get_shape')
    assert_allclose(get_shape('reduced'), axes / np.cbrt(6), rtol=2e-6)
    assert_array_equal(get_shape('global'), stars.shape)
    assert not np.allclose(stars.shape, get_shape('reduced'))
    assert np.isnan(get_shape('reduced', max_iter=1)).all()
    with pytest.raises(ValueError, match='method'):
        get_shape('other')


def test_reduced_shape_is_undefined_for_a_planar_sample():
    data = {'pos': np.array([[1., 0, 0], [0, 1, 0], [1, 1, 0]]),
            'mass': np.ones(3)}
    assert np.isnan(_get_shape(data, 'reduced')).all()


def test_grouped_catalog_shapes_match_pynbody_component_filters():
    rng = np.random.default_rng(117)
    sim = pynbody.new(star=256)
    sim['label'] = rng.choice([-1, 0, 1, 2, 3, 7], len(sim))
    sim['pos'] = rng.normal(size=(len(sim), 3)) * [3, 2, 1]
    sim['mass'] = rng.uniform(0.5, 2, len(sim))
    result = _grouped_global_shapes(sim.star)
    assert result is not None
    assert len(result) == 8
    for name, axes in result.items():
        assert_allclose(axes, getattr(sim, name).shape, rtol=1e-6, equal_nan=True)
    assert np.isnan(result['counter_rotating_disk']).all()
    sim['pos'][0, 0] = np.inf
    assert _grouped_global_shapes(sim.star) is None
