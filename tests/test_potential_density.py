"""Density API, Poisson consistency, serialization and unit regressions."""
import os
import subprocess
import sys
import warnings

import numpy as np
import pytest

from kinematic_decompose import potential as backend
from kinematic_decompose.potential import Potential


@pytest.fixture(autouse=True)
def reset_backend():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        backend.setUnits()
        backend.set_num_threads(1)
        yield
        backend.setUnits()
        backend.set_num_threads(1)


@pytest.fixture
def model():
    rng = np.random.default_rng(671)
    return backend.Potential(
        particles=(rng.normal(size=(128, 3)), rng.uniform(0.5, 1.5, 128)),
        softening=0.4, symmetry="a", lmax=4, mmax=0,
        rmin=0.02, rmax=20, gridSizeR=60,
    )


def test_density_input_shapes(model):
    point = [0.4, -0.3, 0.7]
    scalar = model.density(point)
    assert isinstance(scalar, float)
    assert np.isfinite(scalar)
    assert scalar == model.density([point])[0]
    assert model.density(np.empty((0, 3))).shape == (0,)
    points = np.arange(30, dtype=np.float32).reshape(5, 6)[:, ::2] / 10
    np.testing.assert_array_equal(model.density(points), model.density(points.copy()))
    np.testing.assert_array_equal(model.density(points.tolist()), model.density(points))


@pytest.mark.parametrize("points", [0.0, [], [1, 2], [1, 2, 3, 4], [[1, 2]], np.zeros((2, 3, 1))])
def test_density_rejects_invalid_shapes(model, points):
    with pytest.raises(ValueError, match="coordinates must have shape"):
        model.density(points)


def test_density_composite_and_roundtrip(model, tmp_path):
    points = np.array([[0, 0, 0], [0, 0, 1], [0.3, 0.4, 0.5], [40, -20, 5]])
    density = model.density(points)
    # Preserve upstream's exact-origin extrapolation semantics (which may
    # produce NaN); do not silently clip or replace the numerical result.
    assert np.isfinite(density[1:]).all()
    composite = backend.Potential(model, model)
    np.testing.assert_array_equal(composite.density(points), 2 * density)
    for label, pot in [("single", model), ("composite", composite)]:
        path = tmp_path / (label + ".ini")
        pot.export(path)
        np.testing.assert_allclose(backend.Potential(path).density(points), pot.density(points),
                                   rtol=2e-8, atol=1e-12)


def test_density_poisson_equation(model):
    points = np.array([[0.4, 0.3, 0.7], [1.3, -0.5, 0.8], [2, 1, -0.3]])
    step = 1e-5
    divergence = np.zeros(len(points))
    for axis in range(3):
        offset = np.eye(3)[axis] * step
        divergence += (model.force(points + offset)[:, axis]
                       - model.force(points - offset)[:, axis]) / (2 * step)
    np.testing.assert_allclose(model.density(points), -divergence / (4 * np.pi * backend.G),
                               rtol=2e-6, atol=1e-9)


def test_density_unit_scaling(model):
    points = np.array([[0.4, 0.3, 0.7], [1.3, -0.5, 0.8]])
    # Keep the same physical native potential and locations, changing only
    # external units. Changing units after construction is deliberate here.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        backend.setUnits(length=2.5, mass=3e9, velocity=170)
    # Independently verify scaling via Poisson's equation in external units;
    # this does not rely on a separately fitted particle density.
    step = 1e-5
    divergence = np.zeros(len(points))
    for axis in range(3):
        offset = np.eye(3)[axis] * step
        divergence += (model.force(points + offset)[:, axis]
                       - model.force(points - offset)[:, axis]) / (2 * step)
    actual = model.density(points)
    np.testing.assert_allclose(actual, -divergence / (4 * np.pi * backend.G), rtol=2e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        backend.setUnits(length=2.5, mass=21e9, velocity=170)
    np.testing.assert_allclose(model.density(points), actual / 7, rtol=2e-15)


def test_native_threads_default_to_one_in_fresh_process():
    # Bypass the autouse reset fixture and check the native startup default.
    subprocess.run(
        [sys.executable, "-c",
         "from kinematic_decompose import potential as p; assert p.get_num_threads() == 1"],
        env=dict(os.environ, OMP_NUM_THREADS="8", PYTHONPATH=os.pathsep.join(sys.path)),
        check=True,
    )


def test_particle_harmonics_thread_determinism():
    rng = np.random.default_rng(214)
    particles = rng.normal(size=(24579, 3)), rng.uniform(.5, 1.5, 24579)
    points = rng.normal(size=(16385, 3))
    def solve():
        model = backend.Potential(particles=particles, symmetry="n", lmax=4, mmax=4,
                                  softening=.1, gridSizeR=30, rmin=.02, rmax=20.)
        return np.column_stack((model.potential(points), model.force(points), model.density(points)))

    serial = solve()
    for threads in (2, 4):
        backend.set_num_threads(threads)
        assert backend.get_num_threads() == threads
        np.testing.assert_array_equal(solve(), serial)
    backend.set_num_threads()
    assert backend.get_num_threads() == 1
    np.testing.assert_array_equal(solve(), serial)


def test_density_thread_determinism(model):
    points = np.random.default_rng(82).normal(size=(8192, 3))
    serial = model.density(points)
    backend.set_num_threads(2)
    np.testing.assert_array_equal(model.density(points), serial)


@pytest.mark.parametrize("symmetry", ["n", "t"])
@pytest.mark.parametrize("z", [1.0, -1.0])
@pytest.mark.parametrize("softening", [None, 0.4])
def test_density_nonaxisymmetric_exact_axis_poisson(symmetry, z, softening, tmp_path):
    positions = np.array([[0.2, -0.1, 0.4], [1.2, 0.8, -0.5],
                          [-0.7, 0.3, 1.1], [0.05, 0.2, 0.15]])
    model = backend.Potential(particles=(positions, np.array([1.0, 2.0, 0.7, 0.2])),
                              softening=softening, symmetry=symmetry, lmax=4, mmax=4,
                              rmin=0.02, rmax=20, gridSizeR=60)
    point = np.array([[0.0, 0.0, z]])
    step = 1e-5
    divergence = sum(
        (model.force(point + np.eye(3)[axis] * step)[0, axis]
         - model.force(point - np.eye(3)[axis] * step)[0, axis]) / (2 * step)
        for axis in range(3)
    )
    np.testing.assert_allclose(model.density(point), -divergence / (4 * np.pi * backend.G),
                               rtol=1e-2, atol=1e-5)

    # The analytic axis limit must not depend on an arbitrary azimuth, or jump
    # inside the numerical axis branch. No shifted coordinate is used as truth.
    radius = abs(z) * np.cbrt(np.finfo(float).eps) / 2
    near_axis = np.array([[radius, 0, z], [-radius, 0, z],
                          [0, radius, z], [0, -radius, z]])
    np.testing.assert_allclose(model.density(near_axis), model.density(point)[0],
                               rtol=1e-12, atol=1e-12)
    # Round trips and composite dispatch must use the same repaired path.
    exported = tmp_path / "nonaxisymmetric.ini"
    model.export(exported)
    loaded = backend.Potential(exported)
    np.testing.assert_allclose(loaded.density(point), model.density(point),
                               rtol=2e-8, atol=1e-12)
    np.testing.assert_allclose(loaded.force(point), model.force(point),
                               rtol=2e-8, atol=1e-12)
    composite = backend.Potential(model, loaded)
    np.testing.assert_allclose(composite.force(point), 2 * model.force(point),
                               rtol=2e-8, atol=1e-12)
    np.testing.assert_allclose(composite.density(point), 2 * model.density(point),
                               rtol=2e-8, atol=1e-12)


@pytest.mark.parametrize("z", [1.0, -1.0, 40.0, -40.0])
def test_nonaxisymmetric_axis_force_matches_potential_gradient(z):
    positions = np.array([[0.2, -0.1, 0.4], [1.2, 0.8, -0.5],
                          [-0.7, 0.3, 1.1], [0.05, 0.2, 0.15]])
    model = backend.Potential(particles=(positions, np.array([1.0, 2.0, 0.7, 0.2])),
                              softening=0.4, symmetry="n", lmax=4, mmax=4,
                              rmin=0.02, rmax=20, gridSizeR=60)
    point = np.array([[0.0, 0.0, z]])
    step = abs(z) * 1e-6
    expected = np.array([
        -(model.potential(point + np.eye(3)[axis] * step)[0]
          - model.potential(point - np.eye(3)[axis] * step)[0]) / (2 * step)
        for axis in range(3)
    ])
    np.testing.assert_allclose(model.force(point)[0], expected, rtol=2e-5, atol=1e-8)


@pytest.mark.parametrize("symmetry", ["n", "t"])
@pytest.mark.parametrize("z", [1.0, -1.0])
@pytest.mark.parametrize("softening", [None, 0.4])
def test_near_axis_density_branch_boundary(symmetry, z, softening):
    positions = np.array([[0.2, -0.1, 0.4], [1.2, 0.8, -0.5],
                          [-0.7, 0.3, 1.1], [0.05, 0.2, 0.15]])
    model = backend.Potential(particles=(positions, np.array([1.0, 2.0, 0.7, 0.2])),
                              softening=softening, symmetry=symmetry, lmax=4, mmax=4,
                              rmin=0.02, rmax=20, gridSizeR=60)
    axis_density = model.density([0, 0, z])
    boundary = abs(z) * np.cbrt(np.finfo(float).eps)
    # Avoid an ambiguous equality at the floating-point threshold. Probe
    # both sides, along cardinal and diagonal azimuths on both polar axes.
    azimuths = np.arange(8) * np.pi / 4
    radial_factors = np.array([0.5, 1 - 1e-3, 1 + 1e-3, 2.0])
    radii = boundary * radial_factors[:, None]
    x, y = radii * np.cos(azimuths), radii * np.sin(azimuths)
    points = np.column_stack((x.ravel(), y.ravel(), np.full(x.size, z)))
    density = model.density(points).reshape(len(radial_factors), len(azimuths))
    assert np.isfinite(density).all()
    np.testing.assert_allclose(density[:2], axis_density, rtol=1e-12, atol=1e-12)
    # Normalize the allowed transition error by the Hessian scale rather
    # than density, which can vanish by physical cancellation. The bound
    # scales with the epsilon^(1/3) axis-limit truncation, not a density floor.
    step = abs(z) * 1e-5
    axis = np.array([[0.0, 0.0, z]])
    force_derivatives = np.array([
        (model.force(axis + np.eye(3)[j] * step)[0]
         - model.force(axis - np.eye(3)[j] * step)[0]) / (2 * step)
        for j in range(3)
    ])
    curvature_scale = np.max(np.abs(force_derivatives)) / (4 * np.pi * backend.G)
    transition_tolerance = 32 * np.cbrt(np.finfo(float).eps) * curvature_scale
    np.testing.assert_allclose(density[2:], axis_density, rtol=0, atol=transition_tolerance)
    np.testing.assert_allclose(density[2], density[1], rtol=0, atol=transition_tolerance)


# Fitted-source softened convolution.

def _build(pos, mass, softening, *, symmetry="a", lmax=4):
    return Potential(
        type="Multipole", particles=(pos, mass), softening=softening,
        symmetry=symmetry, lmax=lmax, mmax=lmax,
        gridSizeR=30, rmin=0.01, rmax=20.0,
    )


def test_sparse_source_keeps_original_particle_kernel():
    """A poorly sampled radial/harmonic fit must not alter sparse gas forces."""
    rng = np.random.default_rng(10)
    positions = rng.normal(size=(350, 3))
    masses = rng.uniform(0.5, 1.5, len(positions))
    queries = rng.normal(size=(25, 3))
    scalar = _build(positions, masses, 0.8)
    per_particle = _build(positions, masses, np.full(len(masses), 0.8))
    np.testing.assert_array_equal(scalar.potential(queries), per_particle.potential(queries))
    np.testing.assert_array_equal(scalar.force(queries), per_particle.force(queries))


def test_fitted_convolution_retains_mass_at_origin():
    """A central massive particle is added analytically, not dropped by log-r fitting."""
    rng = np.random.default_rng(16)
    positions = rng.normal(size=(1600, 3))
    masses = rng.uniform(0.5, 1.5, len(positions))
    center_mass = 10.0
    points = np.array([[0., 0., 0.], [0.1, 0., 0.], [0.5, 0., 0.], [3., 0., 0.]])
    other = _build(positions, masses, 0.8)
    combined = _build(np.vstack((positions, np.zeros((1, 3)))),
                      np.append(masses, center_mass), 0.8)
    central = _build(np.zeros((1, 3)), np.array([center_mass]), 0.8)
    np.testing.assert_allclose(combined.potential(points) - other.potential(points),
                               central.potential(points), rtol=2e-6, atol=1e-12)
    # Interpolation of the l=0 potential uses log scaling, so evaluation of
    # separately interpolated components is not exactly additive off-grid.
    np.testing.assert_allclose(combined.force(points) - other.force(points),
                               central.force(points), rtol=5e-5, atol=1e-12)


def test_uniform_support_array_does_not_select_fitted_convolution():
    """Representation is part of the numerical contract above the fit threshold."""
    rng = np.random.default_rng(1002)
    positions = rng.normal(size=(1600, 3)) * [1.7, 0.8, 0.5]
    masses = rng.uniform(0.5, 1.5, len(positions))
    queries = rng.normal(size=(40, 3))
    scalar = _build(positions, masses, 0.8)
    per_particle = _build(positions, masses, np.full(len(masses), 0.8))
    for method in ("potential", "force"):
        a = getattr(scalar, method)(queries)
        b = getattr(per_particle, method)(queries)
        assert np.isfinite(a).all() and np.isfinite(b).all()
        assert a.tobytes() != b.tobytes()


def test_fitted_source_threshold_counts_positive_noncentral_particles():
    """For this grid/order, 899 particles fall back; the 900th selects fitting."""
    rng = np.random.default_rng(1003)
    positions = rng.normal(size=(900, 3)) * [1.7, 0.8, 0.5]
    masses = np.ones(len(positions))
    queries = rng.normal(size=(40, 3))
    for last_mass, fitted in ((0.0, False), (1e-12, True)):
        masses[-1] = last_mass
        scalar = _build(positions, masses, 0.8)
        per_particle = _build(positions, masses, np.full(len(masses), 0.8))
        for method in ("potential", "force"):
            a = getattr(scalar, method)(queries)
            b = getattr(per_particle, method)(queries)
            assert np.isfinite(a).all() and np.isfinite(b).all()
            assert (a.tobytes() != b.tobytes()) == fitted

    # A massive central particle must not count toward the noncentral threshold.
    positions[-1] = 0.0
    masses[-1] = 1.0
    scalar = _build(positions, masses, 0.8)
    per_particle = _build(positions, masses, np.full(len(masses), 0.8))
    assert scalar.potential(queries).tobytes() == per_particle.potential(queries).tobytes()
    assert scalar.force(queries).tobytes() == per_particle.force(queries).tobytes()


# Compact-kernel radial moments and exterior multipole limits.

def test_narrow_softened_monopole_is_resolved_independently_of_radial_grid():
    """A compact kernel narrower than every radial cell must retain its mass."""
    particle_position = np.array([[0.3, 0.0, 0.0]])
    particle_mass = np.array([1.0])
    rmin, rmax = 0.01, 2.0

    for grid_size in (30, 60):
        radii = np.exp(np.linspace(np.log(rmin), np.log(rmax), grid_size))
        exterior = radii > 0.6
        query_points = np.column_stack((radii[exterior], np.zeros((exterior.sum(), 2))))
        expected = -backend.G / radii[exterior]

        for support in (3e-4, 3e-5):
            potential = Potential(
                type="Multipole",
                particles=(particle_position, particle_mass),
                softening=support,
                symmetry="s",
                lmax=0,
                mmax=0,
                gridSizeR=grid_size,
                rmin=rmin,
                rmax=rmax,
            )
            actual = np.asarray(potential.potential(query_points)).ravel()
            np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-12)


def test_high_order_origin_overlapping_kernel_matches_exterior_multipole_series():
    """Small-a/h angular moments must not blow up near the radial origin."""
    for particle_radius, support in ((1e-3, 0.8), (0.1, 0.8)):
        grid_size, rmin, rmax = 80, 1e-4, 20.0
        radii = np.exp(np.linspace(np.log(rmin), np.log(rmax), grid_size))
        radius = radii[70]
        potential = Potential(
            type="Multipole",
            particles=(np.array([[particle_radius, 0.0, 0.0]]), np.array([1.0])),
            softening=support,
            symmetry="n",
            lmax=8,
            mmax=8,
            gridSizeR=grid_size,
            rmin=rmin,
            rmax=rmax,
        )

        actual = float(np.asarray(potential.potential([[radius, 0.0, 0.0]])).ravel()[0])
        expected = -backend.G / radius * sum((particle_radius / radius) ** ell for ell in range(9))
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-12)


def test_softened_lmax2_exterior_field_matches_quadrupole_series():
    """The lmax=2 interpolation path must retain the full quadrupole field."""
    particle_radius, support, radius, angle = 1.0, 0.1, 5.0, 0.73
    potential = Potential(
        type="Multipole",
        particles=(np.array([[particle_radius, 0.0, 0.0]]), np.array([1.0])),
        softening=support,
        symmetry="n",
        lmax=2,
        mmax=2,
        gridSizeR=80,
        rmin=0.01,
        rmax=10.0,
    )
    point = np.array([[radius * np.cos(angle), radius * np.sin(angle), 0.0]])
    cosine = np.cos(angle)
    p2 = 0.5 * (3.0 * cosine**2 - 1.0)
    expected = -backend.G / radius * (
        1.0 + (particle_radius / radius) * cosine
        + (particle_radius / radius) ** 2 * p2
    )

    actual = float(np.asarray(potential.potential(point)).ravel()[0])

    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-12)


@pytest.mark.parametrize('kind', ['scalar', 'broadcast', 'strided', 'integer'])
def test_multipole_particle_buffers(kind):
    pos = np.random.default_rng(7).normal(size=(512, 6)).astype('f4')[::-1, ::2]
    mass = {'scalar': 2., 'broadcast': np.broadcast_to(np.float32(2), len(pos)),
            'strided': np.linspace(1, 3, len(pos), dtype='f4')[::-1],
            'integer': np.full(len(pos), 2, dtype='i4')}[kind]
    ref = _build(pos.astype(float), np.broadcast_to(mass, len(pos)).astype(float), .1)
    actual = _build(pos, mass, .1)
    for func in ('potential', 'force'):
        np.testing.assert_array_equal(getattr(actual, func)(pos[:8]), getattr(ref, func)(pos[:8]))


def test_fitted_disk_against_fp64_harmonic_cache():
    # Independent baseline captured before changing the angular cache to FP32.
    # 12000 > 10 * 30 nodes * 25 modes, so the fitted branch is active.
    pos = np.random.default_rng(73).standard_normal((12000, 3)).astype('f4')
    pos[:, 2] *= .2
    model = _build(pos, 1., .1, symmetry='n')
    q = np.array([[.2, .1, .03], [1., -.5, .2], [3., 1., -.1]])
    np.testing.assert_allclose(model.potential(q),
        [-13298.628820075, -9930.994480237, -4004.147144516], rtol=1e-6)
    np.testing.assert_allclose(model.force(q), [
        [-1425.60620333, -416.04229267, -760.99105590],
        [-3905.23804477, 1988.78339581, -2498.69590768],
        [-1332.15224129, -433.86995262, 64.95092822]], rtol=1e-6)


@pytest.mark.parametrize('count,central,variable_eps', [
    (30, False, False), (1024, False, False), (1024, True, False),
    (64, True, True),
])
def test_spherical_compact_source_matches_explicit_masses(count, central, variable_eps):
    rng = np.random.default_rng(19)
    pos = rng.normal(size=(count, 3)).astype('f4')
    if central:
        pos[0] = 0
    eps = np.linspace(.05, .1, count) if variable_eps else .1
    q = rng.normal(size=(64, 3))
    ref = _build(pos, np.full(count, .25), eps, symmetry='s', lmax=0)
    for mass in (.25, np.broadcast_to(.25, count)):
        model = _build(pos, mass, eps, symmetry='s', lmax=0)
        for method in ('potential', 'force', 'density'):
            np.testing.assert_array_equal(getattr(model, method)(q), getattr(ref, method)(q))


def test_blocked_stellar_harmonics_against_single_pass():
    # Exercise multiple 8192-particle blocks, including a partial last block.
    rng = np.random.default_rng(42)
    pos = rng.standard_normal((800000, 3), dtype=np.float32)
    pos[:, 2] *= .15
    masses = rng.uniform(.2, 2, len(pos)).astype('f4')
    model = Potential(type='Multipole', particles=(pos, masses), symmetry='n',
                      lmax=4, mmax=4, gridSizeR=40, softening=.05)
    # Baseline from the ungrouped mixed-precision build.
    actual = np.column_stack((model.potential(pos[:3]), model.force(pos[:3])))
    np.testing.assert_allclose(actual, [
        [-564153.845641, -23825.406716, 281136.027887, 80680.603778],
        [-832471.181345, -179976.386613, -113858.778578, -439083.328180],
        [-953873.180665, -58046.062913, -187437.286511, 230310.709507],
    ], rtol=1e-6)
