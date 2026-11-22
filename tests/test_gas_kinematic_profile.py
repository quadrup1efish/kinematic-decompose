import numpy as np
import pynbody
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from pynbody.array import SimArray

from kinematic_decompose.PyTNG.profile import RadialProfile


def make_gas(pos, vel, mass):
    gas = pynbody.new(gas=len(mass)).gas
    gas['pos'] = SimArray(pos, 'kpc')
    gas['vel'] = SimArray(vel, 'km s^-1')
    gas['mass'] = SimArray(mass, 'Msol')
    return gas


def test_weighted_residuals_and_bin_edges():
    gas = make_gas([[1, 0, 0], [0, 1, 0], [2, 0, 0], [3, 0, 0]],
                   [[0, 100, 0], [-104, 2, 6], [0, 100, 0], [0, 0, 0]],
                   [1., 3., 2., 8.])
    before = gas['vel'].copy()
    p = RadialProfile(gas, [0, 2, 3, 3.5, 4])
    assert_array_equal(p['count'], [2, 1, 1, 0])
    assert_allclose(p['mass'], [4, 2, 8, 0])
    assert_allclose(p['mean_v_phi'][:2], [103, 100])
    assert_allclose([p[k][0] for k in ('sigma_R', 'sigma_phi', 'sigma_z')],
                    np.sqrt([0.75, 3, 6.75]))
    assert_allclose(p['v_turb_3d'][0], np.sqrt(10.5))
    assert_allclose(p['e_turb'][0], 5.25)
    assert np.isnan(p['v_turb_3d'][1:]).all()
    assert_array_equal(gas['vel'], before)


def test_circular_rotation_in_one_ring():
    gas = make_gas([[1, 0, 0], [0, 1, 0], [-1, 0, 0]],
                   [[0, 100, 0], [-100, 0, 0], [0, -100, 0]], [1., 3., 2.])
    p = RadialProfile(gas, SimArray([0, 2000], 'pc'))
    assert_allclose(p['mean_v_phi'], [100])
    assert_allclose(p['v_turb_3d'], [0])
    assert_allclose(p['rbins'], [1])


def test_disk_layer_masks_velocity_outlier():
    z = np.r_[np.linspace(1.8, 2.2, 101), 6.0]
    pos = np.column_stack((np.ones(len(z)), np.zeros(len(z)), z))
    vel = np.zeros_like(pos)
    vel[-1, 2] = 1000
    gas = make_gas(pos, vel, np.ones(len(z)))
    p = RadialProfile(gas, [0, 2, 4]).exclude_axis().disk_layer()
    assert 1 < p['count'][0] < len(z)
    assert abs(p['z_mid'][0] - 2) < 0.01
    assert p['H'][0] > 0
    assert p['v_turb_3d'][0] == 0
    assert p['count'][1] == 0


def test_sound_speed_mass_weighting_and_vertical_quadrature():
    gas = make_gas([[1, 0, 0], [0, 1, 0]],
                   [[0, 0, 0], [0, 0, 4]], [1., 3.])
    gas['u'] = SimArray([9e6, 36e6], 'm^2 s^-2')
    p = RadialProfile(gas, [0, 2, 4])
    assert_allclose(p['sound_speed_rms'], [np.sqrt(32.5), np.nan])
    assert_allclose(p['sigma_z_total'], [np.sqrt(35.5), np.nan])
    assert_allclose(p['v_turb_3d'], [np.sqrt(3), np.nan])


def test_density_and_sound_speed_do_not_read_velocity():
    gas = make_gas([[0, 0, 0], [1, 0, 0]], [[0, 0, 0]] * 2, [1., 3.])
    del gas.ancestor['vel']
    profile = RadialProfile(gas, [0, 2])
    assert_allclose(profile['surface_density'], [1/np.pi])
    assert_allclose(profile.exclude_axis()['mass'], [3])
    with pytest.raises(ValueError, match='InternalEnergy'):
        profile['sound_speed_rms']
    gas['u'] = SimArray([9., 9.], 'km^2 s^-2')
    assert_allclose(profile['sound_speed_rms'], [np.sqrt(10)])


def test_generated_bins_and_explicit_precedence():
    gas = make_gas([[1, 0, 0], [2, 0, 0], [4, 0, 0]], [[0, 0, 0]] * 3, [1.] * 3)
    log = RadialProfile(gas, rmin='500 pc', rmax=SimArray(4000, 'pc'), nbins=3, type='log')
    assert_allclose(log['bin_edges'], [0.5, 1, 2, 4])
    assert_allclose(log['rbins'], np.sqrt([0.5, 2, 8]))
    assert_array_equal(log['count'], [0, 1, 1])
    assert_allclose(log.filter([True, False, True])['rbins'], log['rbins'])
    linear = RadialProfile(gas, rmin=0, rmax=4, nbins=2)
    assert_allclose(linear['rbins'], [1, 3])
    explicit = RadialProfile(gas, [0.5, 1, 2, 4], type='log')
    assert_allclose(explicit['rbins'], [0.75, 1.5, 3])
    with pytest.raises(ValueError, match='rmin > 0'):
        RadialProfile(gas, rmin=0, rmax=4, type='log')
