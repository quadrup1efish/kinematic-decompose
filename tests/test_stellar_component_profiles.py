import numpy as np
import pynbody
from matplotlib.backends.backend_agg import FigureCanvasAgg
from numpy.testing import assert_allclose, assert_array_equal
from pynbody.array import SimArray

from kinematic_decompose.PyTNG import extension  # registers component views
from kinematic_decompose.PyTNG.profile import RadialProfile
from kinematic_decompose.visualization.profile import plot_stellar_component_profiles


def test_component_profiles_and_plot():
    galaxy = pynbody.new(star=6)
    galaxy.s['pos'] = SimArray([[1, 0, 0], [1, 0, 0], [0, 0, 0],
                                [1, 0, 0], [1, 0, 0], [3, 0, 0]], 'kpc')
    galaxy.s['vel'] = SimArray([[0, 100, 0], [0, 100, 0], [0, 0, 0],
                                [0, -60, 0], [0, -60, 0], [0, -60, 0]], 'km s^-1')
    galaxy.s['mass'] = SimArray(np.ones(6), 'Msol')
    galaxy.s['label'] = [0, 0, 2, 4, 4, 4]
    shared = RadialProfile(galaxy.s, [0, 2, 4])
    p = shared.components()
    selected = shared.component('counter_rotating_disk').filter(
        np.array([True, False, False, False, True, False]))
    assert_array_equal(selected['count'], [1, 0])
    assert_array_equal(selected['bin_edges'], shared['bin_edges'])
    assert_allclose(selected['mean_v_phi'], [-60, np.nan])
    assert_array_equal(shared.component('halo')['count'], [0, 0])
    detached = shared['mass']
    detached[:] = 0
    assert_allclose(shared['mass'], [5, 1])
    assert list(p) == ['Total', 'Cold disk', 'Bulge', 'Counter-rotating disk']
    assert_allclose(p['Total']['mass'], sum(np.asarray(v['mass']) for k, v in p.items() if k != 'Total'))
    assert_allclose(p['Total']['surface_density'], [5/(4*np.pi), 1/(12*np.pi)])
    assert_array_equal(p['Bulge']['velocity_count'], [0, 0])
    assert_allclose(p['Cold disk']['mean_v_phi'], [100, np.nan])
    assert_allclose(p['Counter-rotating disk']['mean_v_phi'], [-60, -60])
    assert_allclose(p['Total']['sigma_phi'], [80, np.nan])
    fig, axes = plot_stellar_component_profiles(p)
    try:
        FigureCanvasAgg(fig).draw()
        assert len(axes) == 5
        assert axes[0].get_yscale() == 'log'
        assert np.isnan(axes[0].lines[1].get_ydata()[1])
        assert_allclose(axes[1].lines[3].get_ydata(), [-60, -60])
    finally:
        import matplotlib.pyplot as plt
        plt.close(fig)
