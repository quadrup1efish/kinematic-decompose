import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba
import pytest

from kinematic_decompose.analysis import stellar_birth
from kinematic_decompose.analysis.stellar_birth import (
    BirthPotential, compute_birth_circularity_history, compute_birth_distributions,
    compute_birth_spatial_history, load_tng_main_branch_merger_times,
    load_tng_main_branch_merger_tracks, measure_stellar_birth,
)
from kinematic_decompose.visualization import stellar_birth as stellar_birth_visualization
from kinematic_decompose.visualization.stellar_birth import (
    plot_birth_history, plot_birth_spatial_history, visualize_stellar_birth,
    visualize_tng_stellar_birth_history,
)


class Kepler:
    def potential(self, pos):
        return -100 / np.linalg.norm(pos, axis=1)

    def force(self, pos):
        return -100 * pos / np.linalg.norm(pos, axis=1)[:, None]**3


def test_birth_and_current_share_seed_frame_and_exact_ids(monkeypatch):
    ids = np.array([2**63 + 1, 2**63 + 2], dtype=np.uint64)
    pos = np.array([[1., 0., 0.], [1., 0., 0.]])
    vel = np.array([[0., 10., 0.], [0., -10., 0.]])
    frame = stellar_birth.TNGCircularityFrame(
        BirthPotential(Kepler(), np.geomspace(.1, 10, 100), np.eye(3)),
        ids[::-1], pos[::-1], vel[::-1])
    calls = []

    def load(snap, sub):
        calls.append((snap, sub))
        return frame

    def birth(*args, seed_axis, load_potential, main_branch_birth, **kwargs):
        np.testing.assert_array_equal(seed_axis, [0, 0, 1])
        assert load_potential(21, 78482) is frame.reference
        return measure_stellar_birth(
            dict(ParticleIDs=ids, BirthPos=pos, BirthVel=vel,
                 GFM_StellarFormationTime=[1., 1.], GFM_InitialMass=[1., 1.]),
            ids, [2, 3], branch_snaps=[20, 21], branch_scale=[.9, 1.],
            branch_position=np.zeros((2, 3)), branch_velocity=np.zeros((2, 3)),
            age_gyr=lambda a: a, hubble=1., box_size=100., seed_axis=seed_axis,
            load_potential=lambda s: load_potential(s, 78482),
            main_branch_birth=main_branch_birth, max_reference_dt_gyr=.05)

    monkeypatch.setattr(stellar_birth, 'analyze_tng_stellar_birth', birth)
    result = stellar_birth.analyze_tng_birth_and_current(
        'output', 21, 78482, ids, [2, 3], age_gyr=lambda a: a,
        main_branch_birth=[True, False], max_reference_dt_gyr=.05, load_frame=load)
    assert calls == [(21, 78482)]
    np.testing.assert_allclose(result.current.circularity, [1, -1])
    assert result.birth.circularity[0] == pytest.approx(1.)
    assert result.birth.status[1] == 'host_unconfirmed'
    with pytest.raises(ValueError, match='missing'):
        frame.measure([23])


def test_tng_frame_rotates_sources_but_returns_box_vectors(monkeypatch):
    import pynbody
    from kinematic_decompose.PyTNG import snapshot_loader
    from kinematic_decompose.gravity import kinematic_solver

    galaxy = pynbody.new(star=3)
    galaxy['pos'][:] = [[0., 1., 0.], [0., -1., 0.], [0., 1., 0.]]
    galaxy['vel'] = np.array([[0., 0., 10.], [0., 0., -10.], [0., 0., -100.]])
    galaxy['mass'] = np.ones(3)
    galaxy.s['aform'] = np.array([.3, .3, -.3])
    galaxy.s['iord'] = np.array([2**63 + 1, 2**63 + 2, 2**63 + 3], dtype=np.uint64)
    positions = np.array(galaxy['pos'])
    velocities = np.array(galaxy['vel'])

    class Snapshot:
        container = galaxy
        group_catalog = {'SubhaloPos': np.ones(3), 'SubhaloVel': np.full(3, 7.)}

        def __init__(self, *args):
            pass

        def load_particle(self, **kwargs):
            pass

        def physical_units(self):
            pass

        def load_group_catalog(self, **kwargs):
            pass

        def GC_physical_units(self):
            pass

        def center(self, *, cen, vel_cen):
            np.testing.assert_array_equal(cen, [1, 1, 1])
            np.testing.assert_array_equal(vel_cen, [7, 7, 7])

    def build(rotated):
        np.testing.assert_allclose(np.asarray(rotated['pos'])[:, 2], 0.)
        np.testing.assert_allclose(np.cross(rotated['pos'][:2], rotated['vel'][:2])[:, 2], 10.)
        return Kepler()

    monkeypatch.setattr(snapshot_loader, 'Snapshot', Snapshot)
    monkeypatch.setattr(kinematic_solver, 'construct_galaxy_potential_model', build)
    assert stellar_birth.build_tng_circularity_frame('output', 21, 78482) is None
    frame = stellar_birth.build_tng_circularity_frame('output', 21, 78482, min_spin_stars=2)
    assert frame is not None
    np.testing.assert_allclose(frame.reference.rotation[2], [1, 0, 0])
    np.testing.assert_array_equal(frame.position, positions[:2])
    np.testing.assert_array_equal(frame.velocity, velocities[:2])
    np.testing.assert_array_equal(galaxy['pos'], positions)
    np.testing.assert_allclose(frame.measure(frame.particle_ids).circularity, 1.)


def example(**overrides):
    ids = np.arange(2**63, 2**63 + 6, dtype=np.uint64)
    a = np.array([.5, .5, .5, .5, .3, .8])
    speed = np.array([10, -10, 0, 25, 10, 10])
    fields = dict(ParticleIDs=ids[::-1], GFM_StellarFormationTime=a[::-1],
                  BirthPos=np.column_stack(([1, 1, 1, 1, 99, 3], np.zeros((6, 2))))[::-1],
                  BirthVel=(np.column_stack((np.zeros(6), speed, np.zeros(6)))
                            / np.sqrt(a[:, None]))[::-1], GFM_InitialMass=np.ones(6))
    calls = []

    def load(snap):
        calls.append(snap)
        return BirthPotential(Kepler(), np.geomspace(.1, 20, 100), np.eye(3))

    options = dict(branch_snaps=[4, 21], branch_scale=[.4, .6],
                   branch_position=[[99, 0, 0], [1, 0, 0]], branch_velocity=np.zeros((2, 3)),
                   age_gyr=lambda scale: 10 * scale, hubble=.5, box_size=100., seed_axis=[0, 0, 1],
                   main_branch_birth=np.array([True, True, False, True, True, True]),
                   load_potential=load, max_reference_dt_gyr=1.)
    options.update(overrides)
    return measure_stellar_birth(fields, ids, [2, 3, 3, 2, 2, 2], **options), calls


def test_same_energy_circularity_and_periodic_center():
    birth, calls = example()
    np.testing.assert_allclose(birth.circularity[:2], [1, -1], atol=1e-10)
    np.testing.assert_allclose(birth.position[:4], np.repeat([[1., 0., 0.]], 4, axis=0))
    np.testing.assert_allclose(birth.energy[:2], [-50., -50.])
    assert birth.status.tolist() == ['ok', 'ok', 'host_unconfirmed', 'unbound',
                                     'outside_branch', 'outside_branch']
    assert np.isnan(birth.circularity[2:]).all()
    assert calls == [4]
    assert birth.reference_dt_gyr[0] == -1
    assert birth.particle_ids[0] == 2**63


def test_no_reference_or_distant_reference():
    birth, calls = example(max_reference_dt_gyr=.5)
    assert birth.status[0] == 'reference_too_far' and not calls
    birth, _ = example(load_potential=lambda snap: None)
    assert birth.status[0] == 'no_reference_frame'
    with pytest.raises(ValueError, match='confirmed main-branch'):
        example(main_branch_birth=None)


def test_birth_render(tmp_path):
    birth, _ = example()
    result = compute_birth_distributions(
        birth, time_edges=[4., 5., 6.], radius_edges=[0., 1., 2.],
        circularity_edges=[-1.2, 0., 1.2], seed_circularity=np.zeros(6))
    fig, coverage = visualize_stellar_birth(
        birth, time_edges=[4., 5., 6.], radius_edges=[0., 1., 2.],
        circularity_edges=[-1.2, 0., 1.2], seed_circularity=np.zeros(6))
    assert coverage['bulge']['radius_mass'] == 4e10
    assert coverage['halo']['circularity_mass'] == 2e10
    assert 'disk' not in coverage
    assert result.coverage == coverage
    assert result.panels[1][2][0].sum() == 2e10
    path = tmp_path / 'stellar_birth.png'
    fig.savefig(path)
    assert path.stat().st_size > 1000
    plt.close(fig)


def test_circularity_replaces_only_the_upper_map():
    pos = np.ones((5, 3))
    masses = [1., 2., 4., 8., 16.]
    time = [3., 2., 2., 1., .5]
    spatial = compute_birth_spatial_history(
        pos, pos, time, masses, seed_time=3., lookback_edges=[0., 1., 2.],
        rotation=np.eye(3), time_edges=[0., 1., 2.], radius_edges=[0., 2.],
        projection_edges=[-2., 0., 2.])
    circular = compute_birth_circularity_history(
        time, masses, [-1., 1., 0., 1.5, 0.], ['ok', 'ok', 'host_unconfirmed', 'ok', 'ok'],
        seed_time=3., time_edges=spatial.time_edges_gyr, circularity_edges=[-1., 0., 1.])
    assert (circular.window_mass, circular.valid_mass, circular.plotted_mass) == (15., 11., 3.)
    np.testing.assert_allclose(circular.sfr_per_circularity * 1e9, [[1., 0.], [0., 2.]])
    fig = plot_birth_history(spatial, top_panel='jz/jc', circularity_history=circular,
                             redshift_at_time=lambda t: 4/t-1,
                             merger_times=[2.5])
    radial = plot_birth_history(spatial, top_panel='R', circularity_history=circular)
    assert 'R_' in radial.axes[0].get_ylabel()
    ax = fig.axes[0]
    assert ax.get_xlabel() == 'Redshift' and 'j_z/j_c' in ax.get_ylabel()
    assert any(line.get_label() == 'SubLink merger' for line in ax.lines)
    np.testing.assert_allclose(ax.collections[0].get_array().filled(0).T, circular.sfr_per_circularity)
    images = [im.get_array().filled(0) for panel in fig.axes for im in panel.images]
    old_images = [im.get_array().filled(0) for panel in radial.axes for im in panel.images]
    assert len(images) == len(old_images) == 12
    np.testing.assert_array_equal(images, old_images)
    fig.canvas.draw()
    plt.close(fig)
    plt.close(radial)
    with pytest.raises(ValueError, match='dimensionless circularity axis'):
        plot_birth_history(spatial, top_panel='jz/jc', circularity_history=circular,
                           virial_history=([1., 3.], [1., 2.]))
    with pytest.raises(ValueError, match='requires a circularity history'):
        plot_birth_history(spatial, top_panel='jz/jc')

    current = compute_birth_circularity_history(
        time, masses, [0., .2, .4, .6, .8], ['ok'] * 5, seed_time=3.,
        time_edges=spatial.time_edges_gyr, circularity_edges=[-1., 0., 1.])
    both = plot_birth_history(spatial, top_panel='jz/jc', circularity_history=circular,
                             current_circularity_history=current)
    top = [axis for axis in both.axes if axis.collections and axis.get_ylabel().startswith('$(')]
    assert [axis.get_ylabel() for axis in top] == [r'$(j_z/j_c)_{\rm birth}$',
                                                   r'$(j_z/j_c)_{\rm now}$']
    assert top[0].collections[0].norm is top[1].collections[0].norm
    np.testing.assert_allclose(top[1].collections[0].get_array().filled(0).T,
                               current.sfr_per_circularity)
    both.canvas.draw()
    plt.close(both)


def test_tng_adapter_passes_the_matching_progenitor(monkeypatch):
    a = .4
    star_id = np.array([2**63 + 1], dtype=np.uint64)
    fields = dict(ParticleIDs=star_id, GFM_StellarFormationTime=[a],
                  BirthPos=[[1.25, 0., 0.]], BirthVel=[[0., 10 / np.sqrt(a), 0.]],
                  GFM_InitialMass=[1.])
    il = stellar_birth.il
    monkeypatch.setattr(il.snapshot, 'loadSubhalo', lambda *args, **kw: fields)
    monkeypatch.setattr(il.sublink, 'loadTree', lambda *args, **kw: {
        'SnapNum': np.array([21, 4]), 'SubfindID': np.array([78482, 39850])})
    monkeypatch.setattr(il.groupcat, 'loadHeader', lambda base, snap: {
        'Time': {4: a, 21: .6}[snap], 'HubbleParam': .5, 'BoxSize': 100.})
    monkeypatch.setattr(il.groupcat, 'loadSingle', lambda *args, **kw: {
        'SubhaloPos': np.zeros(3), 'SubhaloVel': np.zeros(3)})
    seen = []

    def load(snap, subhalo_id):
        seen.append((snap, subhalo_id))
        return BirthPotential(Kepler(), np.geomspace(.1, 20, 100), np.eye(3))

    birth = stellar_birth.analyze_tng_stellar_birth(
        'output', 21, 78482, star_id, [3], seed_axis=[0, 0, 1],
        age_gyr=lambda a: 10 * a, main_branch_birth=[True],
        load_potential=load, max_reference_dt_gyr=.1)
    assert seen == [(4, 39850)]
    np.testing.assert_allclose(birth.circularity, [1.])


def test_tng_merger_times_use_stellar_max_past_mass_and_deduplicate_snapshots(monkeypatch):
    ids = np.arange(100, 109)
    tree = {
        'SubhaloID': ids,
        'SubfindID': np.array([77, 76, 75, 74, 73, 72, 71, 70, 69]),
        'SnapNum': np.array([4, 3, 2, 1, 3, 2, 3, 2, 3]),
        'FirstProgenitorID': np.array([101, 102, 103, -1, -1, -1, -1, -1, -1]),
        'NextProgenitorID': np.array([-1, 104, 105, -1, 108, 107, -1, -1, -1]),
        'MainLeafProgenitorID': np.array([103, 103, 103, 103, 104, 105, 106, 107, 108]),
        'SubhaloMassType': np.zeros((9, 6)),
    }
    tree['SubhaloMassType'][:, 4] = [30., 20., 15., 10., 2., 1.49, 1., 2., 4.]
    seen = {}

    def load_tree(base, snap, subfind, **kwargs):
        seen.update(base=base, snap=snap, subfind=subfind, **kwargs)
        return tree

    monkeypatch.setattr(stellar_birth.il.sublink, 'loadTree', load_tree)
    monkeypatch.setattr(stellar_birth.il.groupcat, 'loadHeader',
                        lambda base, snap: {'Time': {3: .5, 4: .6}[snap]})
    times = load_tng_main_branch_merger_times(
        'output', 4, 77, age_gyr=lambda a: 10 * a)

    assert seen['onlyMPB'] is False
    assert seen['treeName'] == 'SubLink_gal'
    assert stellar_birth.il.sublink.numMergers(tree, minMassRatio=.1) == 3
    np.testing.assert_allclose(times, [5., 6.])
    marked_times, ratios = load_tng_main_branch_merger_times(
        'output', 4, 77, age_gyr=lambda a: 10 * a, return_mass_ratios=True)
    np.testing.assert_array_equal(marked_times, times)
    np.testing.assert_allclose(ratios, [2 / 15, 4 / 20])


def test_tng_merger_tracks_follow_satellite_chain_in_physical_pkpc(monkeypatch):
    tree = {
        'SubhaloID': np.arange(100, 105),
        'SubfindID': np.arange(77, 72, -1),
        'SnapNum': np.array([4, 3, 2, 3, 2]),
        'FirstProgenitorID': np.array([101, 102, -1, 104, -1]),
        'NextProgenitorID': np.array([-1, 103, -1, -1, -1]),
        'MainLeafProgenitorID': np.array([102, 102, 102, 104, 104]),
        'SubhaloMassType': np.zeros((5, 6)),
        'SubhaloPos': np.array([[10., 0., 0.], [9., 0., 0.], [8., 0., 0.],
                                [4., 0., 0.], [97., 0., 0.]]),
        'SubhaloHalfmassRad': np.array([5., 4., 3., 1.5, 1.]),
    }
    tree['SubhaloMassType'][:, 4] = [30., 20., 15., 6., 4.]
    requested = {}

    def load_tree(*args, **kwargs):
        requested.update(kwargs)
        return tree

    monkeypatch.setattr(stellar_birth.il.sublink, 'loadTree', load_tree)
    monkeypatch.setattr(stellar_birth.il.groupcat, 'loadHeader',
                        lambda base, snap: {'Time': snap / 10, 'HubbleParam': .5,
                                            'BoxSize': 100.})
    tracks = load_tng_main_branch_merger_tracks(
        'output', 4, 100, age_gyr=lambda a: 10 * a, min_mass_ratio=.2)

    assert len(tracks) == 1
    assert 'MainLeafProgenitorID' in requested['fields']
    assert 'SubhaloHalfmassRad' in requested['fields']
    assert requested['onlyMPB'] is False
    track = tracks[0]
    # The satellite is a sibling progenitor of the root's main progenitor,
    # so its descendant is the seed snapshot itself.
    assert (track['merge_snap'], track['merge_time_gyr']) == (4, 4.)
    assert np.isclose(track['mass_ratio'], .3)
    np.testing.assert_allclose(track['times_gyr'], [2., 3.])
    # The 97-8 ckpc/h offset wraps to 11 ckpc/h and scales by a/h.
    np.testing.assert_allclose(track['radius_pkpc'], [4.4, 3.])
    np.testing.assert_allclose(track['offset_pkpc'], [[-4.4, 0., 0.], [-3., 0., 0.]])
    np.testing.assert_allclose(track['radius_half_pkpc'], [.4, .9])
    assert track['size_source'] == 'tree'
    assert load_tng_main_branch_merger_tracks(
        'output', 4, 100, age_gyr=lambda a: 10 * a, min_mass_ratio=.5) == []


def test_tng_track_sizes_fall_back_to_the_snapshot_group_catalog(monkeypatch):
    tree = {
        'SubhaloID': np.arange(100, 105),
        'SubfindID': np.arange(77, 72, -1),
        'SnapNum': np.array([4, 3, 2, 3, 2]),
        'FirstProgenitorID': np.array([101, 102, -1, 104, -1]),
        'NextProgenitorID': np.array([-1, 103, -1, -1, -1]),
        'MainLeafProgenitorID': np.array([102, 102, 102, 104, 104]),
        'SubhaloMassType': np.zeros((5, 6)),
        'SubhaloPos': np.zeros((5, 3)),
    }
    tree['SubhaloMassType'][:, 4] = [30., 20., 15., 6., 4.]
    seen = []
    monkeypatch.setattr(stellar_birth.il.sublink, 'loadTree', lambda *a, **k: tree)
    monkeypatch.setattr(stellar_birth.il.groupcat, 'loadHeader',
                        lambda base, snap: {'Time': snap / 10, 'HubbleParam': .5,
                                            'BoxSize': 100.})

    def load_single(base, snap, *, subhaloID):
        seen.append((snap, subhaloID))
        return {'SubhaloHalfmassRad': {2: 1., 3: 2.}[snap]}

    monkeypatch.setattr(stellar_birth.il.groupcat, 'loadSingle', load_single)
    track, = load_tng_main_branch_merger_tracks(
        'output', 4, 100, age_gyr=lambda a: 10 * a)

    assert track['size_source'] == 'groupcatalog'
    np.testing.assert_allclose(track['radius_half_pkpc'], [.4, 1.2])
    assert seen == [(3, 74), (2, 73)]


def test_tng_main_branch_history_returns_cosmic_age_and_physical_r200c(monkeypatch):
    seen = []
    monkeypatch.setattr(stellar_birth.il.sublink, 'loadTree', lambda *args, **kwargs: {
        'SnapNum': np.array([4, 2, 3]), 'SubfindID': np.array([77, 75, 76])})

    def load_header(base, snap):
        return {'Time': snap / 10, 'HubbleParam': .5}

    def load_single(base, snap, *, haloID=-1, subhaloID=-1):
        if subhaloID >= 0:
            seen.append(('subhalo', snap, subhaloID))
            return {'SubhaloGrNr': 9}
        seen.append(('group', snap, haloID))
        return {'Group_R_Crit200': snap * 10.}

    monkeypatch.setattr(stellar_birth.il.groupcat, 'loadHeader', load_header)
    monkeypatch.setattr(stellar_birth.il.groupcat, 'loadSingle', load_single)
    times, radii = stellar_birth.load_tng_main_branch_history(
        'output', 4, 77, age_gyr=lambda scale: 10 * scale)

    np.testing.assert_allclose(times, [2., 3., 4.])
    np.testing.assert_allclose(radii, [8., 18., 32.])
    assert seen == [('subhalo', 2, 75), ('group', 2, 9),
                    ('subhalo', 3, 76), ('group', 3, 9),
                    ('subhalo', 4, 77), ('group', 4, 9)]


def test_one_call_tng_visualization_separates_structures_and_passes_mass_ratio(
        tmp_path, monkeypatch):
    from types import SimpleNamespace
    from kinematic_decompose import pipeline

    output_root = tmp_path / 'TNG50-1' / 'output'
    output_root.mkdir(parents=True)
    monkeypatch.setattr('kinematic_decompose.visualization.stellar_birth.BASEPATH',
                        str(tmp_path))
    header = {'HubbleParam': .7, 'Omega0': .3, 'OmegaLambda': .7}
    monkeypatch.setattr(stellar_birth_visualization.il.groupcat, 'loadHeader',
                        lambda *args: header)

    stars = {'iord': np.array([11, 12]), 'aform': np.array([.2, .3]),
             'label': np.array([2, 3]),
             'pos': np.array([[1., 0., 0.], [0., 1., 0.]])}
    galaxy = SimpleNamespace(s=stars)
    pipeline_calls = []

    def fake_pipeline(*args, **kwargs):
        pipeline_calls.append((args, kwargs))
        return None, galaxy, None, None, np.eye(3)

    monkeypatch.setattr(pipeline, 'kinematic_decomposition_pipeline', fake_pipeline)

    def fake_birth(base, snap, sub, ids, labels, *, seed_axis, age_gyr):
        assert (base, snap, sub) == (str(output_root), 4, 77)
        np.testing.assert_array_equal(ids, [11, 12])
        np.testing.assert_array_equal(labels, [2, 3])
        np.testing.assert_array_equal(seed_axis, [0., 0., 1.])
        return SimpleNamespace(
            labels=labels, position=np.zeros((2, 3)),
            time_gyr=np.array([1.2, 1.8]), initial_mass=np.array([1., 2.]))

    monkeypatch.setattr(stellar_birth_visualization, 'analyze_tng_stellar_birth', fake_birth)
    monkeypatch.setattr(stellar_birth_visualization, 'load_tng_main_branch_history',
                        lambda *args, **kwargs: (np.array([1., 2.]), np.array([10., 20.])))
    merger_calls = []

    def fake_mergers(base, snap, sub, *, age_gyr, min_mass_ratio, return_mass_ratios):
        assert return_mass_ratios
        merger_calls.append((base, snap, sub, min_mass_ratio))
        return np.array([1.5]), np.array([.37])

    monkeypatch.setattr(stellar_birth_visualization, 'load_tng_main_branch_merger_times',
                        fake_mergers)
    track = {'times_gyr': np.array([1., 1.4]), 'radius_pkpc': np.array([30., 12.]),
             'offset_pkpc': np.array([[30., 0., 20.], [0., 12., -9.]]),
             'radius_half_pkpc': np.array([4., 2.]),
             'merge_time_gyr': 1.5, 'mass_ratio': .37}
    monkeypatch.setattr(stellar_birth_visualization, 'load_tng_main_branch_merger_tracks',
                        lambda *args, **kwargs: [track])
    plot_calls = []

    def render(*args, **kwargs):
        plot_calls.append(kwargs)
        return plot_birth_spatial_history(*args, **kwargs)

    monkeypatch.setattr(stellar_birth_visualization, 'plot_birth_spatial_history', render)
    plot_dir = tmp_path / 'plots'
    result = visualize_tng_stellar_birth_history(
        'TNG50-1', 4, 77, mass_ratio=.25, output_dir=plot_dir)

    assert set(result) == {'bulge', 'stellar_halo'}
    assert len(plot_calls) == 2
    assert pipeline_calls == [(('TNG50-1', 4, 77), {'return_rotation': True})]
    assert merger_calls == [(str(output_root), 4, 77, .25)]
    assert all(np.array_equal(call['merger_times'], [1.5]) for call in plot_calls)
    assert [call['half_width'] for call in plot_calls] == [6., 45.]
    assert plot_calls[0]['virial_history'] is None
    np.testing.assert_array_equal(plot_calls[1]['virial_history'][0], [1., 2.])
    np.testing.assert_array_equal(plot_calls[1]['virial_history'][1], [10., 20.])
    assert [item['coverage']['total_mass'] for item in result.values()] == [1., 2.]
    for item in result.values():
        label, = item['figure'].axes[0].texts
        assert (label.get_text(), label.get_rotation(), label.xy) == ('0.37', 90., (.5, .05))
        points, = [c for c in item['figure'].axes[0].collections
                   if c.get_offsets().shape == (2, 2)]
        np.testing.assert_allclose(points.get_offsets(), [[.6, 12.], [1., 30.]])
        extents = [c for c in item['figure'].axes[0].collections
                   if hasattr(c, 'get_segments')]
        segments, = [c.get_segments() for c in extents if len(c.get_segments()) == 2]
        np.testing.assert_allclose(segments, [[[.6, 10.], [.6, 14.]], [[1., 26.], [1., 34.]]])
        legend = [text.get_text() for text in item['figure'].axes[0].get_legend().get_texts()]
        assert r'Satellite $R_{h}$' in legend and 'Satellite' in legend
        merger_line, = [line for line in item['figure'].axes[0].lines
                        if line.get_linestyle() == '--']
        expected_color = to_rgba('#7fd1ff')
        np.testing.assert_allclose(to_rgba(merger_line.get_color()), expected_color)
        np.testing.assert_allclose(points.get_edgecolor()[0], expected_color)
        assert item['satellite_tracks'] == [track]
        png, pdf = item['paths']
        assert png.read_bytes().startswith(b'\x89PNG\r\n\x1a\n')
        assert pdf.read_bytes().startswith(b'%PDF-')
        stellar_birth_visualization.plt.close(item['figure'])


def test_position_only_adapter_does_not_require_velocities(monkeypatch):
    def load_subhalo(*args, fields):
        assert 'BirthVel' not in fields
        return dict(ParticleIDs=[23], GFM_StellarFormationTime=[.5],
                    BirthPos=[[1., 0., 0.]], GFM_InitialMass=[1.])

    il = stellar_birth.il
    monkeypatch.setattr(il.snapshot, 'loadSubhalo', load_subhalo)
    monkeypatch.setattr(il.sublink, 'loadTree', lambda *args, **kw: {
        'SnapNum': np.array([21, 4]), 'SubfindID': np.array([78482, 39850])})
    monkeypatch.setattr(il.groupcat, 'loadHeader', lambda base, snap: {
        'Time': {4: .4, 21: .6}[snap], 'HubbleParam': .5, 'BoxSize': 100.})
    monkeypatch.setattr(il.groupcat, 'loadSingle', lambda *args, **kw: {
        'SubhaloPos': np.zeros(3)})
    birth = stellar_birth.analyze_tng_stellar_birth(
        'output', 21, 78482, [23], [2], seed_axis=[0, 0, 1], age_gyr=lambda a: 10 * a)
    np.testing.assert_allclose(birth.position, [[1., 0., 0.]])
    assert birth.status.tolist() == ['position_only']
    assert np.isnan(birth.circularity).all()


def test_spatial_history_window_excludes_mass_but_all_ages_keeps_it(monkeypatch):
    xyz = np.array([[.25, .25, .25], [1., 1., 1.]])
    result = compute_birth_spatial_history(
        xyz, xyz, [.5, 1.5], [1., 2.], seed_time=2., lookback_edges=[0., 1.],
        rotation=np.eye(3), time_edges=[0., .3, 1.], radius_edges=[0., 1., 2.],
        projection_edges=[-2., 0., .5, 2.])
    assert result.total_mass == 3.
    assert result.window_mass == result.sfh_mass == 2.
    np.testing.assert_allclose(result.projected_mass, np.tile([3., 2.], (4, 1)))
    assert result.stellar_surface_density[0, 0, 1, 1] == 4.
    assert result.stellar_surface_density[0, 1, 2, 2] == pytest.approx(2. / 2.25)
    expected = np.array([[0., 0.], [0., 2.]])
    np.testing.assert_allclose(result.sfr_surface_density * .7 * 1e9 * np.pi * [1., 3.], expected)

    def no_rebin(*args, **kwargs):
        pytest.fail('Drawing a binned result must not rebin it')

    monkeypatch.setattr(np, 'histogram2d', no_rebin)
    fig = plot_birth_history(result)
    fig.canvas.draw()
    plt.close(fig)


@pytest.mark.parametrize('show_box_axes', [False, True])
def test_spatial_history_counts_shared_time_edges_once(show_box_axes):
    pos = np.array([[1., 0., 0.], [0., 1., 0.], [1., 1., 0.]])
    fig, stats = plot_birth_spatial_history(
        pos, pos, [3., 2., 1.], [1., 2., 3.], seed_time=3.,
        lookback_edges=[0., 1., 2.], rotation=np.eye(3), half_width=3.,
        virial_history=([1., 2., 3.], [.5, 1., 2.], [True, False, True]),
        merger_times=[3., 2.25, 2.25, .5],
        redshift_at_time=lambda t: 4 / t - 1,
        map_bins=12, radial_bins=12, show_box_axes=show_box_axes)
    assert stats['time_bin_mass'] == [1., 5.]
    assert stats['sfh_mass'] == 6.
    te, re = stats['sfh_time_edges'], stats['sfh_radius_edges']
    np.testing.assert_allclose(te, np.linspace(0, 2, 421))
    np.testing.assert_allclose(re, np.linspace(0, 3, 13))
    nrows = 6 if show_box_axes else 4
    np.testing.assert_allclose(stats['projected_mass'], np.tile([6., 1., 5.], (nrows, 1)))
    ax = fig.axes[0]
    displayed = ax.collections[0].get_array().filled(0)
    expected, _, _ = np.histogram2d([0., 1., 2.], np.hypot(pos[:, 0], pos[:, 1]),
                                    bins=(te, re), weights=[1., 2., 3.])
    np.testing.assert_allclose(displayed.T * (np.diff(te)[:, None] * 1e9
                               * np.pi * np.diff(re**2)[None, :]), expected)
    assert ax.get_xlabel() == 'Redshift'
    assert [tick.get_text() for tick in ax.get_xticklabels()] == ['0.33', '1.00', '3.00']
    assert any(text.get_text() == 'Current' for text in fig.texts)
    np.testing.assert_allclose(np.asarray(ax.lines[1].get_ydata()), [.5, 1., 2.])
    np.testing.assert_allclose([line.get_xdata()[0] for line in ax.lines[2:]], [0., .75])
    assert [text.get_text() for text in ax.get_legend().get_texts()] == [
        r'FoF $R_{200c}$', 'SubLink merger']
    fig.canvas.draw()
    bounds = np.array([p.get_position().extents for p in fig.axes if p.images]).reshape(nrows, 3, 4)
    np.testing.assert_allclose(bounds[:, :-1, 2], bounds[:, 1:, 0], atol=1e-12)
    np.testing.assert_allclose(bounds[:-1, :, 1], bounds[1:, :, 3], atol=1e-12)
    plt.close(fig)
