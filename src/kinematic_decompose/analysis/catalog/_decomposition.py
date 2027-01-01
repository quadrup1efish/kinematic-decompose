"""Scientific calculation for a full snapshot; no catalog I/O."""

import numpy as np

from ._spheroid import spheroid_histogram
from ...PyTNG.extension import _shape_axes
from ...mixture import AutoGaussianMixtureModel, preprocessing, util
from ...pipeline import DEFAULT_GMM_MAX_ITER, DEFAULT_GMM_MIN_ITER, _potential_ecut_fallback


def train_auto_gaussian_mixture_model(galaxy, pot, jzojc_cut=0.5, *, eoemin_distribution=None):
    """训练 AutoGMM 并返回 (X, best_model, eoemin_cut, jzojc_cut)"""
    X = np.column_stack([galaxy.s['eoemin'],
                         galaxy.s['jzojc'],
                         galaxy.s['jpojc']])
    keep = (galaxy.s['eoemin'] < 0) & (np.abs(galaxy.s['jzojc']) < 1.5) & (galaxy.s['jpojc'] < 1.5)
    sph, _ = util.JEHistogram(
        galaxy.s['eoemin'][keep], galaxy.s['jzojc'][keep], n_E=25, n_eps=50)

    sph &= np.abs(galaxy.s['jzojc'][keep]) <= 0.5

    energies = galaxy.s['eoemin'][keep][sph]
    if eoemin_distribution is not None:
        eoemin_distribution.update(spheroid_histogram(energies, eoemin_distribution.get('snapNum')))
    eoemin_cut = util.get_Ecut_skewt(
        energies, galaxy.s['mass'][keep][sph],
        distribution=eoemin_distribution)

    del energies
    if eoemin_cut is None:
        eoemin_cut = _potential_ecut_fallback(galaxy, pot)
        if eoemin_distribution is not None:
            eoemin_distribution['ecut_method'] = 'potential_1kpc_fallback'

    scaler = preprocessing.RobustScaler()
    X_train = scaler.fit_transform(X[keep])

    eoemin_cut_train = scaler.transform(eoemin_cut, columns=0)
    jzojc_cut_train = scaler.transform(jzojc_cut, columns=1)
    r_jzojc_cut_train = scaler.transform(-jzojc_cut, columns=1)

    auto_gmm = AutoGaussianMixtureModel()
    auto_gmm = auto_gmm.fit(
        X_train,
        eoemin_cut=eoemin_cut_train,
        jzojc_cut=jzojc_cut_train,
        r_jzojc_cut=r_jzojc_cut_train,
        sample_weight=galaxy.s['mass'][keep], max_iter=DEFAULT_GMM_MAX_ITER,
        min_iter=DEFAULT_GMM_MIN_ITER,
        scaler=scaler, use_float32=True)

    best_model = scaler.inverse_transform_GMM(auto_gmm.best_model)
    return X, best_model, eoemin_cut, jzojc_cut


_SHAPE_LABELS = ('colddisk', 'warmdisk', 'bulge', 'halo', 'counter_rotating_disk')


def _grouped_global_shapes(stars):
    """Reuse the additive second moments of the five exclusive stellar labels."""
    labels = np.asarray(stars['label'])
    if not np.issubdtype(labels.dtype, np.integer):
        return None  # Use the component filters for nonstandard labels.
    # Unclassified stars contribute to the total, but not to any component.
    bins = np.where((labels >= 0) & (labels < 5), labels, 5).astype(np.intp, copy=False)
    pos = np.asarray(stars['pos'], dtype=np.float64)
    mass = np.asarray(stars['mass'], dtype=np.float64)
    tensors = np.empty((6, 3, 3))
    with np.errstate(over='ignore', invalid='ignore'):
        for a in range(3):
            weighted = mass * pos[:, a]
            for b in range(a, 3):
                tensors[:, a, b] = tensors[:, b, a] = np.bincount(
                    bins, weights=weighted * pos[:, b], minlength=6)
        combined = np.array([*tensors[:5], tensors[0] + tensors[1],
                             tensors[2] + tensors[3], tensors.sum(axis=0)])
    if not np.isfinite(combined).all():
        return None  # Preserve the per-component handling of invalid inputs.

    names = (*_SHAPE_LABELS, 'disk', 'spheroid', 'star')
    return {name: _shape_axes(val[::-1], snap_to_sphere=True)
            for name, val in zip(names, np.linalg.eigvalsh(combined))}


def save_structure_properties(sim, *, include_shape=True, shape_method='global'):
    """从已分解的 sim 中提取各组件属性字典。

    Shape is an optional, expensive spatial diagnostic. When deferred, a NaN
    placeholder preserves the output shape without evaluating the lazy property.
    Set shape_method='reduced' to request iterative ellipsoidal weighting.
    """
    attrs = ['mass', 'krot', 'beta', 'AM', 'vel_disp',
             'vr_disp', 'vR_disp', 'vz_disp', 'v_circ', 'v_rot',
             'ke', 'r50', 'R50', 'z50', 't50', 'Mdyn']
    grouped_shapes = (_grouped_global_shapes(sim.s)
                      if include_shape and shape_method == 'global' else None)
    comp_map = {c: c for c in
                ['disk', 'colddisk', 'warmdisk', 'spheroid',
                 'bulge', 'halo', 'counter_rotating_disk']}
    comp_map['star'] = 's'

    result = {}
    for key, attr_name in comp_map.items():
        obj = getattr(sim, attr_name)
        result[key] = {a: getattr(obj, a) for a in attrs}
        if not include_shape:
            result[key]['shape'] = np.full(3, np.nan, dtype=np.float32)
        elif grouped_shapes is not None:
            result[key]['shape'] = grouped_shapes[key]
        elif shape_method == 'global':
            result[key]['shape'] = obj.shape
        else:
            result[key]['shape'] = obj.get_shape(shape_method)
        if key != 'star':
            result[key]['Mass_frac'] = obj.Mass_frac
    return result
