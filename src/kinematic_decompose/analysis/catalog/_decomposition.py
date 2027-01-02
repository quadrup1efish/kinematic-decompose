"""Scientific calculation for a full snapshot; no catalog I/O."""

import numpy as np
from pynbody import units
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap

from ...PyTNG import extension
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
    X_train = scaler.fit_transform(X[keep]).astype(np.float32, copy=False)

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
    pos = np.asarray(stars['pos'])
    mass = np.asarray(stars['mass'])
    tensors = np.zeros((6, 3, 3))
    with np.errstate(over='ignore', invalid='ignore'):
        for start in range(0, len(labels), 65536):
            sl = slice(start, start + 65536)
            lab = labels[sl]
            bins = np.where((lab >= 0) & (lab < 5), lab, 5).astype(np.intp, copy=False)
            for a in range(3):
                weighted = np.multiply(mass[sl], pos[sl, a], dtype=np.float64)
                for b in range(a, 3):
                    tensors[:, a, b] += np.bincount(
                        bins, weights=weighted * pos[sl, b], minlength=6)
                    tensors[:, b, a] = tensors[:, a, b]
        combined = np.array([*tensors[:5], tensors[0] + tensors[1],
                             tensors[2] + tensors[3], tensors.sum(axis=0)])
    if not np.isfinite(combined).all():
        return None  # Preserve the per-component handling of invalid inputs.

    names = (*_SHAPE_LABELS, 'disk', 'spheroid', 'star')
    return {name: _shape_axes(val[::-1], snap_to_sphere=True)
            for name, val in zip(names, np.linalg.eigvalsh(combined))}


def _component_index(labels, name):
    if name == 'star':
        return slice(None)
    if name == 'disk':
        return np.flatnonzero((labels == 0) | (labels == 1))
    if name == 'spheroid':
        return np.flatnonzero((labels == 2) | (labels == 3))
    return np.flatnonzero(labels == _SHAPE_LABELS.index(name))


class _StellarFields:
    """Read only the selected stellar rows, keeping the original property formulas."""
    mass = property(extension._mass)
    krot = property(extension._krot)
    beta = property(extension._beta)
    AM = property(extension._AM)
    Mass_frac = property(extension._mass_frac)

    def __init__(self, stars, index):
        self.stars = stars
        self.index = index
        self.ancestor = stars.ancestor

    def __getitem__(self, field):
        return self.stars[field][self.index]

    def __len__(self):
        return len(self.index)


def _half_mass_value(values, mass, bins, index):
    """Locate the first bin reaching half mass, then select an actual particle."""
    selected = bins[index]
    cumulative = np.bincount(selected, weights=mass[index]).cumsum()
    target = cumulative[-1] * .5
    j = np.searchsorted(cumulative, target)
    candidates = np.flatnonzero(selected == j)
    if not isinstance(index, slice):
        candidates = index[candidates]
    order = candidates[np.argsort(values[candidates])]
    if j:
        target -= cumulative[j - 1]
    mid = np.searchsorted(np.cumsum(mass[order], dtype=np.float64), target)
    return values[order[mid]]


def _grouped_medians(stars):
    """Sort only the half-mass bin when regrouping preserves exact float64 sums."""
    result = {name: {} for name in (*_SHAPE_LABELS, 'disk', 'spheroid', 'star')}
    labels = np.asarray(stars['label'])
    mass = np.asarray(stars['mass'])
    # All positive float32 masses are multiples of the smallest mass's ULP.
    # Below 2**53 such units, changing the summation order is exact.
    exact = (mass.dtype == np.float32 and len(mass) and mass.min() > 0
             and mass.sum(dtype=np.float64) < float(np.spacing(mass.min())) * 2**53)
    for field, key in [('r', 'r50'), ('R', 'R50'), ('z', 'z50'), ('tform', 't50')]:
        data = stars[field]
        values = np.asarray(data)
        if field == 'z':
            values = np.abs(values)
        if exact and np.isfinite(values).all():
            # Limit the impact of distant outliers. Bins only narrow the search.
            scale = max(values.mean(dtype=np.float64), 1.e-10)
            bins = np.clip(values * (1024 / scale), 0, 4095).astype(np.intp)
            for name in result:
                index = _component_index(labels, name)
                if name == 'star' or len(index):
                    value = _half_mass_value(values, mass, bins, index)
                    result[name][key] = SimArray(value, units=data.units)
            del bins
        else:
            order = np.argsort(values)
            sorted_labels = labels[order]
            weights = mass[order]
            for name in result:
                index = _component_index(sorted_labels, name)
                cumulative = np.cumsum(weights[index], dtype=np.float64)
                if len(cumulative):
                    mid = np.searchsorted(cumulative, cumulative[-1] * .5)
                    rank = mid if name == 'star' else index[mid]
                    result[name][key] = SimArray(values[order[rank]], units=data.units)
            del order, sorted_labels, weights
    return result


def _aperture_properties(obj, r50=None, R50=None):
    """Compute each aperture once, only for the lifetime of this component."""
    if r50 is None:
        r50, R50 = obj.r50, obj.R50
    inside = obj['r'] < r50
    cylindrical = obj['R'] < R50
    sim = obj.ancestor
    enclosed = sim['mass'][sim['r'] < r50].sum()
    velocity = obj['vel']
    unit = velocity.units
    energy = obj['ke']
    return dict(
        r50=r50, R50=R50, Mdyn=enclosed,
        v_circ=((units.G * enclosed / r50)**0.5).in_units(unit),
        v_rot=np.mean(obj['vcxy'][inside]),
        ke=energy[inside].mean(),
        vel_disp=SimArray(np.linalg.norm(np.std(velocity[inside], axis=0)), units=unit),
        vr_disp=SimArray(np.std(obj['vr'][inside], axis=0), units=unit),
        vz_disp=SimArray(np.std(obj['vz'][inside], axis=0), units=unit),
        vR_disp=SimArray(np.std(obj['vR'][cylindrical], axis=0), units=unit),
    )


def save_structure_properties(sim, *, include_shape=True, shape_method='global'):
    """从已分解的 sim 中提取各组件属性字典。

    Shape is an optional, expensive spatial diagnostic. When deferred, a NaN
    placeholder preserves the output shape without evaluating the lazy property.
    Set shape_method='reduced' to request iterative ellipsoidal weighting.
    """
    attrs = ('mass', 'krot', 'beta', 'AM')
    aperture = ('z50', 't50', 'vel_disp', 'vr_disp', 'vR_disp', 'vz_disp', 'v_circ',
                'v_rot', 'ke', 'r50', 'R50', 'Mdyn')
    grouped_shapes = (_grouped_global_shapes(sim.s)
                      if include_shape and shape_method == 'global' else None)
    comp_map = {c: c for c in
                ['disk', 'colddisk', 'warmdisk', 'spheroid',
                 'bulge', 'halo', 'counter_rotating_disk']}
    comp_map['star'] = 's'

    medians = None
    if isinstance(sim.s, SimSnap) and np.issubdtype(sim.s['label'].dtype, np.integer):
        medians = _grouped_medians(sim.s)
    result = {}
    for key, attr_name in comp_map.items():
        if (key != 'star' and medians and medians[key]
                and (not include_shape or grouped_shapes is not None)):
            obj = _StellarFields(sim.s, _component_index(np.asarray(sim.s['label']), key))
        else:
            obj = getattr(sim, attr_name)
        result[key] = {a: getattr(obj, a) for a in attrs}
        if medians is not None and len(obj):
            radii = medians[key]
            result[key].update(radii)
            result[key].update(_aperture_properties(obj, radii['r50'], radii['R50']))
        else:
            result[key].update((a, getattr(obj, a)) for a in aperture)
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
