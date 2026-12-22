"""Gas circularization diagnostics in an already aligned TNG snapshot."""

import numpy as np
from scipy.optimize import brentq

from ..PyTNG.profile import RadialProfile

from .velocity_offset import G_KPC_KMS2_MSOL


def _crossing(radius, speed, j):
    if not np.isfinite(j) or j <= 0 or not np.isfinite(speed).all():
        return np.nan, 'undefined'
    delta = radius * speed - j
    roots = list(radius[delta == 0])
    for i in np.flatnonzero(delta[:-1] * delta[1:] < 0):
        roots.append(brentq(lambda r: r * np.interp(r, radius, speed) - j,
                            radius[i], radius[i + 1]))
    if len(roots) != 1:
        return np.nan, 'no_crossing' if not roots else 'multiple_crossings'
    return float(roots[0]), 'ok'


def measure_gas_circularization(galaxy, *, rmin=0.5, rmax=12., nbins=24,
                                zmax=3., star_forming=False):
    """Measure gas diagnostics in a common centered face-on frame.

    Lengths are physical kpc. Inflow means instantaneous cylindrical v_R < 0
    within the selected disk gas. Its fixed j is the mass-weighted median of
    individual |r cross v|, not the magnitude of the mean angular momentum.
    Mean sigma_z is an arithmetic mean of ring dispersions weighted by ring
    mass, with the crossing ring recomputed using only cells inside Rcirc.
    Rings with fewer than two cells are excluded from that mean.
    """
    if not np.isfinite(zmax) or zmax <= 0:
        raise ValueError('zmax must be positive and finite')
    gas = galaxy.gas
    positions = np.asarray(gas['pos'].in_units('kpc'), dtype=float)
    R = np.hypot(positions[:, 0], positions[:, 1])
    selected = (R >= rmin) & (R < rmax) & (np.abs(positions[:, 2]) < zmax)
    if star_forming:
        if 'sfr' not in gas.keys() and 'sfr' not in gas.loadable_keys():
            raise ValueError('star-forming selection requires StarFormationRate')
        selected &= np.asarray(gas['sfr']) > 0
    gas = gas[selected]
    R = R[selected]
    profile = RadialProfile(gas, rmin=rmin, rmax=rmax, nbins=nbins, type='log')

    inward = profile.filter(np.asarray(gas['vrxy']) < 0).selected_indices() if len(gas) else np.empty(0, dtype=int)
    j_in = np.nan
    inflow_mass = 0.
    if inward.size:
        inflow = gas[inward]
        pos = np.asarray(inflow['pos'].in_units('kpc'), dtype=float)
        vel = np.asarray(inflow['vel'].in_units('km s^-1'), dtype=float)
        j = np.linalg.norm(np.cross(pos, vel), axis=1)
        order = np.argsort(j)
        w = np.asarray(inflow['mass'].in_units('Msol'), dtype=float)[order]
        inflow_mass = w.sum()
        j_in = np.interp(.5, (w.cumsum() - w/2) / inflow_mass, j[order])

    radius = np.geomspace(rmin, rmax, 350)
    enclosed = np.zeros_like(radius)
    for family in galaxy.families():
        particles = galaxy[family]
        r = np.asarray(particles['r'].in_units('kpc'))
        order = np.argsort(r)
        mass = np.asarray(particles['mass'].in_units('Msol'), dtype=float)
        enclosed += np.r_[0., mass[order].cumsum()][np.searchsorted(r[order], radius)]
    spherical = np.sqrt(G_KPC_KMS2_MSOL * enclosed / radius)

    result = dict(radius_kpc=radius, vcirc_spherical_kms=spherical,
                  j_over_r_kms=j_in/radius,
                  gas_radius_kpc=np.asarray(profile['rbins']),
                  sigma_z_kms=np.asarray(profile['sigma_z']) if len(gas) else np.full(nbins, np.nan),
                  n_disk=profile.selected_indices().size, n_inflow=inward.size,
                  inflow_mass_msun=inflow_mass, j_in_kpc_kms=j_in)
    rc, status = _crossing(radius, spherical, j_in)
    mean = np.nan
    n = 0
    if status == 'ok':
        inner = profile.filter(R < rc)
        sigma, mass = np.asarray(inner['sigma_z']), np.asarray(inner['mass'])
        good = np.isfinite(sigma) & (mass > 0)
        if good.any():
            mean = np.average(sigma[good], weights=mass[good])
            n = int(inner['count'][good].sum())
    result.update(rcirc_spherical_kpc=rc, crossing_spherical=status,
                  vcirc_at_rcirc_spherical_kms=j_in/rc if status == 'ok' else np.nan,
                  mean_sigma_z_inside_rcirc_spherical_kms=mean,
                  n_sigma_inside_rcirc_spherical=n)
    return result
