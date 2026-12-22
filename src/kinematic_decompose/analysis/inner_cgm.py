"""Stern-style inner-CGM diagnostic using TNG subhalo members."""

from dataclasses import dataclass
from pathlib import Path

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..PyTNG import illustris_python as il
from ._wiersma import LOCAL_COOLING_TABLE_DIR, SHA256, ensure_table

INNER_CGM_GEOMETRY = 'host_GroupPos_TopHat200'


@dataclass(frozen=True)
class InnerCGM:
    host_id: int
    is_central: bool
    rvir_pkpc: float
    enclosed_mass_fraction: float
    temperature_K: float
    hydrogen_density_cm3: float
    density_cap_cm3: float
    metallicity: float
    tff_Myr: float
    tcool_Myr: float

    @property
    def ratio(self):
        return self.tcool_Myr / self.tff_Myr

    @property
    def density_capped(self):
        return self.hydrogen_density_cm3 > self.density_cap_cm3


def wiersma_cooling(table_dir, temperature, density, metallicity, redshift):
    """Return net cooling in erg cm^3/s. Only the default cache downloads tables."""
    table_dir = LOCAL_COOLING_TABLE_DIR if table_dir is None else Path(table_dir)
    managed = table_dir == LOCAL_COOLING_TABLE_DIR
    paths = (table_dir / name for name in SHA256) if managed else table_dir.glob('z_*.hdf5')
    tables = sorted((float(p.stem[2:]), p) for p in paths
                    if p.stem[2:].replace('.', '', 1).isdigit())
    zs = np.array([z for z, _ in tables])
    if not len(zs):
        raise FileNotFoundError(f'No Wiersma tables in {table_dir}; set cooling_table_dir to override')
    if not zs[0] <= redshift <= zs[-1]:
        raise ValueError('Cooling tables do not cover the snapshot redshift')
    i = np.searchsorted(zs, redshift)
    indices = [i] if zs[i] == redshift else [i - 1, i]
    solar = metallicity / .014
    he = 10**-1.07 * (.71553 + .28447 * solar)
    helium = 4 * he * (1 - metallicity) / (1 + 4 * he)
    rates = []
    for j in indices:
        if managed:
            ensure_table(tables[j][1])
        with h5py.File(tables[j][1], 'r') as f:
            g = f['Metal_free']
            k = np.argmin(abs(g['Helium_mass_fraction_bins'][:] - helium))
            grid = tuple(np.log10(g[key][:]) for key in ('Temperature_bins', 'Hydrogen_density_bins'))
            rate = g['Net_Cooling'][k] + solar * f['Total_Metals/Net_cooling'][:]
            rates.append(RegularGridInterpolator(grid, rate)(
                np.log10([[temperature, density]]))[0])
    return float(np.interp(redshift, zs[indices], rates))


def _profile_grid(fraction=.1):
    edges = 10.**(np.arange(-24, 1) * .05)
    mids = np.sqrt(edges[:-1] * edges[1:])
    q = np.array([fraction, 2 * fraction])
    step = .2  # Symmetric step in natural log radius for the velocity slope.
    nodes = np.unique(np.r_[mids, q, q * np.exp(-step), q * np.exp(step), 1.])
    return edges, mids, q, step, nodes


def measure_inner_cgm(base_path, snap_num, subfind_id, *, cooling_table_dir=None):
    """Measure at 0.1 host Bryan–Norman Rvir using the subhalo's members.

    Use the host's paired TopHat200 radius and mass. The host defines the
    center and radius even for satellites. This is not a
    complete spatial halo measurement. All member gas enters the pressure and
    metallicity estimate, including star-forming gas. Missing gas, undefined
    shock states, and out-of-range or nonpositive cooling raise ValueError.
    """
    base_path = str(base_path)
    sub = il.groupcat.loadSingle(base_path, snap_num, subhaloID=subfind_id)
    host_id = int(sub['SubhaloGrNr'])
    host = il.groupcat.loadSingle(base_path, snap_num, haloID=host_id)
    with h5py.File(il.snapshot.snapPath(base_path, snap_num), 'r') as f:
        header = dict(f['Header'].attrs)
    rc = float(host['Group_R_TopHat200'])
    mc = float(host['Group_M_TopHat200'])
    if not np.all(np.isfinite([rc, mc])) or min(rc, mc) <= 0:
        raise ValueError('Host has no valid Group_R_TopHat200 or Group_M_TopHat200')
    hubble = float(np.asarray(header['HubbleParam']).item())
    scale_factor = float(np.asarray(header['Time']).item())
    rvir = rc * scale_factor / hubble
    box = header['BoxSize']
    edges, _, _, _, nodes = _profile_grid()
    mass_bins = np.zeros(len(nodes))
    gas_mass = None
    metallicity = None
    for p in (0, 1, 4, 5):
        if not sub['SubhaloLenType'][p]:
            continue
        fields = ['Coordinates']
        if p != 1:
            fields.append('Masses')
        if p == 0:
            fields.append('GFM_Metallicity')
        data = il.snapshot.loadSubhalo(base_path, snap_num, subfind_id, p, fields=fields)
        xyz = data if p == 1 else data['Coordinates']
        delta = (xyz.astype(float) - host['GroupPos'] + box / 2) % box - box / 2
        r = np.linalg.norm(delta, axis=1) / rc
        m = np.full(len(r), header['MassTable'][1]) if p == 1 else data['Masses'].astype(float)
        mass_bins += np.bincount(np.searchsorted(nodes, r, side='right'),
                                 weights=m, minlength=len(nodes) + 1)[:-1]
        if p == 0:
            gas_mass = np.histogram(r, edges, weights=m)[0]
            lo, hi = .1 * 10.**np.array([-.025, .025])
            shell = (r >= lo) & (r < hi)
            if m[shell].sum() <= 0:
                raise ValueError('No member gas mass in the metallicity shell')
            metallicity = float(np.average(data['GFM_Metallicity'][shell], weights=m[shell]))
    if gas_mass is None or metallicity is None:
        raise ValueError('Subhalo has no member gas')
    enclosed = np.cumsum(mass_bins) * 1e10 / hubble
    state = _shock_times_from_profile(rvir, enclosed, gas_mass * (1e10 / hubble),
                                      metallicity, header['Redshift'], cooling_table_dir)
    mvir = mc * 1e10 / hubble
    return InnerCGM(host_id, host['GroupFirstSub'] == subfind_id, float(rvir),
                    float(enclosed[-1] / mvir), *state)


def _shock_times_from_profile(radius_kpc, enclosed, gas_mass, metallicity, redshift,
                              cooling_table_dir=None, *, fraction=.1):
    """Evaluate the shock estimator on physical mass profiles (Msol).

    Use cumulative total mass on ``_profile_grid`` nodes and gas masses in
    its shells. The halo radius sets the fractional sampling radii and the
    upper limit of the pressure integral.
    """
    edges, mids, q, step, nodes = _profile_grid(fraction)

    def vc(r):
        return np.sqrt(4.30093918e-6 * enclosed[np.searchsorted(nodes, r)] / (r * radius_kpc))

    k_B, m_p, kpc = 1.380649e-16, 1.67262192369e-24, 3.085677581e21
    v, vlo, vhi = vc(q), vc(q * np.exp(-step)), vc(q * np.exp(step))
    if np.any(vlo <= 0) or np.any(v <= 0):
        raise ValueError('Insufficient enclosed mass for the shock estimate')
    A = .9 * (1 - np.log(vhi / vlo) / step)
    if np.any(~np.isfinite(A) | (A <= 0)):
        raise ValueError('Circular-velocity slope gives no positive shock temperature')
    temperature = .6 * .62 * m_p * (v * 1e5)**2 / (k_B * A)
    rho = gas_mass / (4 * np.pi / 3 * np.diff((edges * radius_kpc)**3))
    widths = np.maximum(0, edges[1:] - np.maximum(edges[:-1], q[:, None]))
    pressure = (widths @ (rho * vc(mids)**2 / mids)) * 1.98847e33 * 1e10 / kpc**3
    density = pressure / (2.3 * k_B * temperature)
    cap = 8 * density[1]
    n = min(density[0], cap)
    if not np.isfinite(n) or n <= 0 or not np.isfinite(metallicity) or metallicity < 0:
        raise ValueError('Invalid shock density or metallicity')
    cooling = wiersma_cooling(cooling_table_dir, temperature[0], n, metallicity, redshift)
    if not np.isfinite(cooling) or cooling <= 0:
        raise ValueError('Shock state does not have positive net cooling')
    tff = np.sqrt(2) * q[0] * radius_kpc * kpc / (v[0] * 1e5) / 3.15576e13
    tcool = 1.5 * 2.3 * k_B * temperature[0] / (n * cooling) / 3.15576e13
    return (float(temperature[0]), float(density[0]), float(cap), metallicity,
            float(tff), float(tcool))
