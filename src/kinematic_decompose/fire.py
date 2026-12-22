"""Load a FIRE-2 zoom-in host aperture as a standard pynbody snapshot."""
import json
from operator import index
from pathlib import Path
from warnings import warn

import numpy as np
from pynbody.array import SimArray
from pynbody.snapshot import SimSnap, new


_FAMILIES = {'star': 'star', 'gas': 'gas', 'dark': 'dm'}
_BLOCK_SIZE = 1_000_000

# Wetzel et al. 2023, Table 1: z=0 Plummer-equivalent lengths in pkpc.
_RELEASE_Z0 = {'m12i_res7100': {'star': .004, 'dm': .040, 'gas_min': .001}}


def resolve_softening(simulation_dir, snap_num, *, scale_factor):
    """Read physical Plummer-equivalent lengths from run metadata, if known.

    A run-local ``softening.json`` may supply per-snapshot values. Unknown
    snapshots stay unset rather than inheriting a softening from another run.
    """
    directory = Path(simulation_dir).expanduser().resolve()
    path = directory / 'softening.json'
    values = None
    if path.is_file():
        values = json.loads(path.read_text())['plummer_equivalent_pkpc'].get(str(snap_num))
    if values is not None:
        source = f'{path} (snapshot {snap_num})'
    elif scale_factor == 1 and directory.name in _RELEASE_Z0:
        values = _RELEASE_Z0[directory.name]
        source = 'Wetzel et al. (2023), Table 1, doi:10.3847/1538-4365/acb99a'
    else:
        return {}
    if not isinstance(values, dict) or 'star' not in values or values.keys() - {'star', 'dm', 'gas_min'}:
        raise ValueError(f'Invalid FIRE softening metadata: {source}')
    lengths = {name: float(value) for name, value in values.items()}
    if any(not np.isfinite(value) or value <= 0 for value in lengths.values()):
        raise ValueError(f'Invalid FIRE softening length: {source}')
    return {
        'eps': SimArray(lengths['star'], 'kpc'),
        'fire_softening_plummer': {name: SimArray(value, 'kpc') for name, value in lengths.items()},
        'fire_softening_source': source,
    }


def _select(positions, center, box, a, radius):
    """Yield selected rows and physical offsets, with bounded scratch memory."""

    radius_squared = radius**2
    for start in range(0, len(positions), _BLOCK_SIZE):
        stop = start + _BLOCK_SIZE
        delta = positions[start:stop] - center
        delta -= box * np.rint(delta / box)
        delta *= a
        keep = np.einsum('ij,ij->i', delta, delta) <= radius_squared
        if not keep.any():
            continue
        yield np.flatnonzero(keep) + start, delta[keep]


def _to_pynbody(part, radius, host_index):
    if not part.info['cosmological']:
        raise ValueError('The FIRE loader only supports cosmological zoom-in snapshots')
    try:
        center = np.array(part.host['position'][host_index], dtype=float)
        velocity = np.array(part.host['velocity'][host_index], dtype=float)
    except (KeyError, IndexError) as exc:
        raise ValueError(f'GizmoAnalysis did not locate FIRE host_index={host_index}') from exc
    if (center.shape != (3,) or velocity.shape != (3,)
            or not np.isfinite([center, velocity]).all()):
        raise ValueError(f'Invalid FIRE host center or velocity for host_index={host_index}')

    a = float(part.snapshot['scalefactor'])
    box = float(part.info['box.length'])  # comoving kpc, already without h
    if not (np.isfinite(a) and a > 0 and np.isfinite(box) and box > 0):
        raise ValueError('Invalid FIRE snapshot scale factor or box length')
    if radius > a * box / 2:
        raise ValueError('radius_kpc exceeds half of the physical box length')

    data = {}
    counts = {}
    for name, family in _FAMILIES.items():
        if name in part:
            species = part[name]
            blocks = [(pos, species['velocity'][rows] - velocity,
                       species['mass'][rows], species['id'][rows])
                      for rows, pos in _select(species['position'], center, box, a, radius)]
            if blocks:
                data[family] = blocks
                counts[family] = sum(len(block[0]) for block in blocks)
    if 'star' not in counts:
        raise ValueError('The FIRE host aperture contains no stellar particles')

    lowres_count = 0
    lowres_mass = 0.
    if 'dark2' in part:
        species = part['dark2']
        for rows, _ in _select(species['position'], center, box, a, radius):
            lowres_count += len(rows)
            lowres_mass += species['mass'][rows].sum(dtype=np.float64)
    if lowres_count:
        warn(f'{lowres_count} low-resolution dark matter particles inside the FIRE '
             'aperture were excluded from dm', RuntimeWarning, stacklevel=3)

    # PyTNG replaces the top-level pynbody.new and omits vel/mass allocation.
    snap = new(order=','.join(counts), **counts)
    snap.properties.update({
        'a': a, 'z': float(part.snapshot['redshift']), 'h': float(part.info['hubble']),
        'omegaM0': float(part.info['omega_matter']),
        'omegaL0': float(part.info['omega_lambda']),
        'boxsize': SimArray(a * box, 'kpc'),
        'fire_snapshot': int(part.snapshot['index']),
        'fire_host_index': host_index,
        'fire_host_method': 'GizmoAnalysis particle mass centering',
        'fire_host_position': SimArray(a * center, 'kpc'),
        'fire_host_velocity': SimArray(velocity, 'km s^-1'),
        'fire_radius': SimArray(radius, 'kpc'),
        'fire_lowres_dm_count': lowres_count,
        'fire_lowres_dm_mass': SimArray(lowres_mass, 'Msol'),
    })
    snap['pos'].units = 'kpc'
    snap['vel'].units = 'km s^-1'
    snap['mass'].units = 'Msol'
    snap['iord'] = np.empty(len(snap), dtype=np.uint64)
    for family, blocks in data.items():
        fam = getattr(snap, family)
        pos, vel, mass, ids = (fam[field] for field in ('pos', 'vel', 'mass', 'iord'))
        offset = 0
        for block_pos, block_vel, block_mass, block_ids in blocks:
            stop = offset + len(block_mass)
            pos[offset:stop] = block_pos
            vel[offset:stop] = block_vel
            mass[offset:stop] = block_mass
            ids[offset:stop] = block_ids
            offset = stop
    return snap


def load_galaxy(simulation_dir, snap_num, *, radius_kpc, host_index=0) -> SimSnap:
    """Load a FIRE-2 host-centred sphere, without aligning or fitting the galaxy.

    ``simulation_dir`` is the run directory containing ``output/``. ``snap_num``
    is the native snapshot index. ``host_index`` is zero-based in GizmoAnalysis's
    particle-based host assignment, not a Rockstar ID. ``radius_kpc`` is the
    physical radius shared by stars, gas and high-resolution dark matter.

    Positions are physical kpc, velocities are relative peculiar km/s and
    masses are per-particle Msol. This is a spatial selection, not bound
    membership. Low-resolution DM is diagnosed but excluded. GizmoAnalysis
    reads the requested species before the aperture cut, so peak memory is
    not limited by the aperture size.
    """
    radius = float(radius_kpc)
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError('radius_kpc must be finite and positive')
    snap_num, host_index = index(snap_num), index(host_index)
    if snap_num < 0 or host_index < 0:
        raise ValueError('snap_num and host_index must be non-negative')
    directory = Path(simulation_dir).expanduser().resolve()
    if not (directory / 'output').is_dir():
        raise FileNotFoundError(f'Expected a FIRE snapshot directory at {directory / "output"}')
    try:
        from gizmo_analysis import io
    except ModuleNotFoundError as exc:
        if exc.name != 'gizmo_analysis':
            raise
        raise ImportError('FIRE loading requires gizmo-analysis; install the fire extra') from exc

    part = io.ReadClass().read_snapshots(
        species=['star', 'gas', 'dark', 'dark2'], snapshot_value_kind='index',
        snapshot_values=snap_num, simulation_directory=str(directory),
        snapshot_directory='output', properties=['position', 'velocity', 'mass', 'id'],
        assign_hosts='mass', host_number=1, convert_float32=False, check_properties=False,
    )
    snap = _to_pynbody(part, radius, host_index)
    snap.properties['fire_simulation_dir'] = str(directory)
    snap.properties.update(resolve_softening(directory, snap_num,
                                             scale_factor=snap.properties['a']))
    return snap
