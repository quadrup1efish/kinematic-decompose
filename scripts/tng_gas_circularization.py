"""Serial, resumable gas circularization backfill for the TNG catalog."""

import argparse
import json
import os
from pathlib import Path
import sqlite3

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import h5py
import numpy as np

from kinematic_decompose.PyTNG.snapshot_loader import Snapshot
from kinematic_decompose.potential import set_num_threads
from kinematic_decompose.analysis.gas_circularization import measure_gas_circularization


def _diagnostic_targets(h5, targets):
    pairs = {(int(snap), int(sid)) for snap in h5 if snap.isdecimal()
             and isinstance(h5[snap], h5py.Group)
             for sid in h5[snap] if sid.isdecimal()}
    if not pairs:
        raise ValueError('no /<snap>/<subfindID> groups found')
    requested = pairs if targets is None else {tuple(pair) for pair in targets}
    if requested - pairs:
        raise ValueError(f'targets absent from catalog: {sorted(requested - pairs)[:5]}')
    return sorted(requested)


def _measure_target(base_path, snap_num, subfind_id, options):
    fields = {
        'star': ['Coordinates', 'Velocities', 'Masses'],
        'gas': ['Coordinates', 'Velocities', 'Masses'],
        'dm': ['Coordinates'],
        'bh': ['Coordinates', 'Masses'],
    }
    if options['star_forming']:
        fields['gas'].append('StarFormationRate')
    snap = Snapshot(str(base_path), snap_num)
    snap.load_particle(ID=subfind_id, load_particle_fields=fields)
    snap.load_group_catalog(ID=subfind_id)
    snap.physical_units()
    snap.GC_physical_units()
    snap.center(cen=snap.group_catalog['SubhaloPos'], with_velocity=False)
    if not len(snap.s):
        raise ValueError('stellar face-on alignment requires stars')
    core = snap.s[snap.s['r'] < 2.]
    if len(core) >= 5:
        vcen = np.average(core['vel'], axis=0, weights=core['mass'])
    else:
        vcen = snap.group_catalog['SubhaloVel'].in_units('km s^-1')
    for particles in (snap.s, snap.g):
        if len(particles):
            particles['vel'][:] -= np.asarray(vcen)
    snap.faceon(align_with='star', range=(2., 30.))
    return measure_gas_circularization(snap.container, **options)


def compute(base_path, catalog, output, *, targets=None, star_forming=False):
    """Read target keys without writing to the source catalog."""
    if Path(catalog).resolve() == Path(output).resolve():
        raise ValueError('the sidecar must differ from the catalog')
    with h5py.File(catalog, 'r') as h5:
        pairs = sorted(set(_diagnostic_targets(h5, targets)))
    options = dict(star_forming=star_forming)
    config = json.dumps(dict(version=2, base=str(Path(base_path).resolve()),
                             options=options, targets=pairs), sort_keys=True)
    set_num_threads(1)
    return _checkpoint(base_path, output, pairs, options, config)


def _checkpoint(base_path, output, pairs, options, config):
    from contextlib import closing

    counts = [0, 0, 0]
    with closing(sqlite3.connect(output)) as db:
        with db:
            db.execute('CREATE TABLE IF NOT EXISTS config (id INTEGER PRIMARY KEY, value TEXT)')
            db.execute('INSERT OR IGNORE INTO config VALUES (1, ?)', (config,))
            if db.execute('SELECT value FROM config WHERE id=1').fetchone()[0] != config:
                raise ValueError('sidecar configuration or target keys differ; use a new file')
            db.execute('CREATE TABLE IF NOT EXISTS results (snap INTEGER, sid INTEGER, '
                       'status TEXT, payload TEXT, PRIMARY KEY (snap,sid))')
        done = set(db.execute("SELECT snap,sid FROM results WHERE status='ok'"))
        for number, (snap, sid) in enumerate(pairs, 1):
            if (snap, sid) in done:
                counts[1] += 1
                continue
            print(f'[{number}/{len(pairs)}] {snap}/{sid}', flush=True)
            try:
                result = _measure_target(base_path, snap, sid, options)
                payload = {k: (v.item() if isinstance(v, np.generic) else v)
                           for k, v in result.items() if np.isscalar(v)}
                status = 'ok'
                counts[0] += 1
            except Exception as exc:
                status, payload = 'failed', {'error': f'{type(exc).__name__}: {exc}'}
                counts[2] += 1
            with db:
                db.execute('INSERT OR REPLACE INTO results VALUES (?, ?, ?, ?)',
                           (snap, sid, status, json.dumps(payload)))
            print(f'  {status}: checkpoint committed', flush=True)
    return tuple(counts)


def merge(sidecar, catalog, *, apply=False):
    """Preflight every key and field; import direct per-galaxy attributes."""
    from contextlib import closing

    with closing(sqlite3.connect(Path(sidecar).resolve().as_uri() + '?mode=ro', uri=True)) as db:
        config = json.loads(db.execute('SELECT value FROM config WHERE id=1').fetchone()[0])
        records = {(snap, sid): (status, json.loads(payload)) for snap, sid, status, payload
                   in db.execute('SELECT snap,sid,status,payload FROM results')}
    expected = set(map(tuple, config['targets']))
    if set(records) != expected or any(status != 'ok' for status, _ in records.values()):
        raise ValueError('sidecar has missing or failed target keys; resume before merging')
    provenance = json.dumps({k: v for k, v in config.items() if k != 'targets'}, sort_keys=True)
    with h5py.File(catalog, 'r+' if apply else 'r') as h5:
        _diagnostic_targets(h5, sorted(expected))
        for (snap, sid), (_, payload) in records.items():
            group = h5[f'{snap}/{sid}']
            for key, value in {**payload, '_gas_circularization_config': provenance}.items():
                if key in group.attrs and not _equal(group.attrs[key], value):
                    raise ValueError(f'conflicting attribute {snap}/{sid}:{key}')
        if apply:
            for (snap, sid), (_, payload) in records.items():
                group = h5[f'{snap}/{sid}']
                group.attrs.update({**payload, '_gas_circularization_config': provenance})
            h5.flush()
    if apply:
        with h5py.File(catalog, 'r') as h5:
            for (snap, sid), (_, payload) in records.items():
                attrs = h5[f'{snap}/{sid}'].attrs
                if not all(_equal(attrs[key], value) for key, value in
                           {**payload, '_gas_circularization_config': provenance}.items()):
                    raise RuntimeError(f'catalog read-back mismatch for {snap}/{sid}')
    return len(records)


def _equal(left, right):
    return left == right or (isinstance(right, float) and isinstance(left, (float, np.floating))
                             and np.isnan(left) and np.isnan(right))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('compute')
    run.add_argument('base_path')
    run.add_argument('catalog')
    run.add_argument('sidecar')
    run.add_argument('--target', nargs=2, type=int, action='append', metavar=('SNAP', 'ID'))
    run.add_argument('--star-forming', action='store_true')
    join = commands.add_parser('merge')
    join.add_argument('sidecar')
    join.add_argument('catalog')
    join.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    if args.command == 'compute':
        counts = compute(args.base_path, args.catalog, args.sidecar,
                         targets=args.target, star_forming=args.star_forming)
        print(f'computed={counts[0]} skipped={counts[1]} failed={counts[2]}')
        return int(counts[2] > 0)
    print(f'{"merged" if args.apply else "preflight passed"}: {merge(args.sidecar, args.catalog, apply=args.apply)}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
