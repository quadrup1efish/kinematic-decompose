#!/usr/bin/env python3
"""Measure diagnostics on the historical main branches of z=0 centrals."""
import argparse
import json
import shutil
from pathlib import Path

FIELDS = ('s_b', 't_ff_Myr', 't_cool_Myr', 'tcool_tff', 'vmax', 'vvir')
DEFINITION = ('SubLink_gal main branches; central selection at z=0 only. '
              's_b: both velocities within 20 physical kpc of SubhaloPos; '
              'total is stars + gas + DM, normalized at stellar R90 within the aperture. '
              'Times: inner-CGM subhalo-member measurement at 0.1 host Rvir (TopHat200). '
              'vmax: SubhaloVmax; vvir: sqrt(G Mvir/Rvir) of instantaneous parent FoF '
              'using paired TopHat200 mass and radius; km/s.')


def log(message):
    print(message, flush=True)


def load_rows(path):
    with path.open() as f:
        meta = json.loads(next(f))
        rows = {}
        for line in f:
            r = json.loads(line)
            rows[tuple(r['key'])] = r
    return meta, rows


def aperture_offset(base, snap, sid, *, block_size=65536):
    """Measure matched-aperture s_b with one species/chunk active at a time."""
    import h5py
    import numpy as np
    from kinematic_decompose.PyTNG import illustris_python as il
    from kinematic_decompose.analysis.velocity_offset import G_KPC_KMS2_MSOL, _enclosing_radius

    base = str(base)
    sub = il.groupcat.loadSingle(base, snap, subhaloID=sid)
    with h5py.File(il.snapshot.snapPath(base, snap), 'r') as f:
        header = dict(f['Header'].attrs)
    interval = il.snapshot.getSnapOffsets(base, snap, sid, 'Subhalo')
    a, h, box = (float(header[k]) for k in ('Time', 'HubbleParam', 'BoxSize'))
    center = np.asarray(sub['SubhaloPos'], dtype=float)

    def blocks(family, with_velocity):
        fields = ['Coordinates'] + (['Masses'] if family != 1 else [])
        if with_velocity:
            fields.append('Velocities')
        start = int(interval['offsetType'][family])
        for lo in range(0, int(interval['lenType'][family]), block_size):
            subrange = dict(interval, offsetType=interval['offsetType'].copy(),
                            lenType=interval['lenType'].copy())
            subrange['offsetType'][family] = start + lo
            subrange['lenType'][family] = min(block_size, int(interval['lenType'][family])-lo)
            data = il.snapshot.loadSubset(base, snap, family, fields, subrange)
            pos = data['Coordinates'].astype(float) - center
            pos -= box * np.rint(pos / box)
            r = np.linalg.norm(pos, axis=1) * (a / h)
            m = (np.full(len(r), header['MassTable'][1], dtype=float) if family == 1
                 else np.asarray(data['Masses'], dtype=float))
            yield r, m, data.get('Velocities')

    chunks = [(r[keep], m[keep]) for r, m, _ in blocks(4, False)
              if (keep := r <= 20).any()]
    if not chunks:
        return np.nan
    radii, masses = (np.concatenate(parts) for parts in zip(*chunks))
    r90 = _enclosing_radius(radii, masses, fraction=0.9)
    del radii, masses, chunks
    if not np.isfinite(r90) or r90 <= 0:
        return np.nan
    enclosed = 0.0
    weight = np.zeros(2)
    momentum = np.zeros((2, 3))
    for family in (4, 0, 1):
        group = int(family == 1)
        for r, m, vel in blocks(family, True):
            if vel is None:
                raise ValueError('Missing particle velocities')
            keep = r <= 20
            weight[group] += m[keep].sum()
            momentum[group] += m[keep] @ vel[keep]
            enclosed += m[r <= r90].sum()
    if weight[0] <= 0 or enclosed <= 0:
        return np.nan
    dv = (momentum[0] / weight[0] - momentum.sum(axis=0) / weight.sum()) * np.sqrt(a)
    vc = np.sqrt(G_KPC_KMS2_MSOL * enclosed * (1e10 / h) / r90)
    return float(np.linalg.norm(dv) / vc)


def compute(args):
    import math
    from kinematic_decompose.PyTNG import illustris_python as il
    from kinematic_decompose.analysis.catalog.catalog import load_sorted_tree
    from kinematic_decompose.analysis.inner_cgm import measure_inner_cgm
    from kinematic_decompose.analysis.velocity_offset import G_KPC_KMS2_MSOL

    manifest = json.loads(args.targets.read_text())
    allowed = set(map(tuple, manifest['allowed_catalog_keys']))
    roots = manifest['z0_centrals']
    if args.limit_roots is not None:
        roots = roots[:args.limit_roots]
    meta = dict(source=manifest['source'], roots=roots, base=str(args.base.resolve()),
                cooling=str(args.cooling.resolve()), definition=DEFINITION)
    if not any(args.cooling.glob('z_*.hdf5')):
        raise SystemExit(f'No cooling tables in {args.cooling}')
    if args.results.exists():
        previous, done = load_rows(args.results)
        if previous != meta:
            raise SystemExit('Existing result metadata differs; use a separate output file')
    else:
        done = {}
        with args.results.open('x') as f:
            f.write(json.dumps(meta) + '\n')
    log(f'[1/2] Resolve {len(roots)} main branches')
    keys = set()
    for j, sid in enumerate(roots, 1):
        branch = load_sorted_tree(str(args.base), sid)
        if not any(int(s) == 99 and int(i) == sid for s, i in branch):
            raise RuntimeError(f'Missing z=0 endpoint in main branch for {sid}')
        keys.update((int(s), int(i)) for s, i in branch if (int(s), int(i)) in allowed)
        if j == 1 or j % 25 == 0 or j == len(roots):
            log(f'  branch {j}/{len(roots)}; {len(keys)} unique catalog keys')
    log(f'[2/2] {len(keys)} frames; {len(done)} previously recorded')
    errors = 0
    with args.results.open('a', buffering=1) as f:
        for j, (snap, sid) in enumerate(sorted(keys), 1):
            old = done.get((snap, sid))
            if old is not None and not (args.retry_errors and old['errors']):
                errors += bool(old['errors'])
                continue
            log(f'  [{j}/{len(keys)}] snap={snap} subID={sid}')
            values, failed = {}, {}
            try:
                sub = il.groupcat.loadSingle(str(args.base), snap, subhaloID=sid)
                values['vmax'] = float(sub['SubhaloVmax'])
                host = il.groupcat.loadSingle(str(args.base), snap, haloID=int(sub['SubhaloGrNr']))
                a = float(il.groupcat.loadHeader(str(args.base), snap)['Time'])
                m, r = float(host['Group_M_TopHat200']), float(host['Group_R_TopHat200'])
                if not all(math.isfinite(x) and x > 0 for x in (a, m, r)):
                    raise ValueError('Invalid TopHat200 mass, radius, or scale factor')
                values['vvir'] = math.sqrt(G_KPC_KMS2_MSOL * 1e10 * m / (a * r))
            except (OSError, ValueError, KeyError, RuntimeError, IndexError) as e:
                failed['velocity_catalog'] = str(e)
            try:
                values['s_b'] = aperture_offset(args.base, snap, sid)
            except (OSError, ValueError, KeyError, RuntimeError, IndexError) as e:
                failed['s_b'] = str(e)
            try:
                cgm = measure_inner_cgm(str(args.base), snap, sid, cooling_table_dir=args.cooling)
                values.update(t_ff_Myr=float(cgm.tff_Myr), t_cool_Myr=float(cgm.tcool_Myr),
                              tcool_tff=float(cgm.ratio))
            except (OSError, ValueError, KeyError, RuntimeError, IndexError) as e:
                failed['inner_cgm'] = str(e)
            vals = {k: (v if v is not None and math.isfinite(v) else None)
                    for k in FIELDS for v in [values.get(k)]}
            f.write(json.dumps(dict(key=[snap, sid], values=vals, errors=failed), allow_nan=False) + '\n')
            errors += bool(failed)
            log(f'  saved [{j}/{len(keys)}]; unavailable: {[k for k in FIELDS if vals[k] is None]}')
    log(f'Finished: {len(keys)} frames; {errors} frames with diagnostic exceptions; {args.results}')


def merge(args):
    import h5py
    import numpy as np

    meta, rows = load_rows(args.results)
    if not rows or args.catalog.name != meta['source'] or args.output.exists():
        raise SystemExit('Need nonempty results, matching source filename and a new output filename')
    if any(set(row['values']) != set(FIELDS) for row in rows.values()):
        raise SystemExit('Result fields do not match the TopHat200 diagnostics schema')
    if 'total' in meta and len(rows) != meta['total']:
        raise SystemExit('Results do not cover the declared target count')
    with h5py.File(args.catalog, 'r') as f:
        index_ds = f['catalog_v2']
        if not isinstance(index_ds, h5py.Dataset):
            raise SystemExit('/catalog_v2 is not a dataset')
        index = np.asarray(index_ds[:])
        allowed = set(zip(index['snapNum'], index['subfindID']))
        if 'diagnostics' in f or not rows.keys() <= allowed:
            raise SystemExit('Source already has diagnostics or results contain unknown keys')
    dtype = [('snapNum', 'i4'), ('subfindID', 'i8')] + [(k, 'f8') for k in FIELDS]
    data = np.array([(*key, *(row['values'][k] if row['values'][k] is not None else np.nan
                               for k in FIELDS)) for key, row in sorted(rows.items())], dtype=dtype)
    shutil.copy2(args.catalog, args.output)
    with h5py.File(args.output, 'r+') as f:
        ds = f.create_dataset('diagnostics', data=data, compression='gzip')
        ds.attrs['definition'] = meta['definition']
        ds.attrs['source_catalog'] = meta['source']
        ds.attrs['z0_root_count'] = len(meta['roots'])
    with h5py.File(args.output, 'r') as f:
        ds = f['diagnostics']
        if not isinstance(ds, h5py.Dataset):
            raise RuntimeError('Diagnostics dataset was not written')
        actual = np.asarray(ds[:])
        for col in ('snapNum', 'subfindID', *FIELDS):
            np.testing.assert_array_equal(actual[col], data[col])
    log(f'Verified {len(data)} diagnostic rows in {args.output}; source unchanged')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('compute')
    for k in ('base', 'targets', 'cooling', 'results'):
        run.add_argument('--' + k, type=Path, required=True)
    run.add_argument('--limit-roots', type=int)
    run.add_argument('--retry-errors', action='store_true')
    join = sub.add_parser('merge')
    for k in ('catalog', 'results', 'output'):
        join.add_argument('--' + k, type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'compute':
        if args.limit_roots is not None and args.limit_roots < 1:
            parser.error('--limit-roots must be positive')
        compute(args)
    else:
        merge(args)


if __name__ == '__main__':
    main()
