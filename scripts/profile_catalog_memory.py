"""Single-frame memory benchmark. Synthetic assembly IDs and optional repeated
particle data are for memory measurements only. Never writes a science catalog.

Run as a standalone process on macOS or Linux. Example for TNG50-1:
python scripts/profile_catalog_memory.py ~/sims.TNG/TNG50-1/output 307486 \
    --counts 35070000 65380000 17285000
"""
import argparse
import ctypes
import json
import os
import resource
import sys
import tempfile
import threading
import time
from pathlib import Path


def memory_reader():
    if sys.platform == 'darwin':
        usage = ctypes.CDLL(None).proc_pid_rusage
        buf = (ctypes.c_uint64 * 64)()

        def read():
            if usage(os.getpid(), 2, ctypes.byref(buf)):
                raise RuntimeError('proc_pid_rusage failed')
            return buf[8], buf[9]  # rusage_info_v2 resident size and physical footprint
    else:
        def read():
            pages = int(Path('/proc/self/statm').read_text().split()[1])
            return pages * os.sysconf('SC_PAGE_SIZE'), 0
    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('subid', type=int)
    parser.add_argument('--counts', type=int, nargs=3, metavar=('GAS', 'DM', 'STAR'))
    parser.add_argument('--limit-gb', type=float, default=10., help='sampled watchdog, not a hard limit')
    args = parser.parse_args()
    path = str(args.output.resolve())
    read = memory_reader()
    read()
    stage = 'imports'
    start = time.monotonic()
    peaks = {}
    stop = threading.Event()

    def monitor():
        while not stop.wait(.02):
            key = stage
            rss, footprint = read()
            row = peaks.setdefault(key, [0, 0])
            row[0] = max(row[0], rss)
            row[1] = max(row[1], footprint)
            if max(row) > args.limit_gb * 1e9:
                print('Sampled limit exceeded', key, peaks, flush=True)
                os._exit(2)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    import h5py
    import numpy as np
    from kinematic_decompose import pipeline
    from kinematic_decompose.PyTNG.illustris_python import snapshot as io
    from kinematic_decompose.analysis.catalog import _snapshot, _evolution, catalog

    def mark(key):
        nonlocal stage
        print(round(time.monotonic() - start, 2), stage, peaks.get(stage), '->', key, flush=True)
        stage = key

    def instrument(module, name, key):
        original = getattr(module, name)

        def call(*a, **kw):
            mark(key)
            return original(*a, **kw)
        setattr(module, name, call)

    instrument(pipeline, 'construct_galaxy_potential_model', 'gravity')
    instrument(pipeline, 'calculate_kinematic_param', 'kinematics')
    instrument(_snapshot, 'train_auto_gaussian_mixture_model', 'gmm')
    instrument(_snapshot, 'save_structure_properties', 'structure')
    instrument(_snapshot, 'write_snapshot_data', 'write')
    instrument(_snapshot, '_run_evolution_step', 'evolution')
    instrument(_snapshot, '_commit_snapshot', 'commit')

    if args.counts:
        counts = dict(zip(('gas', 'dm', 'star'), args.counts))
        offsets, subset = io.getSnapOffsets, io.loadSubset

        def resized_offsets(**kwargs):
            result = offsets(**kwargs)
            result['lenType'][[0, 1, 4]] = args.counts
            return result

        def repeated(base, sn, family, fields, sub, **kw):
            data = subset(base, sn, family, fields, offsets(base, sn, args.subid, 'Subhalo'), **kw)
            n = counts[family]
            for field in fields:
                x = data.pop(field)
                a = np.empty((n,) + x.shape[1:], dtype=x.dtype)
                for i in range(0, n, len(x)):
                    a[i:i+len(x)] = x[:min(n-i, len(x))]
                    if field == 'ParticleIDs':
                        a[i:i+len(x)] += np.uint64(i // len(x)) * np.uint64(10**13)
                data[field] = a
            data['count'] = n
            return data
        io.getSnapOffsets, io.loadSubset = resized_offsets, repeated

    ins, ex = ([[] for _ in range(100)] for _ in range(2))
    original_load = _snapshot.Snapshot.load_particle

    def load(snap, *a, **kw):
        original_load(snap, *a, **kw)
        ids = np.asarray(snap.s['iord'])
        ins[99], ex[99] = ids[::2].copy(), ids[1::2].copy()
        print('gas, dm, star', len(snap.g), len(snap.dm), len(snap.s), flush=True)
        mark('prepare')
    _snapshot.Snapshot.load_particle = load
    structures = ['star', 'bulge', 'halo', 'colddisk', 'warmdisk', 'counter_rotating_disk']
    mark('load')
    with tempfile.TemporaryFile() as tmp, h5py.File(tmp, 'w') as h5:
        group, _, _ = _snapshot.compute_and_store(
            h5, 99, args.subid, path, track_evolution=True,
            evo=_evolution.init_evolution_arrays(structures, _evolution.N_SNAPS_TOTAL),
            accum=_evolution.init_accumulators(), evo_structures=structures,
            i_pair=0, pairs=[(99, args.subid)], iord_in=ins, iord_ex=ex,
            snap_to_idx={99: 0}, snapnum_to_age=catalog._snapshot_age_lookup(path))
        print('Stellar mass', float(group.attrs['_stellar_mass']), 'synthetic assembly',
              'repeated particles' if args.counts else 'original particles')
    stop.set()
    thread.join()
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(dict(peak_rss_bytes=maximum * (1 if sys.platform == 'darwin' else 1024),
                          stage_rss_and_footprint_bytes=peaks)))


if __name__ == '__main__':
    main()
