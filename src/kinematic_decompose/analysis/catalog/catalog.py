"""Flexible skew-t catalog entry points for TNG simulations.

Use ``run_traceback`` for a z=0 galaxy, ``batch_compute`` for independent
snapshots, and ``build_tree`` to write the optional tree table.
"""

import os
from datetime import datetime, timezone
from functools import cache
from pathlib import Path
from pickle import UnpicklingError
from uuid import uuid4

import h5py
import numpy as np
from pynbody import units
from scipy.integrate import quad

from ...PyTNG import illustris_python as il
from ..inner_cgm import LOCAL_COOLING_TABLE_DIR
from ..stellar_assembly import compute_stellar_assembly, read_in_ex_situ
from ..velocity_offset import measure_subhalovel_velocity_offset
from ._evolution import SNAPSHOTS, N_SNAPS_TOTAL, init_accumulators, init_evolution_arrays
from ._snapshot import compute_and_store, _store_inner_cgm
from ._storage import (
    TREE_DTYPE, _cached_payload_valid, _catalog_key_index, _check_catalog_schema,
    _repair_cached_catalogs,
    _set_traceback_complete, write_evolution_data,
)

__all__ = ['build_catalog', 'run_traceback', 'batch_compute', 'build_tree',
           'run_inner_cgm_batch', 'run_sb_batch', 'SNAPSHOTS']


def _snapshot_age_lookup(base_path):
    """Return a run-local cache of cosmic ages in Gyr, read from headers."""
    base_path = str(base_path)
    hubble_time = units.Unit('0.01 s Mpc km^-1').ratio('Gyr')

    @cache
    def age(snap):
        if snap == 0:
            return 0.0  # Start of the first assembly interval, not snapshot 0.
        header = il.groupcat.loadHeader(base_path, snap)
        matter = header['Omega0']
        vacuum = header['OmegaLambda']
        curvature = 1.0 - matter - vacuum
        integral, _ = quad(lambda a: np.sqrt(a / (matter + curvature * a + vacuum * a**3)),
                           0.0, header['Time'])
        return integral * hubble_time / header['HubbleParam']

    return age


def build_catalog(base_path, h5_path=None, *, z0_targets=(), snapshot_targets=(),
                  overwrite=False, fresh=False, stellar_assembly_dir=None,
                  cooling_table_dir=None, compute_inner_cgm=False):
    """Process main branches, then independent snapshots. Return batch counts.

    With no h5_path, write <run>_kinematic_catalog_flexible_ecut.h5 in the
    current directory, deriving the run name from the snapshot path.
    Snapshot ages for traceback are derived from the simulation headers.
    Pass stellar_assembly_dir to read trusted legacy assembly pickles.
    Set compute_inner_cgm=True to use the local cooling tables, or pass an
    explicit cooling_table_dir to enable the diagnostic with custom tables.
    """
    if h5_path is None:
        source = Path(base_path).resolve()
        run = source.parent.name if source.name == 'output' else source.name
        h5_path = Path(f'{run}_kinematic_catalog_flexible_ecut.h5')
    if compute_inner_cgm and cooling_table_dir is None:
        cooling_table_dir = LOCAL_COOLING_TABLE_DIR
    z0_targets = tuple(z0_targets)
    snapnum_to_age = _snapshot_age_lookup(base_path) if z0_targets else None
    if fresh:
        with h5py.File(h5_path, 'x', libver='latest') as h5:
            h5.attrs.update(
                run_id=os.environ.get('KD_CATALOG_RUN_ID') or uuid4().hex,
                started_utc=datetime.now(timezone.utc).isoformat(),
                fresh_output=True,
                potential_policy='rebuild_from_snapshot_star_gas_dm',
            )
    trace_errors = 0
    for subfind_id in z0_targets:
        if not _run_traceback(base_path, int(subfind_id), h5_path,
                             snapnum_to_age=snapnum_to_age, overwrite=overwrite,
                             stellar_assembly_dir=stellar_assembly_dir,
                             cooling_table_dir=cooling_table_dir, batch=True):
            trace_errors += 1
    if z0_targets:
        print(f"  Traceback failures: {trace_errors}/{len(z0_targets)}", flush=True)
    return batch_compute(base_path, snapshot_targets, h5_path, overwrite=overwrite,
                         cooling_table_dir=cooling_table_dir)


def load_sorted_tree(basePath, subID):
    tree = il.sublink.loadTree(basePath, snapNum=99, id=subID,
                               fields=['SubfindID', 'SnapNum'],
                               onlyMPB=True, onlyMDB=False,
                               treeName="SubLink_gal", cache=False)
    if tree is None:
        return []
    pairs = [(sn, id_) for sn, id_ in zip(tree['SnapNum'], tree['SubfindID'])
             if sn in SNAPSHOTS]
    pairs.sort(key=lambda x: x[0])
    return pairs


def run_traceback(base_path, z0_subID, h5_path, *, overwrite=False,
                  stellar_assembly_dir=None, cooling_table_dir=None):
    """Decompose a z=0 main branch, optionally using trusted assembly buckets."""
    return _run_traceback(base_path, z0_subID, h5_path,
                          snapnum_to_age=_snapshot_age_lookup(base_path), overwrite=overwrite,
                          stellar_assembly_dir=stellar_assembly_dir,
                          cooling_table_dir=cooling_table_dir)


def _record_traceback_failure(h5, z0_id, stage, error, *, snap=-1, subfind_id=-1):
    reason = f'{stage}: {type(error).__name__}: {error}'.replace('\x00', r'\x00')
    _set_traceback_complete(h5, 99, z0_id, False)
    h5[f'99/{z0_id}'].attrs.update(_traceback_failed_snap=int(snap),
                                   _traceback_failed_subfind_id=int(subfind_id),
                                   _traceback_error=reason)
    h5.flush()
    print(f"  Traceback incomplete: z0_subID={z0_id}, snap={snap}, subID={subfind_id}: {reason}",
          flush=True)
    return False


def _run_traceback(base_path, z0_subID, h5_path, *, snapnum_to_age, overwrite,
                   stellar_assembly_dir, cooling_table_dir, batch=False):
    basePath = str(base_path)

    with h5py.File(h5_path, 'a', libver='latest') as h5:
        _check_catalog_schema(h5)
        # The z=0 endpoint is known from the requested target. Check its cached
        # payload before loading the (potentially remote and slow) SubLink tree.
        z0_snapNum, z0_progenitorID = 99, int(z0_subID)
        z0_key = f"{z0_snapNum}/{z0_progenitorID}"
        z0_grp = h5.get(z0_key)

        cached_complete = (
            not overwrite and z0_grp is not None
            and z0_grp.attrs.get('_traceback_complete', False)
            and _cached_payload_valid(z0_grp)
            and all(f'evolution/star/{key}' in z0_grp
                    and z0_grp[f'evolution/star/{key}'].shape == (N_SNAPS_TOTAL,)
                    for key in ('mass', 'cumsum_sf', 'cumsum_ex_situ',
                                'formed_mass_fraction_source_snap'))
            and 'time_14' in h5 and h5['time_14'].shape == (N_SNAPS_TOTAL,)
        )
        if cached_complete:
            _repair_cached_catalogs(h5, z0_snapNum, z0_progenitorID, z0_grp)
            if cooling_table_dir is None:
                print(f"  ✓ z0_subID={z0_subID}: trace-back already complete, skipping")
                return True

        try:
            pairs = load_sorted_tree(basePath, z0_subID)
        except (OSError, ValueError, IndexError, KeyError) as error:
            if not batch:
                raise
            return _record_traceback_failure(h5, z0_subID, 'tree', error)
        if not pairs or pairs[-1] != (99, z0_subID):
            return _record_traceback_failure(h5, z0_subID, 'tree',
                                             ValueError('no matching snap 99 endpoint'))

        if cached_complete:
            for snap, sid in pairs:
                try:
                    _store_inner_cgm(h5[f'{snap}/{sid}'], basePath, snap, sid, cooling_table_dir)
                except (KeyError, ValueError) as error:
                    return _record_traceback_failure(h5, z0_subID, 'CGM', error,
                                                     snap=snap, subfind_id=sid)
            print(f"  ✓ z0_subID={z0_subID}: trace-back already complete, skipping")
            return True

        # Only unfinished targets need to read or compute stellar assembly.
        print(f"  [ASSEMBLY] z0_subID={z0_subID}", flush=True)
        try:
            if stellar_assembly_dir is None:
                iord_in, iord_ex = compute_stellar_assembly(basePath, int(z0_subID))
            else:
                iord_in, iord_ex = read_in_ex_situ(stellar_assembly_dir, z0_subID)
        except (OSError, ValueError, KeyError, EOFError, UnpicklingError) as error:
            if not batch:
                raise
            return _record_traceback_failure(h5, z0_subID, 'assembly', error)

        _set_traceback_complete(h5, z0_snapNum, z0_progenitorID, False)

        print(f"\n=== Trace-back: z0_subID={z0_subID}, "
              f"{len(pairs)} ancestors ===\n")

        snap_to_idx = {sn: i for i, sn in enumerate(SNAPSHOTS)}
        found_snaps = {sn for sn, _ in pairs}
        missing = [sn for sn in SNAPSHOTS if sn not in found_snaps]
        if missing:
            print(f"  missing from tree: snap {missing}")

        structures = ['star', 'bulge', 'halo', 'colddisk',
                       'warmdisk', 'counter_rotating_disk']
        evo = init_evolution_arrays(structures, N_SNAPS_TOTAL)
        accum = init_accumulators()
        last_full = 0

        for i_pair, (snapNum, progenitorID) in enumerate(pairs):
            print(f"\n  --- snap {snapNum}, subID={progenitorID} "
                  f"({i_pair + 1}/{len(pairs)}) ---")

            try:
                grp, _, last_full = compute_and_store(
                    h5, snapNum, progenitorID, basePath,
                    snapnum_to_age=snapnum_to_age,
                    overwrite=overwrite,
                    track_evolution=True,
                    evo=evo, accum=accum, evo_structures=structures,
                    i_pair=i_pair, pairs=pairs,
                    iord_in=iord_in, iord_ex=iord_ex,
                    snap_to_idx=snap_to_idx,
                    last_full_decomp_snap=last_full)
                _store_inner_cgm(grp, basePath, snapNum, progenitorID, cooling_table_dir,
                                 overwrite=overwrite)

            except (OSError, MemoryError):
                # Snapshot processing shares the catalog writer; do not mask I/O failures.
                raise
            except Exception as error:
                return _record_traceback_failure(h5, z0_subID, 'snapshot', error,
                                                 snap=snapNum, subfind_id=progenitorID)

        # Publish chain completion only after final evolution and time writes.
        z0_grp = h5.require_group(z0_key)
        z0_grp.attrs['_traceback_snap_count'] = len(pairs)
        evo_grp = z0_grp.require_group('evolution')
        write_evolution_data(evo_grp, evo, structures)

        times_14 = np.array([snapnum_to_age(sn) for sn in SNAPSHOTS], dtype=np.float32)
        ds = h5.require_dataset('time_14', shape=times_14.shape, dtype=times_14.dtype)
        ds[...] = times_14

        for key in ('_traceback_failed_snap', '_traceback_failed_subfind_id', '_traceback_error'):
            if key in z0_grp.attrs:
                del z0_grp.attrs[key]
        h5.flush()
        _set_traceback_complete(h5, z0_snapNum, z0_progenitorID, True)
        print(f"\n  ✓ z0_subID={z0_subID} complete! ({len(pairs)} snapshots)")
        return True


def build_tree(base_path, z0_subIDs, h5_path):
    """构建 tree 表"""
    basePath = str(base_path)

    all_rows = []
    for z0_subID in z0_subIDs:
        pairs = load_sorted_tree(basePath, z0_subID)
        for snapNum, progenitorID in pairs:
            all_rows.append((z0_subID, snapNum, progenitorID))
        print(f"  ✓ z0_subID={z0_subID}: {len(pairs)} ancestors")

    arr = np.array(all_rows, dtype=TREE_DTYPE)

    with h5py.File(h5_path, 'a') as h5:
        _check_catalog_schema(h5)
        if 'tree' in h5:
            del h5['tree']
        h5.create_dataset('tree', data=arr, chunks=True, compression='gzip')

    print(f"\n  ✓ Tree built! Total entries: {len(arr)}")


def batch_compute(base_path, targets, h5_path, *, overwrite=False, cooling_table_dir=None):
    """批量计算独立星系（不做 trace-back / evolution）。"""
    validated = []
    for t in targets:
        if isinstance(t, (list, tuple)) and len(t) == 2:
            s, sid = int(t[0]), int(t[1])
            if s in SNAPSHOTS:
                validated.append((s, sid))
            else:
                print(f"  ⚠ skip invalid snapNum={t[0]}, must be in {SNAPSHOTS}")
        else:
            print(f"  ⚠ skip invalid target: {t}")

    if not validated:
        print("No valid targets!")
        return 0, 0, 0

    n_total = len(validated)
    n_computed = n_skipped = n_errors = 0

    # Each object commits its payload and summary row before completion.
    # Row-key caches avoid a full index scan for every galaxy.
    with h5py.File(h5_path, 'a', libver='latest',
                   rdcc_nbytes=16 * 1024 * 1024) as h5:
        _check_catalog_schema(h5)

        for i, (snapNum, subfindID) in enumerate(validated):
            data_key = f"{snapNum}/{subfindID}"
            print(f"\n  [{i + 1}/{n_total}] {data_key}")
            try:
                if data_key in h5 and not overwrite:
                    grp = h5[data_key]
                    if _cached_payload_valid(grp):
                        _repair_cached_catalogs(h5, snapNum, subfindID, grp)
                        _store_inner_cgm(grp, str(base_path), snapNum, subfindID, cooling_table_dir)
                        method = grp.attrs.get('_method', 'full')
                        skipped = grp.attrs.get('_skipped', False)
                        status = 'skipped' if skipped else f'ok ({method})'
                        print(f"    ✓ already exists ({status})")
                        n_skipped += 1
                        continue
            except Exception as e:
                print(f"Wrong {subfindID}: {e}")
                n_errors += 1
                continue

            try:
                compute_and_store(h5, snapNum, subfindID, str(base_path),
                                  overwrite=overwrite,
                                  track_evolution=False)
                _store_inner_cgm(h5[data_key], str(base_path), snapNum, subfindID,
                                 cooling_table_dir, overwrite=overwrite)
                n_computed += 1
            except Exception as e:
                print(f"    ✗ ERROR: {e}")
                n_errors += 1
                import traceback
                traceback.print_exc()


    print("\n  === Batch done ===")
    print(f"      Computed: {n_computed}")
    print(f"      Skipped:  {n_skipped}")
    print(f"      Errors:   {n_errors}")
    return n_computed, n_skipped, n_errors


def _diagnostic_targets(h5, targets):
    ds = h5['catalog']
    available = [(int(row['snapNum']), int(row['subfindID'])) for row in ds[:]]
    if targets is None:
        return available
    requested = [(int(snap), int(subfind_id)) for snap, subfind_id in targets]
    missing = set(requested).difference(available)
    if missing:
        raise KeyError(f'Diagnostic targets have no /catalog rows: {sorted(missing)[:5]}')
    return list(dict.fromkeys(requested))


def run_inner_cgm_batch(base_path, h5_path, *, targets=None,
                        cooling_table_dir=None, overwrite=False):
    """Fill inner-CGM t_cool/t_ff catalog values independently of decomposition.

    Use as a separate single-writer pass after the core catalog run. Targets are
    ``(snapNum, subfindID)`` pairs; omitting them processes all summary rows.
    Returns ``(computed, skipped, errors)``.
    """
    cooling_table_dir = LOCAL_COOLING_TABLE_DIR if cooling_table_dir is None else cooling_table_dir
    computed = skipped = errors = 0
    with h5py.File(h5_path, 'a', libver='latest') as h5:
        _check_catalog_schema(h5)
        pairs = _diagnostic_targets(h5, targets)
        ds, index = h5['catalog'], _catalog_key_index(h5, h5['catalog'])[1]
        for snap, subfind_id in pairs:
            grp = h5.get(f'{snap}/{subfind_id}')
            if not isinstance(grp, h5py.Group):
                errors += 1
                continue
            if (not overwrite and grp.attrs.get('_inner_cgm_status') == 'complete'
                    and all(np.isfinite(ds[index[(snap, subfind_id)]][name])
                            for name in ('tcool_Myr', 'tff_Myr', 'tcool_tff'))):
                skipped += 1
                continue
            try:
                _store_inner_cgm(grp, str(base_path), snap, subfind_id,
                                 cooling_table_dir, overwrite=overwrite)
                if '_inner_cgm_error' in grp.attrs:
                    del grp.attrs['_inner_cgm_error']
                computed += 1
            except Exception as error:
                grp.attrs['_inner_cgm_status'] = 'failed'
                grp.attrs['_inner_cgm_error'] = f'{type(error).__name__}: {error}'
                h5.flush()
                errors += 1
    return computed, skipped, errors


def run_sb_batch(base_path, h5_path, *, targets=None, overwrite=False):
    """Fill provisional s_b values using SubhaloVel, independently of kinematics.

    Baryon velocity and the R90 circular-speed denominator use the existing
    20-kpc aperture convention; ``SubhaloVel`` is a global all-member reference.
    Returns ``(computed, skipped, errors)``. Run as a separate single-writer pass.
    """
    computed = skipped = errors = 0
    with h5py.File(h5_path, 'a', libver='latest') as h5:
        _check_catalog_schema(h5)
        pairs = _diagnostic_targets(h5, targets)
        ds, index = h5['catalog'], _catalog_key_index(h5, h5['catalog'])[1]
        for snap, subfind_id in pairs:
            grp = h5.get(f'{snap}/{subfind_id}')
            if not isinstance(grp, h5py.Group):
                errors += 1
                continue
            row_index = index[(snap, subfind_id)]
            if (not overwrite and grp.attrs.get('_s_b_status') in ('complete', 'invalid')
                    and grp.attrs.get('_s_b_method') == 'SubhaloVel_global_proxy'):
                skipped += 1
                continue
            try:
                result = measure_subhalovel_velocity_offset(
                    str(base_path), snap, subfind_id)
                value = result['s_b']
                if 's_b' in grp:
                    dataset = grp['s_b']
                    if not isinstance(dataset, h5py.Dataset) or dataset.shape != ():
                        raise ValueError(f'{grp.name}/s_b must be a scalar dataset')
                    dataset[()] = value
                else:
                    grp.create_dataset('s_b', data=value)
                grp.attrs['_s_b_status'] = 'complete' if result['valid'] else 'invalid'
                grp.attrs['_s_b_method'] = 'SubhaloVel_global_proxy'
                if '_s_b_error' in grp.attrs:
                    del grp.attrs['_s_b_error']
                if 'v_total' in result:
                    grp.attrs['_s_b_reference_velocity'] = result['v_total']
                row = ds[row_index]
                row['s_b'] = value
                ds[row_index] = row
                h5.flush()
                computed += 1
            except Exception as error:
                grp.attrs['_s_b_status'] = 'failed'
                grp.attrs['_s_b_error'] = f'{type(error).__name__}: {error}'
                h5.flush()
                errors += 1
    return computed, skipped, errors
