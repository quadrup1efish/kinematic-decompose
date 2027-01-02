"""Snapshot indexing and in-memory evolution accumulation."""

from array import array

import numpy as np

from ..sfh import get_sfr
from ._decomposition import _SHAPE_LABELS
from ._storage import write_evolution_data


_LABEL_CODES = {name: i for i, name in enumerate(_SHAPE_LABELS)}
_SNAP_PARAMS = ['krot', 'beta', 'r50', 'R50', 'z50', 't50',
                'v_circ', 'v_rot', 'vel_disp', 'Mdyn', 'shape']
SNAPSHOTS = (13, 17, 21, 25, 33, 40, 50, 59, 67, 72, 78, 84, 91, 99)
N_SNAPS_TOTAL = len(SNAPSHOTS)


def flatten_iord(iord_list, start, end):
    """将 iord_list[start:end] 展平为一个 int64 数组。
    iord_list 按 snapNum 索引，每项是该 snap 的 iord 列表。
    """
    if start > end or start < 0:
        return np.array([], dtype=np.int64)
    buckets = iord_list[start:end]
    result = np.empty(sum(map(len, buckets)), dtype=np.int64)
    offset = 0
    for bucket in buckets:
        result[offset:offset + len(bucket)] = bucket
        offset += len(bucket)
    return result


def assembly_window(iord_list, previous_snap, current_snap):
    """Select buckets in (previous_snap, current_snap], including 0 at the start."""
    return flatten_iord(iord_list, previous_snap + 1 if previous_snap else 0, current_snap + 1)


def trace_sfh_edges(h5, snapnum_to_age):
    """Preserve interior bins and extend the final edge to the endpoint age."""
    if 'time_140' not in h5:
        edges = np.linspace(0, 13.8, 138)
        if snapnum_to_age is not None:
            end = np.nextafter(np.float32(snapnum_to_age(99)), np.float32(np.inf))
            edges[-1] = max(edges[-1], float(end))
        h5.create_dataset('time_140', data=edges)
    return h5['time_140'][:]


def init_evolution_arrays(structures, n_snap):
    """初始化 evolution 累积数组"""
    evo = {}
    for s in structures:
        evo[s] = {
            'mass':           np.full(n_snap, np.nan, dtype=np.float32),
            'cumsum_sf':      np.full(n_snap, np.nan, dtype=np.float32),
            'cumsum_ex_situ': np.full(n_snap, np.nan, dtype=np.float32),
            'SFR': None,
        }
        for key in _SNAP_PARAMS:
            evo[s][key] = np.full(n_snap, np.nan, dtype=np.float32)

    for s in ['bulge', 'halo']:
        for f in ['from_disk', 'from_colddisk', 'from_warmdisk']:
            evo[s][f] = np.full(n_snap, np.nan, dtype=np.float32)
    for s in ['colddisk', 'warmdisk', 'star']:
        evo[s]['AM'] = np.full((n_snap, 3), np.nan, dtype=np.float32)
    evo['warmdisk']['from_colddisk'] = np.full(n_snap, np.nan, dtype=np.float32)
    evo['star']['formed_mass_fraction_source_snap'] = np.full(n_snap, -1, dtype=np.int32)
    for s in structures:
        if s != 'star':
            evo[s]['formed_mass_fraction_backfill'] = np.full(n_snap, np.nan, dtype=np.float32)
    return evo


def init_accumulators():
    """初始化 accum 累积器"""
    return {
        'born': {
            'disk': array('Q'),
            'colddisk': array('Q'), 'warmdisk': array('Q'),
        },
        'sf_all': array('Q'),
        'sf_spheroid': array('Q'),
        'sf_disk': array('Q'),
        'ex_all': array('Q'),
        'pending_formed_mass_backfill': [],
    }


def _write_snap_params_to_evo(evo, structure_dict, idx, n_snaps, structures):
    """把 snapshot 属性写入 evo 数组对应 idx"""
    for s in structures:
        for key in _SNAP_PARAMS:
            val = np.asarray(structure_dict[s][key])
            if val.ndim == 0:
                evo[s][key][idx] = val.item()
            else:
                D = val.shape[0]
                if evo[s][key].ndim == 1:
                    evo[s][key] = np.full((n_snaps, D), np.nan, dtype=np.float32)
                evo[s][key][idx, :] = val


def _find_prev_snap_in_pairs(pairs, current_i):
    """返回 pairs 中前一个 snapNum（首项返回 0）"""
    return pairs[current_i - 1][0] if current_i > 0 else 0


def _extend_ids(target, ids):
    """Append contiguous particle IDs without boxing every ID as a Python int."""
    if isinstance(target, array) and target.typecode == 'Q':
        target.frombytes(memoryview(np.ascontiguousarray(ids, dtype=np.uint64)).cast('B'))
    else:
        target.extend(ids)


def _membership(ids):
    """Sort stellar IDs once per frame. Pools may overlap or contain repeats."""
    order = np.argsort(ids)
    ordered = ids[order]
    unique = not np.any(ordered[1:] == ordered[:-1])

    def contains(pool, *, add=None):
        # Current-frame selections already are membership masks for unique IDs.
        if add is not None:
            history = len(pool)
            _extend_ids(pool, ids[add])
            if unique:
                if history:
                    add |= contains(np.asarray(pool, dtype=np.uint64)[:history])
                return add

        keys = np.sort(np.asarray(pool, dtype=np.uint64))
        mask = np.zeros(len(ids), dtype=bool)
        if len(keys):
            for start in range(0, len(ids), 262144):
                sl = slice(start, start + 262144)
                pos = np.searchsorted(keys, ordered[sl])
                np.minimum(pos, len(keys) - 1, out=pos)
                mask[order[sl]] = keys[pos] == ordered[sl]
        return mask

    return contains


def record_step(evo, galaxy, accum, idx, structures,
                flat_iord_in_full, flat_iord_ex, last_snap,
                flat_iord_in_incr=None,
                snap_to_idx=None, snapNums_list=None, iord_in=None, *, snapnum_to_age, sfh_edges=None, faceon_eta=None):
    """
    将一次完整的运动学分解结果写入 evo。

    参数
    ----
    flat_iord_in_full : 自上次 full-decomp 以来所有 in-situ 恒星 ID
                        （用于组件 SFR / accum / cumsum_sf）
    flat_iord_in_incr : 仅当前 (last_snap, snapNum] 区间的 in-situ ID
                        （用于 evo['star']['SFR']，避免与 trace 模式重复）
    last_snap :         前一个分析的 snapNum（用于 born 分类）
    """
    if flat_iord_in_incr is None:
        flat_iord_in_incr = flat_iord_in_full

    stars = galaxy.star
    ids = np.asarray(stars['iord'], dtype=np.uint64)
    mass = np.asarray(stars['mass'])
    initial = np.asarray(stars['GFM_InitialMass'])
    tform = np.asarray(stars['tform'])
    eta = np.asarray(stars['jzojc']) if faceon_eta is None else faceon_eta
    labels = np.asarray(stars['label']) if 'label' in stars else None

    def component(name):
        if labels is None or name not in _LABEL_CODES:
            return np.isin(ids, getattr(galaxy, name)['iord'])
        return labels == _LABEL_CODES[name]

    contains = _membership(ids)
    in_full = contains(flat_iord_in_full)
    in_incr = in_full if flat_iord_in_incr is flat_iord_in_full else contains(flat_iord_in_incr)
    disk = component('colddisk') | component('warmdisk')
    spheroid = component('bulge') | component('halo')
    born = accum['born']
    _extend_ids(accum['ex_all'], flat_iord_ex)
    # The stellar pool includes even stars outside the disk and spheroid.
    sf_all = in_full
    if len(accum['sf_all']):
        sf_all = contains(accum['sf_all']) | in_full
    _extend_ids(accum['sf_all'], flat_iord_in_full)
    sf_sphe = contains(accum['sf_spheroid'], add=spheroid & in_full)
    sf_disk = contains(accum['sf_disk'], add=disk & in_full)
    del spheroid
    ex_all = contains(accum['ex_all'])
    valid_time = (tform > 0) & (tform < 14)
    for s in structures:
        members = slice(None) if s == 'star' else component(s)
        evo[s]['mass'][idx] = mass[members].sum()
        selected = (in_incr if s == 'star' else in_full) & valid_time
        if s != 'star':
            selected &= members
        _, sfr_s = get_sfr(initial[selected], tform[selected],
                           bins=137 if sfh_edges is None else sfh_edges)
        evo[s]['SFR'] = sfr_s if evo[s]['SFR'] is None else evo[s]['SFR'] + sfr_s
        eligible, external = sf_all, ex_all
        if s != 'star':
            pool = sf_sphe if s in ('bulge', 'halo') else sf_disk
            eligible, external = pool & members, ex_all & members
        evo[s]['cumsum_sf'][idx] = initial[eligible].sum()
        evo[s]['cumsum_ex_situ'][idx] = mass[external].sum()

    # Earlier trace frames use the current component and its historical pool.
    if snap_to_idx is not None and snapNums_list is not None and iord_in is not None:
        for earlier_idx in range(idx):
            missing = [s for s in structures if s != 'star'
                       and np.isnan(evo[s]['cumsum_sf'][earlier_idx])]
            if not missing:
                continue
            earlier_snap = snapNums_list[earlier_idx]
            earlier = contains(assembly_window(iord_in, 0, earlier_snap)) if earlier_snap > 0 else False
            for s in missing:
                pool = sf_sphe if s in ('bulge', 'halo') else sf_disk
                evo[s]['cumsum_sf'][earlier_idx] = initial[component(s) & pool & earlier].sum()

    recent = tform > snapnum_to_age(last_snap)
    for src, cut in [('disk', .5), ('colddisk', .85), ('warmdisk', .5)]:
        members = disk if src == 'disk' else component(src)
        origin = contains(born[src], add=members & recent & (eta > cut))
        for s in ('bulge', 'halo'):
            if s in structures:
                evo[s][f'from_{src}'][idx] = mass[component(s) & origin & (eta < .5)].sum()
        if src == 'colddisk' and 'warmdisk' in structures:
            evo['warmdisk']['from_colddisk'][idx] = mass[component('warmdisk') & origin & (eta < .85)].sum()

    return accum


def _backfill_formed_mass_fractions(evo, galaxy, accum, structures, snap_num,
                                    iord_in, snap_to_idx, snapnum_to_age):
    """Use one full frame's in-situ cohort for each unresolved earlier frame."""
    pending = accum['pending_formed_mass_backfill']
    if not pending:
        return
    targets = [(snap_to_idx[snap], snapnum_to_age(snap)) for snap in pending]
    pending.clear()
    # This is an independent cohort selection, not the incremental SFR window.
    in_situ = assembly_window(iord_in, 0, snap_num)

    stars = galaxy.star
    labels = np.asarray(stars['label']) if 'label' in stars else None
    cohort = _membership(np.asarray(stars['iord'], dtype=np.uint64))(in_situ)

    def formed_mass(name):
        obj, selected = stars, cohort
        if name != 'star':
            if labels is not None and name in _LABEL_CODES:
                selected = cohort & (labels == _LABEL_CODES[name])
            else:
                obj = getattr(galaxy, name)
                selected = np.isin(obj['iord'], in_situ)
        tform = obj['tform'][selected]
        mass = obj['GFM_InitialMass'][selected]
        return np.array([np.sum(mass[(tform > 0) & (tform <= age)], dtype=np.float64)
                         for _, age in targets])

    denominator = formed_mass('star')
    valid = np.isfinite(denominator) & (denominator > 0)
    if not valid.any():
        return
    indices = np.array([idx for idx, _ in targets])[valid]
    for s in structures:
        if s != 'star':
            numerator = formed_mass(s)[valid]
            evo[s]['formed_mass_fraction_backfill'][indices] = numerator / denominator[valid]
    evo['star']['formed_mass_fraction_source_snap'][indices] = snap_num


def _run_evolution_step(h5, data_grp, snap, galaxy, structure_dict,
                         evo, accum, evo_structures, i_pair, pairs,
                         iord_in, iord_ex, snap_to_idx, snapNum,
                         last_full_decomp_snap=0, *, snapnum_to_age, faceon_eta=None):
    """完整分解模式下的 evolution 写入"""
    idx = snap_to_idx[snapNum]

    # AM 写入
    evo['star']['AM'][idx] = galaxy.s.AM
    evo['colddisk']['AM'][idx] = galaxy.colddisk.AM
    evo['warmdisk']['AM'][idx] = galaxy.warmdisk.AM

    _write_snap_params_to_evo(evo, structure_dict, idx,
                              N_SNAPS_TOTAL, evo_structures)

    # ★ 关键：flat_in_full = 自上次 full 分解以来的所有 in-situ 星
    #   第一个 full 分解时 last_full_decomp_snap=0 → 覆盖 [0:snapNum]
    flat_in_full = assembly_window(iord_in, last_full_decomp_snap, snapNum)

    # flat_in_incr = 仅当前区间（用于 evo['star']['SFR']，避免重复）
    last_snap = _find_prev_snap_in_pairs(pairs, i_pair)
    flat_in_incr = (flat_in_full if last_snap == last_full_decomp_snap else
                    assembly_window(iord_in, last_snap, snapNum))

    flat_ex = assembly_window(iord_ex, last_snap, snapNum)

    record_step(evo, galaxy, accum, idx, evo_structures,
                flat_in_full, flat_ex, last_snap,
                flat_iord_in_incr=flat_in_incr,
                snap_to_idx=snap_to_idx,
                snapNums_list=SNAPSHOTS,
                iord_in=iord_in, snapnum_to_age=snapnum_to_age,
                sfh_edges=trace_sfh_edges(h5, snapnum_to_age), faceon_eta=faceon_eta)

    _backfill_formed_mass_fractions(evo, galaxy, accum, evo_structures,
                                    snapNum, iord_in, snap_to_idx, snapnum_to_age)
    evo_grp = data_grp.require_group('evolution')
    write_evolution_data(evo_grp, evo, evo_structures)
