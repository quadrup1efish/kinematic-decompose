# Flexible skew-t catalog

From a research script:

```python
from kinematic_decompose.analysis.catalog import build_catalog

counts = build_catalog(
    '/data/TNG50-1/output',
    z0_targets=[433289],
    snapshot_targets=[(84, 1234), (99, 433289)],
    stellar_assembly_dir='/data/TNG50-1/stellar_assembly',
    fresh=True,
)
```
Replace the example IDs and paths with your targets. By default, the example writes `TNG50-1_kinematic_catalog_flexible_ecut.h5` in the current directory. Pass `h5_path` explicitly to choose a different name or location; the parent directory must exist. Set `fresh=False` (the default) to resume; `fresh=True` refuses to replace an existing file. `overwrite=True` recomputes selected objects. `counts` is `(computed, skipped, errors)` for independent snapshots. A failed main branch remains incomplete; the combined runner reports trace failures separately and continues with the remaining targets. In `99/<z0_subfind_id>`, `_traceback_error` records the latest failure stage and reason, and `_traceback_failed_snap` and `_traceback_failed_subfind_id` identify the failed frame (`-1` when no frame was reached). A successful retry clears these fields. Shared output errors still propagate. `run_traceback` handles one main branch. `build_tree(base_path, z0_targets, h5_path)` writes the optional tree table.

Traceback derives cosmic ages (Gyr) from the TNG group catalog headers and reuses them across targets in one call. By default, each traceback computes origin IDs in memory using group catalog Header scale factors. To reuse existing results, pass `stellar_assembly_dir` to `build_catalog` or `run_traceback`. This reads `<z0_subfind_id>_stellar_assembly.pkl` from that directory without rewriting it. Only use trusted pickle files from the same simulation run. A missing cache is reported as a failed target in a batch (and raises in a direct `run_traceback` call); it is not silently recomputed. Completed, valid traces pass the HDF5 completion check before any assembly data are read or computed. Independent snapshot targets do not use this option.

Both main-branch tracing and independent targets use the 14-snapshot grid `(13, 17, 21, 25, 33, 40, 50, 59, 67, 72, 78, 84, 91, 99)`. New trace catalogs store the corresponding cosmic ages in `/time_14`; the SFH bin edges remain in `/time_140`. Use a new output file rather than appending to a 12-snapshot trace catalog. The existing 1,000-stellar-particle threshold still determines whether a snapshot gets a full decomposition or only a lightweight SFH.

For a nonempty lightweight frame, the next full decomposition backfills `evolution/<component>/formed_mass_fraction_backfill`. At the earlier frame's cosmic age, it divides the initial mass formed by that age in the component by the initial mass formed by that age in all stars of the **same in-situ cohort** present in the full frame. Component labels come from that full frame, not from the earlier frame or from birth. Sum the cold and warm fractions for the disk. The arrays align with `/time_14`; `evolution/star/formed_mass_fraction_source_snap` records the reference snapshot (`-1` if not backfilled). Missing frames or frames without a usable later cohort stay `NaN`. This does not change snapshot `mass`, SFR, or `cumsum_sf`.

## Reading the implementation

New snapshot entries also store `/<snap>/<subfind_id>/vmax` and `v200c` in km/s. `vmax` is TNG's `SubhaloVmax`; `v200c` is derived from `Group_M_Crit200` and the physical `Group_R_Crit200` of the parent FoF group identified by `SubhaloGrNr`. For satellites the denominator still refers to the parent FoF group. Compute the ratio from the two scalars; undefined values are stored as `NaN`. Existing completed entries are not backfilled on a cache hit.

On TNG Lab, pass `stellar_assembly_dir=Path(f"/home/tnguser/gsf/output/{run}/stellar_assembly")` (import `Path` from `pathlib`). The library does not assume a server-specific default.

New full decompositions compute global mass-weighted `shape` from grouped stellar second moments and set `_shape_status=computed`. Each `shape` stores three descending unit-product axes, or three `NaN` values when undefined. Lightweight trace snapshots set `_shape_status=not_applicable`. Existing completed entries, including entries previously marked `pending_recompute`, are not backfilled on a cache hit. For standalone measurements on a particle view, use `.get_shape('global')` or `.get_shape('reduced')`; the latter iterates ellipsoidal radius weights and is not the catalog default.

The main pass leaves `s_b` as `NaN` with `_s_b_status=pending`. After the catalog is closed by its sole writer, `run_sb_batch(base_path, h5_path, targets=[(snapNum, subfindID), ...])` independently fills it using the baryon velocity inside 20 physical kpc and catalog `SubhaloVel` as the total-velocity reference. This is an explicitly provisional global-reference proxy: `SubhaloVel` is not aperture-matched. The output stores `_s_b_method=SubhaloVel_global_proxy`; future aperture-specific variants such as `s_b_20kpc` are not currently computed. The batch updates both the per-snapshot scalar and `/catalog`, resumes completed entries, and returns `(computed, skipped, errors)`.

Inner-CGM timescales are also available as an independent pass: `run_inner_cgm_batch(base_path, h5_path, targets=[...])` fills `tcool_Myr`, `tff_Myr`, and `tcool_tff` without rerunning the kinematic decomposition. It measures at `0.1 Rvir` using the host's Bryan–Norman `Group_R_TopHat200` / `Group_M_TopHat200`, centered on `GroupPos` and using only the target Subfind members. A targeted refresh does not reuse the old `R200c` cache; if the new measurement fails, the incompatible times are not retained. `v200c` itself is unchanged. Omit `targets` to process all `/catalog` rows. Run either batch only when no other process is writing the same HDF5 file.

The default inner-CGM calculation downloads only the Wiersma HDF5 tables needed for each redshift (one exact match or two neighbors, about 4.52 MiB each). Files come from repository revision `b37cb40e`, are SHA-256 checked, and are reused in `$XDG_CACHE_HOME/kinematic-decompose/wiersma` (default `~/.cache/kinematic-decompose/wiersma`). Ordinary decomposition needs no download. For offline runs, pass `cooling_table_dir` pointing to a separate local table directory with the required redshift coverage.

1. `catalog/catalog.py`: run order, reuse checks and batch entry points. `__init__.py` only exports the public API.
2. `_snapshot.py`: choose full decomposition or lightweight SFH and connect results to storage.
3. `_decomposition.py`: skew-t energy cut, GMM, and component properties. Lightweight snapshot measurements use `analysis/sfh_trace.py` instead.
4. `_evolution.py`: particle-ID windows, cumulative histories and the simulation-frame angular momenta.
5. `_storage.py`: snapshot groups, catalog row layouts, and completion markers.

## Compatibility and limits

New files have one summary table, `/catalog`, keyed by `(snapNum, subfindID)`. It includes processing status, host ID and central status, particle counts, component masses, `krot`, `r50`, velocities, `s_b`, and the three CGM scalars. Missing CGM results are `NaN`; CGM quality attributes remain in the snapshot's `inner_cgm` group. Use a new output path for legacy files; they are not migrated in place.

Full entries retain `potential_ini`, GMM parameters, and `eoemin_distribution/fit_density` with scalar `first_center` and `bin_width` attributes. No per-star ID or label arrays are stored. Assembly increments use `(previous_snapshot, current_snapshot]` (the first window starts at bucket 0), with separate windows for total and component SFHs. SFHs still bin by stellar formation time, not by the assembly bucket. The rightmost SFH edge covers the cosmic age at snapshot 99; interior bin edges are unchanged. Use a fresh output to recompute histories written with the old right-exclusive windows. Full recomputations rebuild potentials. If the skew-t estimator returns `None`, the catalog uses the legacy 1 kpc potential-based cut (sampled on the softening-limited radius grid) and records `_ecut_method=potential_1kpc_fallback`.

The library writes the existing HDF5 directly and is not crash-atomic; use one writer and a separate output path for validation. Mocked integration tests do not establish numerical agreement on real TNG galaxies. Thread limits and target-file parsing belong in the calling research script, not import-time library code.

## Single-frame memory benchmark

Run each command in a fresh process from the repository root with the current native extension built. The argument order for `--counts` is gas, dark matter, stars.

```sh
python scripts/profile_catalog_memory.py ~/sims.TNG/TNG50-1/output 307486
python scripts/profile_catalog_memory.py ~/sims.TNG/TNG50-1/output 307486 --counts 35070000 65380000 17285000
python scripts/profile_catalog_memory.py ~/sims.TNG/TNG50-1/output 307486 --counts 46605414 74085375 17285000
```

The benchmark runs the snapshot-99 catalog worker with evolution enabled and writes to a temporary HDF5 file. It alternates stellar IDs between two synthetic assembly buckets. With explicit counts it repeats each family's data and offsets the copied IDs. These runs measure memory only. They exclude real merger-tree reconstruction, earlier-frame history, optional CGM diagnostics and concurrent workers. Repeated values can change compressibility, sorting costs and the fitted mixture.

The last line reports the process RSS high-water mark and per-stage samples in bytes. Stage pairs contain RSS and macOS physical footprint (zero in the second field on Linux). Sampling is nominally every 20 ms and can miss short peaks, particularly during native code holding the GIL. The 10 GB watchdog uses decimal GB and checks sampled values only. A scheduler or cgroup can account for additional memory such as file cache.

The larger stress case combines independent particle-count maxima. Among 5,688,113 TNG50-1 snapshot-99 catalog entries, the subset with stellar SubhaloMassType below 1e12 solar masses had maxima of 46,605,414 gas cells, 74,085,375 DM particles and 14,193,408 PartType4 entries. The stress test uses 17,285,000 PartType4 entries to reach approximately 1.011e12 solar masses with the repeated source. These maxima describe this snapshot only.

Historical Apple Silicon measurements before the switch to unrestricted order-4 harmonics, in decimal GB. The RSS column uses the process high-water mark. The footprint column uses the largest 20 ms sample. Memory compression and other activity can cause RSS to decrease with larger inputs.

| Input | Peak RSS | Peak footprint | Time to commit (s) |
|---|---:|---:|---:|
| Original particles | 2.59 | 0.95 | 64 |
| Repeated, 117.735 million | 7.51 | 7.86 | 256 |
| Repeated, 137.976 million | 6.32 | 8.65 | 243 |

For the largest case the sampled footprints were 4.58 GB for gravity, 6.93 GB for kinematics, 8.65 GB for GMM and classification, 8.54 GB for structure measurement including frame restoration, and 7.16 GB for evolution. The separate write interval was shorter than the sampling interval. The runs completed with numerical warnings involving divisions and empty slices. The measurements do not validate the physical outputs of the synthetic samples.

### Unrestricted order-4 benchmark

The current model uses symmetry `n` and order 4 for all three families. The table reports one local Apple Silicon run per configuration with a single catalog worker. Times are in seconds from startup to the commit stage, with separate durations for building the potential and computing kinematics. RSS is the process high-water mark. A separate process sampled physical footprint every 20 ms to capture allocations during native calls. Both memory columns use decimal GB. The historical in-process samples above may have missed peaks.

| Particles (millions) | Model | Evaluation threads | Gravity | Kinematics | To commit | Peak RSS | Peak footprint |
|---:|---|---:|---:|---:|---:|---:|---:|
| 11.675 original | n4 | 1 | 2.92 | 5.54 | 20.72 | 2.27 | 0.92 |
| 117.735 repeated | n4 | 1 | 28.56 | 19.30 | 87.45 | 7.43 | 7.65 |
| 137.976 repeated | old s0/a4/n4 | 1 | 14.37 | 9.21 | 63.95 | 7.35 | 9.62 |
| 137.976 repeated | n4 before streaming | 1 | 57.87 | 19.81 | 122.72 | 8.05 | unavailable |
| 137.976 repeated | n4 | 1 | 34.04 | 19.47 | 93.92 | 7.44 | 8.73 |
| 137.976 repeated | n4, parallel evaluation only | 4 | 33.83 | 6.61 | 80.94 | 7.54 | 8.73 |
| 137.976 repeated | n4, parallel harmonics and evaluation | 4 | 22.73 | 6.63 | 72.18 | 7.13 | 8.73 |

To opt into four native threads, call `from kinematic_decompose import potential` and then `potential.set_num_threads(4)` in the worker before decomposition. The original four-thread measurement above parallelized only evaluation. The current implementation also parallelizes particle harmonics when explicitly enabled. The default remains one thread. Allow for concurrent workers when allocating cores and memory. The runs emitted mixture convergence and numerical warnings. These figures measure resource use only.
