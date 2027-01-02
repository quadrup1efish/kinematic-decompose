"""Rebuild the complete TNG50-1 target manifest in a new, resumable catalog."""
import argparse
import hashlib
import json
import os
from pathlib import Path

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[var] = "1"

import h5py
import numpy as np
from kinematic_decompose import potential
from kinematic_decompose.analysis import catalog
from kinematic_decompose.analysis.catalog._spheroid import spheroid_histogram, write_distribution
from kinematic_decompose.analysis.sfh_trace import compute_sfh_trace, EMPTY_STELLAR_TRACE
from kinematic_decompose.gravity.kinematic_solver import (
    _GALAXY_POTENTIAL_COMPONENTS, calculate_kinematic_param)
from kinematic_decompose.mixture.util import JEHistogram
from spheroid_energy import analyze


def trace_distribution(base, snap, sid):
    # Preserve the 1000-particle GMM threshold. Only measure the pre-GMM sample.
    result = compute_sfh_trace(str(base), snap, sid, include_gas=True)
    if result[0] is EMPTY_STELLAR_TRACE:
        raise ValueError("unexpected empty stellar trace")
    stars = calculate_kinematic_param(result[2].container).s
    e, j, jp = (np.asarray(stars[key]) for key in ("eoemin", "jzojc", "jpojc"))
    mask = (e < 0) & (np.abs(j) < 1.5) & (jp < 1.5)
    e, j = e[mask], j[mask]
    if len(e):
        sph, _ = JEHistogram(e, j, n_E=25, n_eps=50)
        e = e[sph & (np.abs(j) <= .5)]
    return spheroid_histogram(e, snap)


def targets(directory):
    roots = sorted(set(np.loadtxt(directory / "roots.txt", dtype=int, ndmin=1).tolist()))
    pairs = sorted(set(map(tuple, np.loadtxt(directory / "pairs.txt", dtype=int, ndmin=2).tolist())))
    if not roots or not pairs or {s for s, _ in pairs} != set(catalog.SNAPSHOTS):
        raise ValueError("incomplete snapshot grid")
    if not {(99, root) for root in roots}.issubset(pairs):
        raise ValueError("missing z=0 endpoints")
    return roots, pairs


def audit(path, base, roots, pairs):
    failures = []
    with h5py.File(path, "r+") as f:
        cat = f["catalog"][:]
        present = {(int(r["snapNum"]), int(r["subfindID"])) for r in cat}
        if len(present) != len(cat):
            raise ValueError("duplicate catalog key")
        for root in roots:
            g = f.get(f"99/{root}")
            if g is None or not g.attrs.get("_traceback_complete", False):
                failures.append((99, root, "branch incomplete"))
        for s, i in sorted(set(pairs) - present):
            failures.append((int(s), int(i), "missing row"))
        for s, i in sorted(present):
            g = f.get(f"{s}/{i}")
            if g is None or not g.attrs.get("_complete", False):
                failures.append((s, i, "incomplete"))
                continue
            if g.attrs.get("_skipped", False) and g.attrs.get("_n_particles") == 0:
                continue
            if g.attrs["_method"] == "trace" and "eoemin_distribution" not in g:
                try:
                    data = trace_distribution(base, s, i)
                except (ValueError, RuntimeError, IndexError, KeyError) as exc:
                    failures.append((s, i, str(exc)))
                    continue
                write_distribution(g, data)
                f.flush()
            if not all("eoemin_distribution/" + name in g for name in ("hist_sph_ns", "hist_sph_n")):
                failures.append((s, i, "missing histogram"))
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--base", type=Path, default=Path.home() / "sims.TNG/TNG50-1/output")
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    potential.set_num_threads(1)
    if _GALAXY_POTENTIAL_COMPONENTS != [(k, "n", 4) for k in ("dm", "gas", "s")]:
        raise RuntimeError("install the all-n4 build before starting")
    roots, pairs = targets(args.manifest)
    digest = hashlib.sha256(json.dumps([roots, pairs]).encode()).hexdigest()
    print("roots", len(roots), "pairs", len(pairs), "manifest", digest, flush=True)
    if args.plan:
        return
    if not args.base.is_dir():
        raise FileNotFoundError(args.base)
    args.out.mkdir(exist_ok=True, parents=True)
    path = (args.out / "TNG50-1_all_n4.h5").resolve()
    os.environ["KD_CATALOG_RUN_STATUS"] = str(args.out / "progress.json")
    if not path.exists():
        catalog.build_catalog(args.base, path, fresh=True)
        with h5py.File(path, "r+") as f:
            f.attrs["target_sha256"] = digest
    with h5py.File(path, "r") as f:
        if f.attrs.get("target_sha256") != digest or not f.attrs.get("fresh_output"):
            raise ValueError("output belongs to a different run")
    # Reuse the TNG50-1 assembly buckets while rebuilding all decompositions.
    counts = catalog.build_catalog(args.base, path, z0_targets=roots, snapshot_targets=pairs,
                                   stellar_assembly_dir=Path.home() / "gsf/output/TNG50-1/stellar_assembly",
                                   compute_inner_cgm=False, cooling_table_dir=None)
    failures = audit(path, args.base, roots, pairs)
    (args.out / "incomplete.json").write_text(json.dumps(failures, indent=2))
    if counts[2] or failures:
        raise RuntimeError(f"batch {counts}, {len(failures)} issues, see incomplete.json")
    catalog.build_tree(args.base, roots, path)
    analyze(path, args.out / "spheroid")
    print("Catalog and spheroid analysis complete", flush=True)


if __name__ == "__main__":
    main()
