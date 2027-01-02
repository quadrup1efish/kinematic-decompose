# /// script
# requires-python = ">=3.11"
# dependencies = ["h5py", "numpy", "scipy>=1.13", "matplotlib", "diptest==0.11.0"]
# ///
"""Single-process TNG50-1 spheroid energy stacks and per-galaxy Hartigan dip tests."""
import argparse
import csv
from contextlib import nullcontext
from pathlib import Path

import h5py
import numpy as np
from scipy.integrate import trapezoid
from scipy.ndimage import gaussian_filter1d

# Paper snapshot membership: snapshots 50 and 33 are just below z=1 and 2.
PANELS = ((99, 91, 84, 78, 72, 67, 59, 50), (40, 33), (25, 21))
Z_LABELS = ("[0,1)", "[1,2)", "[2,4]")
MASSES = ("[9,10)", "[10,11.5)")
GRID = np.linspace(-1., 0., 300)
NAN = float("nan")


def dip_from_counts(counts, centers, width):
    from diptest import diptest

    # One fixed seed per galaxy. Rounding occurs per bin, as in the manuscript.
    draws = np.rint(counts * min(1., 20000 / counts.sum())).astype(int)
    n = int(draws.sum())
    if n < 200:
        return n, NAN, NAN
    sample = np.repeat(centers, draws)
    sample += (np.random.default_rng(123).random(n) - .5) * width
    dip, p = diptest(sample)
    return n, float(dip), float(p)


def measure(group, edges, cut):
    result = dict(status="missing", ecut=cut, n_sph=NAN, n_sample=0, dip=NAN, dip_p=NAN)
    if group is None or "hist_sph_ns" not in group:
        return result, None
    counts = np.asarray(group["hist_sph_ns"], dtype=float)
    widths = np.diff(edges)
    if (counts.ndim != 1 or counts.shape != widths.shape or not counts.size
            or not np.isfinite(counts).all() or np.any(counts < 0)
            or not np.isfinite(edges).all() or widths[0] <= 0
            or not np.allclose(widths, widths[0])):
        result["status"] = "invalid"
        return result, None
    total = counts.sum()
    result["n_sph"] = total
    if total <= 0:
        result["status"] = "empty"
        return result, None
    centers = (edges[:-1] + edges[1:]) / 2
    pdf = np.interp(GRID, centers, counts / (total * widths), left=0., right=0.)
    area = trapezoid(pdf, GRID)
    if not area > 0:
        result["status"] = "outside_grid"
        return result, None
    n, dip, p = dip_from_counts(counts, centers, widths[0])
    result.update(status="tested" if np.isfinite(p) else "too_small", n_sample=n, dip=dip, dip_p=p)
    return result, pdf / area


def selection(snap, mass, radius, skipped):
    panel = next((i for i, snaps in enumerate(PANELS) if snap in snaps), None)
    lm = np.log10(float(mass)) if mass > 0 else NAN
    band = 0 if 9 <= lm < 10 else 1 if 10 <= lm < 11.5 else None
    softening = .288 * 2 / {21: 5, 25: 4, 33: 3, 40: 2.5}.get(snap, 2)
    selected = (not skipped and np.isfinite(radius) and radius >= 3 * softening
                and panel is not None and band is not None)
    return lm, panel, band, selected


def analyze(catalog, out, hist_dir=None):
    out.mkdir(parents=True, exist_ok=True)
    rows, pdfs = [], []
    with h5py.File(catalog, "r") as f:
        table = "catalog_v2" if "catalog_v2" in f else "catalog"
        cat = f[table][:]
        if len(np.unique(cat[["snapNum", "subfindID"]])) != len(cat):
            raise ValueError(f"duplicate (snapNum, subfindID) in {table}")
        for snap in np.unique(cat["snapNum"]):
            path = hist_dir / f"ecut_snap_{snap:03d}.h5" if hist_dir else None
            with (h5py.File(path, "r") if path and path.exists() else nullcontext()) as side:
                if side is not None and side.attrs.get("snap_num", snap) != snap:
                    raise ValueError(f"wrong snapshot in {path}")
                for rec in cat[cat["snapNum"] == snap]:
                    sid = int(rec["subfindID"])
                    lm, panel, band, selected = selection(
                        snap, rec["mass_star"], float(rec["r50"]), rec["skipped"])
                    if hist_dir:
                        group = side.get(str(sid)) if side is not None else None
                        edges = side.attrs["bin_edges"] if group is not None else None
                        cut = group.attrs.get("ecut_B_sph", NAN) if group is not None else NAN
                    else:
                        parent = f.get(f"{snap}/{sid}")
                        group = parent.get("eoemin_distribution") if parent is not None else None
                        edges = group.attrs.get("bin_edges", []) if group is not None else None
                        cut = parent.attrs.get("_eoemin_cut", NAN) if parent is not None else NAN
                    result, pdf = measure(group, edges, cut)
                    method = rec["method"].decode() if "method" in cat.dtype.names else ""
                    row = dict(method=method, cut_source="ecut_B_sph" if hist_dir else "_eoemin_cut",
                               snap=snap, subID=sid, logmass=lm, r50=rec["r50"],
                               skipped=bool(rec["skipped"]), paper_selected=selected,
                               redshift_bin=Z_LABELS[panel] if panel is not None else "",
                               mass_bin=MASSES[band] if band is not None else "",
                               pdf_index=len(pdfs) if pdf is not None else -1, **result)
                    rows.append(row)
                    if pdf is not None:
                        pdfs.append(pdf)
    if not pdfs:
        raise ValueError("No usable hist_sph_ns. For legacy catalogs specify --hist-dir with ecut_snap_*.h5.")
    write_csv(out / "galaxies.csv", rows)
    pdfs = np.asarray(pdfs)
    np.savez_compressed(out / "galaxy_pdfs.npz", energy=GRID, pdf=pdfs,
                        mean_all=pdfs.mean(axis=0))
    summary, curves = [], []
    for scope in ("all", "paper"):
        for z in Z_LABELS:
            for mass in MASSES:
                group = [r for r in rows if r["redshift_bin"] == z and r["mass_bin"] == mass
                         and (scope == "all" or r["paper_selected"])]
                valid = [r for r in group if r["pdf_index"] >= 0]
                cuts = [r["ecut"] for r in valid if np.isfinite(r["ecut"])]
                ps = [r["dip_p"] for r in valid if np.isfinite(r["dip_p"])]
                rejected = sum(p < .05 for p in ps)
                summary.append(dict(scope=scope, redshift_bin=z, mass_bin=mass,
                                    selected=len(group), usable=len(valid), tested=len(ps),
                                    rejected=rejected, fraction=rejected / len(ps) if ps else NAN,
                                    n_cut=len(cuts), median_ecut=np.median(cuts) if cuts else NAN))
                curves.append(pdfs[[r["pdf_index"] for r in valid]].mean(axis=0)
                              if valid else np.full_like(GRID, NAN))
    write_csv(out / "summary.csv", summary)
    np.savez(out / "stacks.npz", energy=GRID, pdf=curves)
    for start in (0, 6):
        plot(out, summary[start:start+6], curves[start:start+6])
    print(f"{len(rows)} catalog rows, {len(pdfs)} usable histograms, "
          f"{sum(r['status'] == 'tested' for r in rows)} dip tests")


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def plot(out, stats, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    colors = ("#003f5c", "#8b0000")
    fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 4.55))
    for i, ax in enumerate(axes):
        for j, color in enumerate(colors):
            k = 2*i+j
            r = stats[k]
            if not r["usable"]:
                continue
            ax.plot(GRID, gaussian_filter1d(curves[k], 8), color=color, lw=2.6)
            if np.isfinite(r["median_ecut"]):
                ax.axvline(r["median_ecut"], ls="--", color=color, alpha=.7, lw=1)
            rate = f"{r['fraction']:.1%}" if r["tested"] else "N/A"
            ax.text(.97, .95-.08*j, f"$p<0.05$   {rate}", ha="right", va="top",
                    transform=ax.transAxes, color=color, fontsize=11)
        ax.set_title(f"$z\\in {Z_LABELS[i]}$")
        ax.set_xlim(-1.03, .03)
        ax.set_xlabel(r"$e/|e_{\min}|$")
        ax.margins(y=.18)
        ax.set_ylim(bottom=0)
    axes[0].set_ylabel("Mean probability density")
    handles = [Line2D([], [], color=c, lw=3, label=r"$\log_{10}(M_*/M_\odot)\in "+m+"$")
               for c, m in zip(colors, MASSES)]
    handles.append(Line2D([], [], ls="--", color=".4", label=r"Median $e_{\rm cut}$"))
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False)
    fig.subplots_adjust(bottom=.23, wspace=.04, left=.065, right=.98)
    fig.savefig(out / f"spheroid_{stats[0]['scope']}.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--hist-dir", type=Path, help="Paper ecut_snap_*.h5 directory")
    args = parser.parse_args()
    analyze(args.catalog, args.out, args.hist_dir)
