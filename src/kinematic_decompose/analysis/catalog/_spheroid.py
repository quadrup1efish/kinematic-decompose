"""Particle-number histograms of the pre-GMM spheroid used for the energy cut."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

# Fixed grid sizes of the manuscript's ecut_snap_*.h5 files.
PAPER_BINS = {21: 40, 25: 32, 33: 32, 40: 35, 50: 33, 59: 35,
              67: 49, 72: 48, 78: 53, 84: 53, 91: 59, 99: 59}


def spheroid_histogram(energy, snap):
    values = np.asarray(energy, dtype=np.float32)
    values = values[np.isfinite(values)]
    edges = np.linspace(-1., 0., PAPER_BINS.get(snap, 59) + 1)
    counts = np.histogram(values, bins=edges)[0]
    sigma = .5
    if len(values) >= 2:
        q25, q75 = np.percentile(values, [25, 75])
        scale = min(values.std(ddof=1), (q75 - q25) / 1.34)
        sigma = max(sigma, .9 * scale * len(values) ** (-.2) / (edges[1] - edges[0]))
    return dict(hist_sph_n=counts, hist_sph_ns=gaussian_filter1d(counts.astype(float), sigma),
                bin_edges=edges, sigma_bins=sigma)


def write_distribution(parent, data):
    if "fit_density" not in data and "hist_sph_n" not in data:
        return
    group = parent.create_group("eoemin_distribution")
    if "fit_density" in data:
        group["fit_density"] = data["fit_density"]
        group.attrs.update(first_center=data["first_center"], bin_width=data["bin_width"])
    if "hist_sph_n" in data:
        group["hist_sph_n"] = data["hist_sph_n"]
        group["hist_sph_ns"] = data["hist_sph_ns"]
        group.attrs.update(bin_edges=data["bin_edges"], sigma_bins=data["sigma_bins"])
