"""Regression tests for the manuscript's individual-galaxy energy diagnostic."""
import csv
import importlib.util
from pathlib import Path

import h5py
import numpy as np
import pytest
from scipy.integrate import trapezoid

from kinematic_decompose.analysis.catalog._spheroid import spheroid_histogram, write_distribution

spec = importlib.util.spec_from_file_location(
    "spheroid_energy", Path(__file__).parents[1] / "scripts/spheroid_energy.py")
energy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(energy)


def test_paper_boundaries():
    assert energy.selection(50, 1e10, 1., False)[1:] == (0, 1, True)
    assert energy.selection(33, 1e9, .6, False)[1:] == (1, 0, True)
    assert energy.selection(21, 1e9, .35, False)[1:] == (2, 0, True)
    assert not energy.selection(99, 1e9, .8, False)[-1]
    assert not energy.selection(99, 10**11.5, 1., False)[-1]
    assert not energy.selection(99, 1e10, 1., True)[-1]


def test_dip_matches_per_bin_reconstruction():
    diptest = pytest.importorskip("diptest").diptest
    counts = np.array([5000., 18000., 12000., 3000., 2000.])
    centers = np.linspace(-.9, -.1, 5)
    rng = np.random.default_rng(123)
    sample = np.concatenate([x + (rng.random(round(c / 2)) - .5) * .2
                             for x, c in zip(centers, counts)])
    assert energy.dip_from_counts(counts, centers, .2) == (20000, *diptest(sample))


@pytest.mark.parametrize("table", ["catalog", "catalog_v2"])
def test_catalog_and_paper_inputs(tmp_path, table):
    pytest.importorskip("diptest")
    path = tmp_path / "catalog.h5"
    cat = np.array([(99, i, 1e10, 1., False) for i in range(4)],
                   dtype=[("snapNum", "i4"), ("subfindID", "i8"), ("mass_star", "f8"),
                          ("r50", "f8"), ("skipped", "?")])
    with h5py.File(path, "w") as f, h5py.File(tmp_path / "ecut_snap_099.h5", "w") as side:
        f[table] = cat
        for i, n in enumerate((2000, 80, 0)):
            parent = f.create_group(f"99/{i}")
            parent.attrs["_eoemin_cut"] = -.65
            data = spheroid_histogram(np.linspace(-.95, -.55 + i*.3, n), 99)
            write_distribution(parent, data)
            assert parent["eoemin_distribution/hist_sph_n"][:].sum() == n
            side.attrs["bin_edges"] = data["bin_edges"]
            g = side.create_group(str(i))
            g["hist_sph_ns"] = data["hist_sph_ns"]
            g.attrs["ecut_B_sph"] = -.7
        write_distribution(f.create_group("99/3"),
                           dict(fit_density=[1., 2.], first_center=-.9, bin_width=.1))
    for source, expected in [(None, -.65), (tmp_path, -.7)]:
        energy.analyze(path, tmp_path, source)
        with (tmp_path / "galaxies.csv").open() as stream:
            assert [r["status"] for r in csv.DictReader(stream)] == [
                "tested", "too_small", "empty", "missing"]
        with (tmp_path / "summary.csv").open() as stream:
            row = list(csv.DictReader(stream))[7]
            assert (row["selected"], row["usable"], row["tested"]) == ("4", "2", "1")
            assert float(row["median_ecut"]) == expected
        with np.load(tmp_path / "galaxy_pdfs.npz") as data:
            np.testing.assert_allclose(trapezoid(data["pdf"], data["energy"]), 1.)
            with np.load(tmp_path / "stacks.npz") as stacks:
                np.testing.assert_allclose(stacks["pdf"][7], data["pdf"].mean(axis=0))
