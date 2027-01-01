# Spheroid energy distributions and Hartigan dip tests

Run the standalone script with uv, or install `diptest==0.11.0` alongside the project's scientific Python stack. The analysis uses a single process and opens HDF5 inputs read-only.

```sh
uv run --script scripts/spheroid_energy.py catalog.h5 results
uv run --script scripts/spheroid_energy.py catalog.h5 paper-results --hist-dir ecut_results
```

The first command reads new full decompositions directly from `<snap>/<subID>/eoemin_distribution`. The catalog writer saves number counts (`hist_sph_n`), smoothed counts (`hist_sph_ns`), bin edges and kernel width. These are the pre-GMM spheroid candidates used for the energy cut, selected by JEHistogram and the absolute circularity limit of 0.5. The writer uses the original TNG50-1 snapshot bin counts on [-1,0] and 59 bins for other snapshots. It applies the manuscript's Silverman bandwidth with a half-bin floor. The existing skew-t fitting density and decomposition are unchanged. The threshold is the catalog's `_eoemin_cut`.

The second command reproduces the manuscript using `ecut_snap_NNN.h5`, keyed by subfindID, with file attribute `bin_edges`, dataset `hist_sph_ns` and group attribute `ecut_B_sph`. It uses only this histogram source. Older catalogs with only a normalized fit density lack the particle count needed to reproduce the test. Trace-only rows generally lack a full decomposition.

## Outputs

- `galaxies.csv` includes every catalog key, method, selection, histogram status, cut, reconstructed sample size, dip statistic and p-value. Missing data remain untested. A negative pdf_index means no PDF.
- `galaxy_pdfs.npz` holds the 300-point energy grid, unit-integral PDFs indexed by pdf_index and their overall equal-weight mean. Each galaxy–snapshot pair counts once.
- `summary.csv` and `stacks.npz` use identical row order. Each row counts selected pairs, usable PDFs, valid tests, rejections and finite thresholds. The fraction uses valid tests only. Display smoothing is absent from the saved stacks.
- `spheroid_all.png` shows all usable pairs inside the six plotting bins. `spheroid_paper.png` also requires unskipped rows and stellar half-mass radius at least three physical TNG50-1 softening lengths. The reference softening is 0.288 physical kpc through z=1 and scales as 2/(1+z) above that using nominal snapshot redshifts. Rows outside the panels remain in the individual outputs.

The manuscript panels use snapshots (99, 91, 84, 78, 72, 67, 59, 50), (40, 33) and (25, 21) and stellar log masses [9,10) and [10,11.5). Check these snapshot groups and the resolution cut before applying the paper selection to other simulations.

Each dip test uses uniform draws within the smoothed count bins, resetting seed 123 per galaxy. Scale counts toward at most 20,000 samples before rounding each bin separately. Rounding may put the realized total just above 20,000. Fewer than 200 samples yield no test. The unadjusted criterion p < 0.05 measures evidence against unimodality. It cannot establish exactly two modes or identify their physical origins. The Gaussian smoothing with sigma 8 grid points applies only to the plotted stacks.

## Reference check

The TNG50-1 manuscript catalog and 12 histogram files give 25,896 usable pairs among 25,897 paper-selected pairs. Snapshot 72, subfindID 636358 lacks a histogram. In increasing redshift order the low-mass rejection counts are 6156/14942, 996/2579 and 626/1023. The high-mass counts are 5235/6367, 749/813 and 156/172.
