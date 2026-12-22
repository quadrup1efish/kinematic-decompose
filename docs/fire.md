# Load a single FIRE-2 galaxy

Install the optional reader from the repository root with `uv pip install -e '.[fire]'`.

```python
from kinematic_decompose.fire import load_galaxy

snap = load_galaxy('~/sims.FIRE/m12i_res7100', 600, radius_kpc=30)
```

`simulation_dir` is the directory containing `output/`. The loader uses GizmoAnalysis's iterative particle-mass centering. `host_index=0` selects its first host; it is not a Rockstar halo ID. The returned ordinary `pynbody.SimSnap` holds stars, gas and high-resolution DM within a common physical sphere, not a catalog's bound members. Positions are host-centred physical kpc with periodic wrapping, velocities are relative peculiar km/s, and masses are per-particle solar masses. The loader does not align the galaxy; apply your usual pynbody rotation separately. Low-resolution DM inside the sphere is excluded and reported in `snap.properties` and via a warning.

Run `python tests/example_load_fire_galaxy.py ~/sims.FIRE/m12i_res7100 600 --radius-kpc 30` to report particle counts, masses, and a smaller pynbody spherical selection. The official reader loads the requested arrays across the snapshot **before** applying the aperture, so a small radius does not guarantee a low memory peak.

The adapter populates `snap.properties['eps']` with the stellar Plummer-equivalent softening in physical kpc when known. It first consults a run-local `softening.json` (for example, `{"plummer_equivalent_pkpc": {"600": {"star": 0.004, "dm": 0.040, "gas_min": 0.001}}}`) and otherwise uses published release metadata for the supported `m12i_res7100` run at z=0. Provenance is stored in `fire_softening_source`. Unknown runs or redshifts without metadata leave `eps` unset; they do not inherit TNG's value. `gas_min` is a floor for adaptive gas softening, not a fixed value for all gas particles.

The adapter does not fabricate TNG's `mDM` or a virial radius. The current default kinematic potential builder assumes a uniform `mDM` and a mass-derived `R_vir`; for FIRE, supply an independently constructed potential to `calculate_kinematic_param` instead of using those defaults.
