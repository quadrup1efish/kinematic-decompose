"""Shared, unit-aware cylindrical profiles for aligned pynbody views."""

from functools import cached_property

import numpy as np
from pynbody.analysis.profile import Profile
from pynbody.array import SimArray

from scipy.stats import gaussian_kde


_COMPONENTS = {
    'cold_disk': ('Cold disk', 'cold_disk_filter'),
    'warm_disk': ('Warm disk', 'warm_disk_filter'),
    'bulge': ('Bulge', 'bulge_filter'),
    'halo': ('Halo', 'halo_filter'),
    'counter_rotating_disk': ('Counter-rotating disk', 'counter_rotating_disk_filter'),
}
_COMPONENT_PLOT_FIELDS = ('bin_edges', 'rbins', 'count', 'velocity_count', 'mass',
                          'surface_density', 'mean_v_R', 'mean_v_phi', 'mean_v_z',
                          'sigma_R', 'sigma_phi', 'sigma_z')


def _disk_layer(z, mass):
    if len(z) < 2 or np.ptp(z) == 0:
        return np.nan, np.nan
    kde = gaussian_kde(z, weights=mass)
    bandwidth = np.sqrt(kde.covariance.item())
    grid = np.linspace(z.min() - 5 * bandwidth, z.max() + 5 * bandwidth, 4097)
    density = kde(grid)
    peak = density.argmax()
    level = density[peak] / np.cosh(1)**2
    left = np.flatnonzero(density[:peak] < level)[-1]
    right = peak + np.flatnonzero(density[peak:] < level)[0]
    bottom = np.interp(level, density[left:left+2], grid[left:left+2])
    top = np.interp(level, density[right-1:right+1][::-1], grid[right-1:right+1][::-1])
    return grid[peak], (top - bottom) / 2


def _radius_in_kpc(particles, bound):
    context = particles.conversion_context()
    if isinstance(bound, str):
        bound = SimArray(1.0, bound)
    if isinstance(bound, SimArray):
        bound = bound.in_units('kpc', **context)
    return float(bound)


class _RadialGrid:
    def __init__(self, particles, bins, gamma, *, logarithmic):
        self.particles = particles
        self.gamma = gamma
        self.logarithmic = logarithmic
        if isinstance(bins, SimArray):
            bins = bins.in_units('kpc', **particles.conversion_context())
        edges = np.array(bins, dtype=float)
        if (edges.ndim != 1 or len(edges) < 2 or not np.isfinite(edges).all()
                or edges[0] < 0 or np.any(np.diff(edges) <= 0)):
            raise ValueError('bins must be finite, nonnegative, increasing radial edges')
        self.edges = edges
        self.pos = self.read('pos', 'kpc')
        self.radius = np.hypot(self.pos[:, 0], self.pos[:, 1])
        # pynbody 2.4.1 needs two midpoints for its gradient calculation.
        profile_edges = np.r_[edges[0], edges.mean(), edges[-1]] if len(edges) == 2 else edges
        profile = Profile(particles, ndim=2, bins=profile_edges, rmin=edges[0], rmax=edges[-1],
                          calc_x=lambda _: SimArray(self.radius, 'kpc'))
        self.rings = (np.concatenate(profile.binind),) if len(edges) == 2 else tuple(profile.binind)

    def read(self, field, units):
        values = np.array(self.particles[field].in_units(units), dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f'{field} must be finite')
        return values

    @cached_property
    def mass(self):
        mass = self.read('mass', 'Msol')
        if np.any(mass <= 0):
            raise ValueError('mass must be positive')
        return mass

    @cached_property
    def velocity_fields(self):
        return {}

    def velocity_component(self, component):
        if component not in self.velocity_fields:
            field = {'R': 'vrxy', 'phi': 'vphi', 'z': 'vz'}[component]
            # pynbody divides by rxy when deriving cylindrical velocities.
            # Axis particles never enter the velocity statistics.
            with np.errstate(divide='ignore', invalid='ignore'):
                values = (self.read('vel', 'km s^-1')[:, 2] if component == 'z' else
                          np.array(self.particles[field].in_units('km s^-1'), dtype=float))
            if not np.isfinite(values[self.radius > 0]).all():
                raise ValueError(f'{field} must be finite away from the axis')
            self.velocity_fields[component] = values
        return self.velocity_fields[component]

    @cached_property
    def sound_speed_squared(self):
        if len(self.particles) != len(self.particles.gas):
            raise ValueError('sound speed requires a gas-only profile')
        if not np.isfinite(self.gamma) or self.gamma <= 1:
            raise ValueError('gamma must be finite and greater than one')
        if 'u' not in self.particles.keys() and 'u' not in self.particles.loadable_keys():
            raise ValueError('sound speed requires gas u (TNG InternalEnergy)')
        try:
            u = self.read('u', 'km^2 s^-2')
        except KeyError as exc:
            raise ValueError('sound speed requires gas u (TNG InternalEnergy)') from exc
        if np.any(u < 0):
            raise ValueError('gas u must be nonnegative')
        return self.gamma * (self.gamma - 1) * u


class RadialProfile:
    """Query radial statistics on a centered, velocity-centered, face-on view.

    Radii are physical kpc by default; rings are left-closed, right-open.
    Subviews share the original bin membership. Masks always index the original
    particle view. Do not mutate the input snapshot while using a profile:
    positions are captured on construction, other arrays on first use.

    Axis particles count toward mass and thermal statistics but are excluded
    from the common cylindrical velocity sample. Opt into ``exclude_axis``
    to reproduce the former gas selection for *all* quantities. Dispersion
    is undefined for rings with fewer than two velocity samples.
    """

    def __init__(self, particles, bins=None, *, rmin=None, rmax=None,
                 nbins=100, type='lin', gamma=5/3):
        """Use explicit edges, or generate ``nbins`` rings over given bounds.

        Bounds are physical kpc, pynbody unit strings, or scalar SimArrays.
        Generated log rings use geometric centers; explicit edges (which
        override the generation keywords) always use arithmetic centers.
        """
        logarithmic = bins is None and type == 'log'
        if bins is None:
            if type not in ('lin', 'log'):
                raise ValueError("type must be 'lin' or 'log'")
            if isinstance(nbins, (bool, np.bool_)) or not isinstance(nbins, (int, np.integer)) or nbins < 1:
                raise ValueError('nbins must be a positive integer')
            if rmin is None or rmax is None:
                raise ValueError('provide rmin and rmax when bins are not given')
            lo, hi = (_radius_in_kpc(particles, bound) for bound in (rmin, rmax))
            if not np.isfinite([lo, hi]).all() or not 0 <= lo < hi or (logarithmic and lo == 0):
                raise ValueError('require finite 0 <= rmin < rmax (rmin > 0 for log bins)')
            spaced = np.geomspace if logarithmic else np.linspace
            bins = spaced(lo, hi, nbins + 1)
        self._grid = _RadialGrid(particles, bins, gamma, logarithmic=logarithmic)
        self._rings = self._grid.rings
        self._layer = None
        self._cache = {}
        self._components = {}

    def _view(self, rings, layer):
        view = object.__new__(RadialProfile)
        view._grid = self._grid
        view._rings = tuple(rings)
        view._layer = layer
        view._cache = {}
        view._components = {}
        return view

    def filter(self, mask):
        """Intersect with a boolean mask indexed against the original view."""
        mask = np.asarray(mask)
        if mask.dtype != bool or mask.shape != self._grid.radius.shape:
            raise ValueError('mask must be a boolean array matching the original particle view')
        return self._view((idx[mask[idx]] for idx in self._rings), self._layer)

    def selected_indices(self):
        """Return selected indices relative to the original particle view."""
        return np.concatenate(self._rings)

    def exclude_axis(self):
        """Explicitly remove R=0 particles from the sample, including mass."""
        return self.filter(self._grid.radius > 0)

    def disk_layer(self):
        """Select |z-z_mid| <= H using this view's mass-weighted vertical KDE.

        H is half the separation of the nearest sech(1)^2 peak crossings.
        Undefined layers select no particles; subsequent filters preserve
        this fitted geometry unless disk_layer() is explicitly called again.
        """
        z, mass = self._grid.pos[:, 2], self._grid.mass
        layer = np.array([_disk_layer(z[idx], mass[idx]) for idx in self._rings])
        return self._view((idx[np.abs(z[idx] - mid) <= height]
                           for idx, (mid, height) in zip(self._rings, layer)), layer)

    def component(self, name):
        """Select a decomposition component of a labelled stellar view."""
        if name == 'total':
            return self
        if name not in self._components:
            from . import extension

            particles = self._grid.particles
            if len(particles) != len(particles.s) or 'label' not in particles.keys():
                raise ValueError('components require a labelled stellar view')
            self._components[name] = self.filter(getattr(extension, _COMPONENTS[name][1])(particles))
        return self._components[name]

    def components(self, fields=_COMPONENT_PLOT_FIELDS):
        """Return a plot-ready mapping including Total and nonempty components."""
        fields = tuple(fields)
        result = {'Total': self.as_dict(fields)}
        for name, (label, _) in _COMPONENTS.items():
            view = self.component(name)
            if any(idx.size for idx in view._rings):
                result[label] = view.as_dict(fields)
        return result

    def as_dict(self, fields):
        """Return copies of the requested fields, preserving units."""
        return {key: self[key] for key in fields}

    def __getitem__(self, field):
        return self._get(field).copy()

    def _get(self, field):
        if field not in self._cache:
            self._cache[field] = self._calculate(field)
        return self._cache[field]

    @cached_property
    def _velocity_rings(self):
        radius = self._grid.radius
        return tuple(idx[radius[idx] > 0] for idx in self._rings)

    def _calculate(self, field):
        grid = self._grid
        edges = grid.edges
        if field == 'bin_edges':
            return SimArray(edges.copy(), 'kpc')
        if field == 'rbins':
            if grid.logarithmic:
                return SimArray(np.sqrt(edges[:-1]) * np.sqrt(edges[1:]), 'kpc')
            return SimArray((edges[1:] + edges[:-1])/2, 'kpc')
        if field in ('count', 'velocity_count'):
            rings = self._rings if field == 'count' else self._velocity_rings
            return np.array([len(idx) for idx in rings])
        if field == 'mass':
            return SimArray([grid.mass[idx].sum() for idx in self._rings], 'Msol')
        if field == 'surface_density':
            return SimArray(np.asarray(self._get('mass')) / (np.pi * np.diff(edges**2)), 'Msol kpc^-2')
        if field in ('z_mid', 'H'):
            values = (np.full(len(self._rings), np.nan) if self._layer is None
                      else self._layer[:, int(field == 'H')])
            return SimArray(values, 'kpc')
        for component in ('R', 'phi', 'z'):
            if field in (f'mean_v_{component}', f'sigma_{component}'):
                return self._velocity_stat(component, field.startswith('sigma_'))
        if field == 'sound_speed_rms':
            # Ideal-gas conversion; a pressure-support proxy on an effective EOS.
            cs2 = grid.sound_speed_squared
            return SimArray([np.sqrt(np.average(cs2[idx], weights=grid.mass[idx]))
                             if idx.size else np.nan for idx in self._rings], 'km s^-1')
        if field == 'sigma_z_total':
            # Use the same cells for both terms, even in a ring crossing R=0.
            thermal = (self._get('sound_speed_rms') if all(
                a.size == b.size for a, b in zip(self._rings, self._velocity_rings))
                else self.exclude_axis()._get('sound_speed_rms'))
            return np.hypot(self._get('sigma_z'), thermal)
        if field in ('v_turb_3d', 'e_turb'):
            speed2 = sum(np.asarray(self._get(f'sigma_{axis}'))**2 for axis in ('R', 'phi', 'z'))
            if field == 'e_turb':
                return SimArray(speed2/2, 'km^2 s^-2')
            return SimArray(np.sqrt(speed2), 'km s^-1')
        raise KeyError(field)

    def _velocity_stat(self, component, dispersion):
        grid = self._grid
        values = np.full(len(self._rings), np.nan)
        velocity, mass = grid.velocity_component(component), grid.mass
        for j, idx in enumerate(self._velocity_rings):
            if idx.size < (2 if dispersion else 1):
                continue
            v = velocity[idx]
            w = mass[idx]
            mean = np.average(v, weights=w)
            values[j] = np.sqrt(np.average((v - mean)**2, weights=w)) if dispersion else mean
        return SimArray(values, 'km s^-1')
