"""Plot precomputed stellar component profiles without rebinning."""

import numpy as np


_COLORS = {
    'Total': 'black', 'Cold disk': 'blue', 'Warm disk': 'green',
    'Bulge': 'red', 'Halo': 'orange', 'Counter-rotating disk': 'purple',
}
_FIELDS = {
    'surface_density': (r'$\Sigma_\star$ [$M_\odot\,\mathrm{kpc}^{-2}$]', True),
    'mean_v_phi': (r'$\langle v_\phi\rangle$ [km s$^{-1}$]', False),
    'sigma_R': (r'$\sigma_R$ [km s$^{-1}$]', False),
    'sigma_phi': (r'$\sigma_\phi$ [km s$^{-1}$]', False),
    'sigma_z': (r'$\sigma_z$ [km s$^{-1}$]', False),
}


def plot_stellar_component_profiles(profiles, *, fields=None):
    """Return a figure and axes for the selected fields; never save or show."""
    import matplotlib.pyplot as plt

    fields = tuple(_FIELDS) if fields is None else tuple(fields)
    if not fields or any(field not in _FIELDS for field in fields):
        raise ValueError(f'fields must be a nonempty selection from {tuple(_FIELDS)}')
    with plt.rc_context({'font.family': 'serif',
                         'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
                         'mathtext.fontset': 'stix'}):
        fig, axes = plt.subplots(len(fields), 1, sharex=True, squeeze=False,
                                 figsize=(6, 2.15 * len(fields)), layout='constrained')
        axes = axes[:, 0]
        for ax, field in zip(axes, fields):
            ylabel, log = _FIELDS[field]
            for name, profile in profiles.items():
                y = np.asarray(profile[field], dtype=float)
                if log:
                    y = np.where(y > 0, y, np.nan)
                ax.plot(profile['rbins'], y, label=name, color=_COLORS.get(name),
                        marker='.', linewidth=1.3)
            if log:
                ax.set_yscale('log')
            elif field == 'mean_v_phi':
                ax.axhline(0, color='0.65', linestyle=':', linewidth=0.8)
            ax.set_ylabel(ylabel)
        axes[-1].set_xlabel(r'$R$ [physical kpc]')
        if profiles:
            axes[0].legend(frameon=False, ncols=2)
    return fig, axes
