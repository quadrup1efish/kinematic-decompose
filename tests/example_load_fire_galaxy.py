"""Inspect a local FIRE host aperture and exercise standard pynbody filtering."""
from argparse import ArgumentParser

import numpy as np
from pynbody.filt import Sphere

from kinematic_decompose.fire import load_galaxy


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument('simulation_dir')
    parser.add_argument('snap_num', type=int)
    parser.add_argument('--radius-kpc', type=float, required=True)
    args = parser.parse_args()
    snap = load_galaxy(args.simulation_dir, args.snap_num, radius_kpc=args.radius_kpc)
    print('Host position [physical kpc]:', snap.properties['fire_host_position'])
    print('Host velocity [peculiar km/s]:', snap.properties['fire_host_velocity'])
    for family in snap.families():
        particles = snap[family]
        mass = np.sum(particles['mass'].in_units('Msol'), dtype=np.float64)
        maximum_radius = particles['r'].in_units('kpc').max()
        print(f'{family.name}: {len(particles):,} particles, {mass:.8e} Msol, '
              f'maximum radius {maximum_radius:.6f} kpc')
    print('Excluded low-resolution DM:', snap.properties['fire_lowres_dm_count'],
          'particles,', snap.properties['fire_lowres_dm_mass'], 'Msol')
    inner = args.radius_kpc / 2
    stars = snap.s[Sphere(f'{inner} kpc')]
    print(f'pynbody sphere: {len(stars):,} stars within {inner:g} kpc')


if __name__ == '__main__':
    main()
