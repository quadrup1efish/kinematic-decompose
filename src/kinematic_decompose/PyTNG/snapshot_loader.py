from functools import reduce
import warnings
import numpy as np
from typing import List, Optional, Tuple
from collections.abc import Iterable
from contextlib import contextmanager

from . import illustris_python as il

import pynbody
pynbody.config['number_of_threads']=1

from pynbody import new, filt, units
from pynbody.array import SimArray
from pynbody.simdict import SimDict
from pynbody.snapshot.simsnap import SimSnap

# ---------------------------------------------------------------------------
# numpy >= 2 compat: numpy 2.x removed ndarray.__round__, but pynbody's
# renderers (pynbody/sph/renderers.py:_calculate_wrapping_repeat_array)
# still call round(SimArray) when the snapshot has a boxsize. Without this
# shim, pynbody.plot.image() raises
#     TypeError: type SimArray doesn't define __round__ method
# for *any* loader path (load_particle and load_cutout alike) on numpy 2.x.
# Upstream has not fixed this as of pynbody 2.5.0.
# ---------------------------------------------------------------------------
def _simarray_round(self, ndigits=None):
    if ndigits is None:
        return np.round(self)
    return np.round(self, ndigits)

if not hasattr(SimArray, '__round__'):
    SimArray.__round__ = _simarray_round  # type: ignore[attr-defined]
    warnings.warn(
        "PyTNG: monkey-patched SimArray.__round__ for numpy>=2 compatibility "
        "(pynbody renderers require it).",
        RuntimeWarning,
    )

from .illustris_python.util import partTypeNum

# Side-effect imports: importing these modules registers the pynbody
# extensions (component properties via register(), derived arrays and
# SimDict getters). Keep the explicit imports so the side effects are
# discoverable instead of hidden behind star imports.
from . import extension  # noqa: F401
from . import derived_array  # noqa: F401
from . import simdict_getter  # noqa: F401
from .tng_config import (PARTICLE_DTYPE, UnitComvingLength, enforce_dtype, get_eps_mDM,
                         get_groupcat_field_unit, get_particle_field_name,
                         get_particle_field_unit)
from .cutout_loader import (find_cutout_file, header_to_properties,
                            infer_run_from_dir, load_cutout as _load_cutout,
                            parse_cutout_filename)
from .region_loader import load_region as _load_region
from .region_io import save_region as _save_region, read_region as _read_region


class _BlockRotation(pynbody.transformation.Rotation):
    """Keep pynbody transformation tracking, bounding the temporary dot product."""
    def _transform(self, matrix, f=None):
        sim = self.sim if f is None else f
        keys = set(sim.keys())

        def rotate_vectors(view, names):
            for name in names:
                vec = view[name]
                if not vec.derived and vec.ndim == 2 and vec.shape[1] == 3:
                    for start in range(0, len(vec), 262144):
                        block = vec[start:start + 262144]
                        # Assign on the original SimArray to avoid nested family views.
                        vec[start:start + 262144] = np.dot(matrix, block.T).T

        rotate_vectors(sim, keys)
        for family in sim.families():
            view = sim[family]
            rotate_vectors(view, set(view.keys()) - keys)


class Snapshot():
    def __init__(self, basePath, snapNum, header_source='output'):
        self.basePath = basePath
        self.snapNum  = snapNum 
        if header_source == 'output':
            self._set_snapshot_properties()
        elif header_source == 'snapshot':
            import h5py
            with h5py.File(il.snapshot.snapPath(str(basePath), snapNum), 'r') as f:
                self.properties = header_to_properties(
                    f['Header'], infer_run_from_dir(str(basePath), basePath=str(basePath)),
                    str(basePath), snapNum)
        elif header_source == 'cutout':
            # Properties are populated from the cutout file's own Header
            # group inside load_cutout(); no full-snapshot metadata needed.
            self.properties = SimDict()
        else:
            raise ValueError(
                f"Unknown header_source '{header_source}': use "
                "'output' (group catalog), 'snapshot' (snapshot Header), or 'cutout'."
            )
        self._original_transform = None

        self.group_catalog = SimDict()

    def __getitem__(self, key):
        if isinstance(key, (int, np.integer)):
            return self._get_galaxy_view([key])
        if isinstance(key, Iterable) and not isinstance(key, (str, bytes)):
            return self._get_galaxy_view(list(key))
        return self.container[key]

    def __setitem__(self, key, value):
        self.container[key] = value

    def __getattr__(self, name):
        if "container" in self.__dict__:
            return getattr(self.container, name)
        raise AttributeError(name)
    
    def _create_container(self, ID, groupType):
        ID = self._parse_id(ID)
        if isinstance(groupType, str):
            groupType = [groupType] * len(ID)
        
        self.ID = ID
        self.groupType = groupType

        self.snap_offsets_lenType = {}
        total_lenType = np.zeros(6, dtype=int)

        for single_id, group_type in zip(ID, groupType):
            snap_offsets = il.snapshot.getSnapOffsets(
                basePath=self.basePath,
                snapNum=self.snapNum,
                id=single_id,
                type=group_type
            )
            lenType = snap_offsets['lenType']
            total_lenType += lenType

            self.snap_offsets_lenType[single_id] = {
                'snap_offsets': snap_offsets,
                'lenType': lenType
            }

        self.new_kwargs = {}
        self.order = []
        for partType in self.partTypes:
            partNum = partTypeNum(partType)
            count = int(total_lenType[partNum])
            if count > 0:
                self.new_kwargs[partType] = count
                self.order.append(partType)
        self.new_kwargs['order'] = ','.join(self.order) 
        self.container = new(**self.new_kwargs)
        enforce_dtype(self.container)

        for i in self.properties:
                if isinstance(self.properties[i], SimArray):
                    self.properties[i].sim = self.container
        self.container.properties = self.properties
    
    def load_particle(self, ID, groupType='Subhalo', load_particle_fields='default'):
        self._set_load_particle_fields(template=load_particle_fields) 
        self._create_container(ID, groupType)
        self._calculate_galaxy_index() 
        family_map = {
            'star': self.container.s,
            'gas': self.container.g,
            'dm': self.container.dm,
            'bh': self.container.bh
        } 
        for partType in self.partTypes:
            family_snap = family_map[partType]
            fields = list(self.load_particle_fields[partType])
            if partType == 'dm' and 'Masses' in fields:
                fields.remove('Masses')

            for single_id in self.ID:

                snap_offsets = self.snap_offsets_lenType[single_id]['snap_offsets']
                lenType = self.snap_offsets_lenType[single_id]['lenType']

                if lenType[partTypeNum(partType)] == 0:
                    continue

                subset = il.snapshot.loadSubset(
                    self.basePath,
                    self.snapNum,
                    partType,
                    fields,
                    snap_offsets,
                    float32=True,
                    sq=False
                )

                sl = self.galaxy_index[single_id][partType]
                
                for field in fields:

                    field_name = get_particle_field_name(field)
                    field_unit = get_particle_field_unit(field)
                    
                    data = subset[field]

                    if field_name not in family_snap:
                        ndim = 1 if data.ndim == 1 else data.shape[1]

                        family_snap._create_array(
                            field_name,
                            ndim,
                            data.dtype
                        )
                        family_snap[field_name].units = field_unit
                    family_snap[field_name][sl] = data 
                    if family_snap[field_name].units != field_unit:
                        family_snap[field_name].units = field_unit

        if 'dm' in self.partTypes:
            dm = self.container.dm
            value = np.asarray(float(self.container.properties['mDM']), dtype=PARTICLE_DTYPE)
            dm['mass'] = SimArray(np.broadcast_to(value, (len(dm),)),
                                  get_particle_field_unit('Masses'))

        # Ensure every particle array shares the project-wide dtype
        # (PARTICLE_DTYPE). pynbody's KDTree (plot.image / SPH quantities)
        # rejects mismatched pos/mass dtypes, and loadSubset data can be
        # float32 while the pre-created 'pos' array is not.
        enforce_dtype(self.container)
        return self.container

    def load_region(self, center, half_size, load_particle_fields: str | dict = 'default',
                    shape='box', periodic=True, block_size=1_000_000, progress=None):
        """Load a spatial box or sphere, independently of halo membership.

        ``center`` and ``half_size`` use native ckpc/h unless supplied as
        unit-bearing SimArrays. For a box, half_size is a scalar or three
        half-widths; for a sphere it is the radius. Bounds are inclusive.
        Every snapshot file is scanned in bounded row blocks. Memory scales
        with the selected particles plus one block, not the full snapshot.

        Coordinates remain in the box frame. The returned pynbody container
        supports physical_units(), center(), and faceon() as usual. Its
        properties['region_center'] follows physical-unit conversion; pass
        it explicitly to center() to use the selection center as the origin.
        No halo IDs or catalog-based galaxy views are assigned.
        """
        self._set_load_particle_fields(template=load_particle_fields)
        container = _load_region(
            self.basePath, self.snapNum, center, half_size,
            self.load_particle_fields, shape, periodic, block_size, progress)
        self.container = container
        self.properties = container.properties
        self.ID, self.groupType = [], []
        self.galaxy_index, self.snap_offsets_lenType = {}, {}
        self.group_catalog = SimDict()
        self._original_transform = None
        return container

    def save_region(self, filename, catalog=None):
        """Write a self-contained region HDF5 before centering/rotation.

        Existing files (including unfinished .part files) are never overwritten.
        """
        return _save_region(self.container, filename, catalog=catalog)

    @classmethod
    def from_region(cls, filename):
        """Read a region HDF5 without a local full snapshot or catalogue."""
        container = _read_region(filename)
        snapshot = cls(str(filename), int(container.properties['Snapshot']),
                       header_source='cutout')
        snapshot.basePath = container.properties['filedir']
        snapshot.container = container
        snapshot.properties = container.properties
        snapshot.ID, snapshot.groupType = [], []
        snapshot.galaxy_index, snapshot.snap_offsets_lenType = {}, {}
        snapshot.partTypes = list(container._region_fields)
        snapshot.load_particle_fields = container._region_fields
        snapshot.region_catalog = container._region_catalog
        return snapshot

    def load_cutout(self, ID, snapNum=None, cutout_dir=None,
                    fields: Optional[List[str]] = None,
                    float32=True, header_source='cutout'):
        """Load particle data from a cutout HDF5 file.

        This is the cutout counterpart of :meth:`load_particle`: instead of
        reading slices of the full snapshot directory via illustris_python
        offsets, it loads the self-contained cutout file produced for a
        single subhalo, and builds the same kind of pynbody container.

        Naming convention (standard)::

            snapNum_{snapNum}_subID_{subID}_fields_{field1}_{field2}...hdf5

        e.g. ``snapNum_99_subID_550475_fields_Coordinates_Velocities_Masses.hdf5``
        Legacy ``sub{ID}_snap{snapNum}_{fields}.hdf5`` names are also
        recognised (see :mod:`cutout_loader`).

        Parameters
        ----------
        ID : int
            Subhalo (or group) ID the cutout was requested for.
        snapNum : int, optional
            Snapshot number. Defaults to the one given at construction.
        cutout_dir : str, optional
            Directory containing cutout files. Defaults to
            ``<basePath>/cutouts`` (or ``<parent-of-basePath>/cutouts``
            when basePath points at the ``output`` directory).
        fields : list of str or None
            Raw dataset names to load (e.g. ``['Coordinates',
            'Velocities', 'Masses']``). ``None`` (default) reads them
            from the filename; ``'default'`` is accepted as an alias for
            ``None``; an empty list loads every dataset present.
        float32 : bool
            Down-cast float64 coordinates to float32 (matches the
            full-snapshot path behaviour).
        header_source : str
            Must be ``'cutout'`` (properties come from the file's own
            Header group). Passed through to the constructor when invoked
            on a fresh instance.

        Returns
        -------
        pynbody.SimSnap
            The loaded container, also registered on ``self.container``.
        """
        import os

        if snapNum is None:
            snapNum = self.snapNum

        if cutout_dir is None:
            cutout_dir = self._default_cutout_dir()

        if fields == 'default':
            fields = None
        fields_param = fields  # None -> scan dir; list -> standard name first

        path = find_cutout_file(cutout_dir, snapNum, ID, fields=fields_param)
        run = infer_run_from_dir(cutout_dir, basePath=self.basePath)
        container, info = _load_cutout(
            path, run=run, fields=fields, float32=float32)

        # mirror the state load_particle leaves behind, so __getitem__,
        # center(), faceon(), ... keep working on the same instance
        self.ID = self._parse_id(ID)
        self.container = container
        self.properties = container.properties
        self.snap_offsets_lenType = {single_id: {} for single_id in self.ID}
        self.galaxy_index = {
            single_id: {
                fam: slice(0, n)
                for fam, n in info["NumPart"].items()
            }
            for single_id in self.ID
        }
        self.partTypes = list(info["NumPart"].keys())
        return self.container

    def _default_cutout_dir(self):
        import os

        bp = self.basePath.rstrip('/')
        if bp.endswith('/output'):
            return os.path.join(os.path.dirname(bp), 'cutouts')
        return os.path.join(bp, 'cutouts')
    
    def load_group_catalog(self, ID, groupType='Subhalo'):
        """
        ID = self._parse_id(ID)
        if isinstance(groupType, str):
            groupType = [groupType] * len(ID)
        if getattr(self, 'ID') and ID != self.ID:
            raise Warning("Load ID's group catalog is different from particle, \
                            please care the sequence or subhalo/halo id!")
        """
        #for single_id, group_type in zip(self.ID, groupType):
        #self.group_catalog[single_id] = SimDict()
        single_id = ID
        if groupType == 'Subhalo':
            gc = il.groupcat.loadSingle(self.basePath, self.snapNum, haloID=-1, subhaloID=single_id)
        elif groupType == 'Group':
            gc = il.groupcat.loadSingle(self.basePath, self.snapNum, haloID=single_id, subhaloID=-1)
        for i in gc:
            try:
                self.group_catalog[i] = SimArray(gc[i], get_groupcat_field_unit(i))
                self.group_catalog[i].sim = self.container
            except:
                continue

    def GC_physical_units(self, distance='kpc', velocity='km s^-1', mass='Msol'):
        """
        Converts the units of the group catalog (GC) properties to physical units.

        This method updates the `GC` attribute of the `Subhalo` instance to use physical units
        for its properties, based on predefined unit conversions and the current unit context.

        Conversion is applied only to properties that are not listed in `NotneedtransGCPa`.

        Notes:
        -----
        - `self.ancestor.properties['baseunits']` provides the base units for dimensional analysis.
        - The dimensional projection and conversion are handled using the `units` library.
        - Properties listed in `NotneedtransGCPa` are skipped during the conversion process.
        """
        NotneedtransGCPa = [
            'SubhaloSFR',
            'SubhaloSFRinHalfRad',
            'SubhaloSFRinMaxRad',
            'SubhaloSFRinRad',
            'SubhaloStellarPhotometrics',
            'GroupSFR',
        ]
        dims = [units.kpc, units.km/units.s, units.Msol, units.a, units.h]
        urc = len(dims) - 2
        for k in list(self.group_catalog):
            if k in NotneedtransGCPa:
                continue
            v = self.group_catalog[k]
            if isinstance(v, units.UnitBase):
                try:
                    new_unit = v.dimensional_project(dims)
                except units.UnitsException:
                    continue
                new_unit = reduce(
                    lambda x, y: x * y, [a**b for a, b in zip(dims, new_unit[:urc])]
                )
                new_unit *= v.ratio(new_unit, **self.conversion_context())
                self.group_catalog[k] = new_unit
            if isinstance(v, SimArray):
                if (v.units is not None) and (v.units is not units.no_unit):
                    try:
                        d = v.units.dimensional_project(dims)
                    except units.UnitsException:
                        return
                    new_unit = reduce(
                        lambda x, y: x * y, [a**b for a, b in zip(dims, d[:urc])]
                    )
                    if new_unit != v.units:
                        self.group_catalog[k].convert_units(new_unit)

    def center(self, cen = None, vel_cen=None, with_velocity=True, return_cen=False, mode: str = 'ssc', cen_size='2 kpc' ,**kwargs) -> SimSnap:
        if cen is None:
            pynbody.analysis.center(self.container, mode=mode, wrap=True, with_velocity=with_velocity, return_cen=False, cen_size="2 kpc")
            if return_cen:
                print("Be cautious: have not solve this return_cen but not moving snapshot.")
            return self.container
        else:
            self.container.translate(-cen)
            # Explicit catalog centers bypass pynbody.analysis.center(), so
            # apply the minimum-image convention ourselves for periodic data.
            # The box length must be converted to the translated coordinates'
            # unit before wrapping every particle family together.
            boxsize = self.container.properties.get('boxsize')
            if boxsize is not None:
                positions = self.container['pos']
                if isinstance(boxsize, SimArray):
                    boxsize = boxsize.in_units(positions.units)
                boxsize = float(np.asarray(boxsize))
                if np.isfinite(boxsize) and boxsize > 0:
                    for start in range(0, len(positions), 262144):
                        block = positions[start:start + 262144]
                        block -= boxsize * np.rint(block / boxsize)
            if with_velocity:
                if vel_cen is None:
                    cen = self.container.star[filt.Sphere(cen_size)]
                    if len(cen) < 5:
                        print("Insufficient particles around center to get velocity, \
                        try to use SubhaloVel")
                        if getattr(self, "group_catalog"):
                            vcen = self.group_catalog['SubhaloVel']
                            if vcen.units != self.container['vel'].units:
                                raise ValueError("SubhaloVel units != Vel units, Please using GC_physical_units")
                        else:
                            raise ValueError("Insufficient particles around center to get velocity and \
                                            do not find SubhaloVel.")
                    else:
                        vcen = (cen['vel'].transpose() * cen['mass']).sum(axis=1) / cen['mass'].sum()
                        vcen.units = cen['vel'].units
                    self.container.offset_velocity(-vcen)
                else:
                    self.container.offset_velocity(-vel_cen)
            if return_cen:
                return self.container, cen, vel_cen
            else:
                return self.container 
    
    def faceon(self, align_with='star', range: Tuple[float, float] = (2, 30), as_context: bool = False, **kwargs):
        rmin, rmax = range
        if align_with == 'star':
            family = self.container.s
        elif align_with == 'gas':
            family = self.container.g
        elif align_with == 'dm':
            family = self.container.dm
        else:
            raise ValueError(f"Unknown family to align with: {align_with}")

        selected_region = family[(family['r'] >= rmin) & (family['r'] <= rmax)]
        if len(selected_region) <= 10:
            warnings.warn(
                f"Too few particles in radial range {rmin}-{rmax} kpc for {align_with}",
                RuntimeWarning
            )
            selected_region = family
        angmom = pynbody.analysis.angmom.ang_mom_vec(selected_region)
        trans = pynbody.analysis.angmom.calc_faceon_matrix(angmom)

        # Check the Transformation matrix.
        if not np.allclose(trans.T @ trans, np.eye(3), atol=1e-6):
            warnings.warn(
                f"Transformation matrix is not orthogonal",
                RuntimeWarning
            )
            trans = np.eye(3)

        if not as_context:
            _BlockRotation(self.container, trans)
            self._original_transform = np.asarray(trans).copy()
            return self.container

        @contextmanager
        def _context():
            try:
                _BlockRotation(self.container, trans)
                yield self.container
            finally:
                _BlockRotation(self.container, trans.T)
        return _context()

    def sideon(self, range: Tuple[float, float] = (2,30), **kwargs) -> SimSnap:
        rmin, rmax = range[0], range[1]
        selected_region = self.container.s[(self.container.s['r'] >= rmin) & (self.container.s['r'] <= rmax)]

        angmom = pynbody.analysis.angmom.ang_mom_vec(selected_region)
        trans = pynbody.analysis.angmom.calc_sideon_matrix(angmom)
        self.container.rotate(trans)
    
    def dump_container(self, file_name=None):
        if file_name is None:
            file_name = f"./{self.properties['run']}_{self.snapNum}.hdf5"
        import h5py
        target_families = ['star']
        target_fields   = ['pos', 'vel', 'mass', 'iord', 'aform', 'phi', 'jc', 'label', 'prob']
        with h5py.File(file_name, "w") as f:
            gp = f.create_group("properties")
            for k, v in self.container.properties.items():
                if isinstance(v, SimArray):
                    d = gp.create_dataset(k, data=v)
                    d.attrs["units"] = str(v.units)
                else:
                    gp.attrs[k] = v
            for family in self.container.families():
                if family.name in target_families:
                    fs = self.container[family]
                    g = f.create_group(family.name)
                    for field in fs.keys():
                        if field in target_fields:
                            arr = fs[field]
                            d = g.create_dataset(field, data=arr)
                            if isinstance(arr, SimArray):
                                d.attrs["units"] = str(arr.units)

    def load_container(self, file_name, store_in_instance=False):
        import h5py
        from pynbody.units import NoUnit
        with h5py.File(file_name, "r") as f:
            counts = {
                family: len(f[family]["pos"])
                for family in f
                if family != "properties"
            }

            container = pynbody.new(**counts)

            if "properties" in f:
                gp = f["properties"]
                container.properties.update(gp.attrs)

                for k in gp:
                    d = gp[k]
                    arr = SimArray(d[...], units=d.attrs.get("units", NoUnit()) if d.attrs.get("units") != "NoUnit()" else NoUnit())
                    arr.sim = container
                    container.properties[k] = arr

            for family in counts:
                fs = getattr(container, family)
                g = f[family]
                for field in g:
                    d = g[field]
                    fs[field] = SimArray(d[...], units=d.attrs.get("units", NoUnit()) if d.attrs.get("units") != "NoUnit()" else NoUnit())
        if store_in_instance: 
            self.container = container
            self.properties = self.container.properties
            for i in self.properties:
                if isinstance(self.properties[i], SimArray):
                    self.properties[i].sim = self.container
        return container

    def _set_snapshot_properties(self):
        """
        Get the simulation properties 
        """
        run    = self.basePath.rstrip('/').split('/')[-2]
        header = il.groupcat.loadHeader(self.basePath, self.snapNum)

        self.properties = SimDict()
        self.properties['filedir'] = self.basePath
        self.properties['Snapshot'] = self.snapNum
        self.properties.update({
            'run': run,
            'a': header['Time'],
            'h': header['HubbleParam'],
            'Redshift': header['Redshift'],
            'omegaM0': header['Omega0'],
            'omegaL0': header['OmegaLambda'],
            'boxsize': SimArray(header['BoxSize'], UnitComvingLength), 
        })

        eps, mDM = get_eps_mDM(self.properties)
        self.properties['mDM'] = mDM 
        self.properties['eps'] = eps 
        self.properties['standard_units'] = [
                'nH',
                'Halpha',
                'em',
                'ne',
                'temp',
                'mu',
                'c_n_sq',
                'p',
                'cs',
                'c_s',
                'acc',
                'phi',
                'age',
                'tform',
                'SubhaloPos',
                'sfr',
        ]
    
    def _set_load_particle_fields(self, template='default'):
        if isinstance(template, str):
            if template == 'default':
                field = {}
                field['star'] = ['Coordinates', 'Velocities', 'Masses']
                field['gas']  = ['Coordinates', 'Velocities', 'Masses']
                field['dm']   = ['Coordinates', 'Velocities', 'Masses']
            elif template == 'potential':
                field = {}
                field['star'] = ['Coordinates', 'Velocities', 'Masses']
                field['gas']  = ['Coordinates', 'Masses']
                field['dm']   = ['Coordinates', 'Masses']
            else:
                print("Not include this template, using default.")
                field = {}
                field['star'] = ['Coordinates', 'Velocities', 'Masses']
                field['gas']  = ['Coordinates', 'Velocities', 'Masses']
                field['dm']   = ['Coordinates', 'Velocities', 'Masses']
        elif isinstance(template, dict):
            field = template
        self.load_particle_fields = field
        self.partTypes = list(field.keys())
    
    def _parse_id(self, ids):
        if isinstance(ids, (int, np.integer)):
            return [int(ids)]

        if isinstance(ids, Iterable) and not isinstance(ids, (str, bytes)):
            parsed = []
            for i in ids:
                if isinstance(i, (int, np.integer)):
                    parsed.append(int(i))
                else:
                    raise TypeError(f"Invalid ID element in iterable: {i!r} (type {type(i).__name__})")
            return parsed

        raise TypeError(f"Invalid ID type: {type(ids)}")

    def _calculate_galaxy_index(self):
        self.galaxy_index = {}

        cursor = {
            'star': 0,
            'gas': 0,
            'dm': 0,
            'bh': 0
        }

        for single_id in self.ID:

            self.galaxy_index[single_id] = {}
            lenType = self.snap_offsets_lenType[single_id]['lenType']

            # gas
            if lenType[0] > 0:
                start = cursor['gas']
                stop = start + lenType[0]
                self.galaxy_index[single_id]['gas'] = slice(start, stop)
                cursor['gas'] = stop

            # dm
            if lenType[1] > 0:
                start = cursor['dm']
                stop = start + lenType[1]
                self.galaxy_index[single_id]['dm'] = slice(start, stop)
                cursor['dm'] = stop

            # star
            if lenType[4] > 0:
                start = cursor['star']
                stop = start + lenType[4]
                self.galaxy_index[single_id]['star'] = slice(start, stop)
                cursor['star'] = stop

            # bh
            if lenType[5] > 0:
                start = cursor['bh']
                stop = start + lenType[5]
                self.galaxy_index[single_id]['bh'] = slice(start, stop)
                cursor['bh'] = stop
    
    def _get_galaxy_view(self, ids):
        ids = self._parse_id(ids)
        subs = []

        for id in ids:
            if id not in self.ID:
                raise ValueError(f"id {id} not loaded")
            for fname, sl in self.galaxy_index[id].items():
                family = getattr(self.container, fname)
                subs.append(family[sl])

        if not subs:
            raise RuntimeError("No particles found")

        galaxy_view = subs[0]
        for sub in subs[1:]:
            galaxy_view = galaxy_view.union(sub)

        return galaxy_view
