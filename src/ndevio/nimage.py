"""Additional functionality for BioImage objects to be used in napari-ndev."""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np
from bioio import BioImage

from ._deprecation import warn_deprecated
from .bioio_plugins._manager import raise_unsupported_with_suggestions
from .utils._channel_display import display_from_ome, display_from_omero
from .utils._colormap_utils import RGB
from .utils._layer_metadata import LayerAttrs, build_layer_attrs
from .utils._layer_types import SavedLayerType, recorded_layer_types
from .utils._layer_utils import build_layer_tuple, file_stem
from .utils._zarr_labels import (
    LABELS_SKIPPED,
    LabelImage,
    read_label,
    read_labels,
)

if TYPE_CHECKING:
    import dask.array as da
    import xarray as xr
    import zarr
    from bioio_base.reader import Reader
    from bioio_base.types import ArrayLike, ImageLike
    from npe2.types import LayerName

    from .utils._channel_display import ChannelDisplay
    from .utils._layer_types import FullLayerDataTuple

logger = logging.getLogger(__name__)

SAMPLES_DIM = 'S'
# Sample counts napari can draw as one RGB(A) layer.
RGB_SIZES = (3, 4)


def _is_default_channel_name(name: str, index: int) -> bool:
    """Whether a reader made *name* up, e.g. ``0`` or ``Channel:0:0``.

    A number that isn't the channel's own, such as ``488``, is a real name.
    """
    return not name or bool(re.fullmatch(rf'(Channel:(.*:)?)?{index}', name))


@runtime_checkable
class _TakesChunkDims(Protocol):
    """A bioio reader that lets the caller say what one dask task loads."""

    chunk_dims: list[str]


class nImage(BioImage):
    """
    An nImage is a BioImage with additional functionality for napari.

    Extends BioImage to provide napari-ready layer data with proper scale,
    axis labels, and units derived from bioimaging metadata.

    Parameters
    ----------
    image : ImageLike
        Image to be loaded. Can be a path to an image file, a numpy array,
        or an xarray DataArray.
    reader : type[Reader] | Sequence[type[Reader]], optional
        Reader class or priority list of readers. No other reader is tried
        if these can't read the image. If not provided, bioio's default
        deterministic reader priority is used.
    **kwargs
        Additional arguments passed to BioImage.

    Attributes
    ----------
    path : str | None
        Path or URI to the source file, or None if created from array data.
        Always a plain string — local paths are stored as-is, ``file://`` URIs
        are normalised to their path component, and remote URIs (``s3://``,
        ``https://``, …) are kept verbatim.  Use ``_is_remote`` to distinguish
        local from remote.

    Examples
    --------
    Basic usage with file path:

    >>> img = nImage("path/to/image.tiff")
    >>> for layer_tuple in img.get_layer_data_tuples():
    ...     layer = Layer.create(*layer_tuple)
    ...     viewer.add_layer(layer)

    Access layer attributes:

    >>> img.layer_attrs.scale        # (1.0, 0.2, 0.2), physical scale
    >>> img.layer_attrs.axis_labels  # ('Z', 'Y', 'X')
    >>> img.layer_attrs.units        # ('µm', 'µm', 'µm')

    """

    # Class-level type hints for instance attributes
    path: str | None
    _is_remote: bool
    _reference_xarray: xr.DataArray | None
    _layer_data: list[ArrayLike] | None
    _layer_attrs: LayerAttrs | None
    _use_dask_cache: bool | None

    def __init__(
        self,
        image: ImageLike,
        reader: type[Reader] | Sequence[type[Reader]] | None = None,
        **kwargs: Any,
    ) -> None:
        """Initialize an nImage with an image, and optionally a reader."""
        from bioio_base.exceptions import UnsupportedFileFormatError

        # Strip trailing slashes from string paths/URLs (e.g. `store.zarr/`)
        # so that bioio's extension-based reader detection works correctly.
        if isinstance(image, str):
            image = image.rstrip('/')

        try:
            super().__init__(image, reader=reader, **kwargs)
        except UnsupportedFileFormatError:
            # With an explicit reader, bioio's error already says what failed.
            if reader is not None or not isinstance(image, str | Path):
                raise
            from .bioio_plugins._bioformats2raw import reader_for

            reader = reader_for(image, kwargs.get('fs_kwargs') or {})
            if reader is None:
                raise_unsupported_with_suggestions(image)
            super().__init__(image, reader=reader, **kwargs)

        # bioio opens an OME-Zarr plate, but finds nothing to read in it.  This
        # is no UnsupportedFileFormatError, because no other reader would help.
        if not self.scenes:
            from .bioio_plugins._bioformats2raw import no_images_message

            raise ValueError(no_images_message(image, self.metadata))

        # Load one YX plane per dask task by default, so moving through Z
        # doesn't load the whole volume.  This is set here and not passed to
        # __init__, because bioio has only now picked the reader, and not every
        # reader takes chunk_dims (OME-Zarr uses the chunks in the file).
        # Setting it now is in time: readers use it when they load data.
        used_reader = self.reader
        if 'chunk_dims' not in kwargs and isinstance(
            used_reader, _TakesChunkDims
        ):
            used_reader.chunk_dims = ['Y', 'X']

        # Instance state
        self._reference_xarray = None
        self._layer_data = None
        self._layer_attrs = None
        self._use_dask_cache = None
        # What the user may wonder about in the layers made last.  Short,
        # because napari's popups cut off after some 50 characters.
        self._notes: list[str] = []
        self._initialize_source_state(image)

        # Any compatibility warnings for old formats should be emitted at this point
        # Cheaply check without imports by looking at the reader's module name
        if used_reader.__module__.startswith('bioio_ome_zarr'):
            from bioio_ome_zarr import Reader as OmeZarrReader

            from .bioio_plugins._compatibility import (
                apply_ome_zarr_compat_patches,
            )

            if isinstance(used_reader, OmeZarrReader):
                apply_ome_zarr_compat_patches(used_reader)

    def _initialize_source_state(self, image: ImageLike) -> None:
        """Populate local path/remote state from the original image input."""
        if not isinstance(image, str | Path):
            self.path = None
            self._is_remote = False
            return

        import fsspec
        from fsspec.implementations.local import LocalFileSystem

        source = str(image)
        fs, resolved = fsspec.url_to_fs(source)
        if isinstance(fs, LocalFileSystem):
            # Normalise file:// URIs and any platform variations to an
            # OS-native path string so Path(self.path) always round-trips.
            self.path = str(Path(resolved))
            self._is_remote = False
            return
        # Remote URI (s3://, https://, gc://, …) — keep verbatim.
        self.path = source
        self._is_remote = True

    def set_scene(self, scene_id: str | int) -> None:
        """Switch the operating scene, invalidating cached layer data.

        Extends :meth:`BioImage.set_scene` so that switching scenes clears
        this image's lazy ``reference_xarray`` / ``layer_data`` /
        ``_layer_attrs`` caches, which are scene-specific.  Callers (scene
        widget, reader's open-all-scenes path) get correct reload behaviour
        without reaching into privates.

        Parameters
        ----------
        scene_id : str | int
            The scene id (string) or scene index (integer) to switch to.

        """
        super().set_scene(scene_id)
        self._reference_xarray = None
        self._layer_data = None
        self._layer_attrs = None

    def _fits_in_memory(self, nbytes: int | None = None) -> bool:
        """Return True if *nbytes* fits comfortably in RAM.

        The default is the uncompressed size of the image.
        """
        if self.path is None:
            return True

        from psutil import virtual_memory

        from ._settings import get_ndevio_settings

        max_bytes = float(get_ndevio_settings().reader.max_in_mem_gb) * 1e9
        available = virtual_memory().available
        # xr.DataArray.nbytes = shape × dtype.itemsize — no IO, dask-safe
        uncompressed = (
            self.xarray_dask_data.nbytes if nbytes is None else nbytes
        )
        return uncompressed <= max_bytes and uncompressed < 0.3 * available

    @property
    def _use_dask(self) -> bool:
        """True when all data access for this image should be dask-backed.

        Multiscale images always use dask for memory efficiency.  Single-
        resolution remote images always use dask.  Single-resolution local
        images use dask when their uncompressed footprint would not fit
        comfortably in RAM.
        """
        if self._use_dask_cache is None:
            self._use_dask_cache = (
                len(self.resolution_levels) > 1
                or self._is_remote
                or not self._fits_in_memory()
            )
        return self._use_dask_cache

    @property
    def xarray_data(self) -> xr.DataArray:
        """The pixels, read into memory once.

        After reading a file, bioio and its reader each replace their lazy
        dask array by one made from the pixels, and dask copies them.  An
        image would take three times its size in memory.  Putting the lazy
        arrays back frees the copies.
        """
        if self._xarray_data is not None or self.path is None:
            return super().xarray_data
        lazy, reader_lazy = self.xarray_dask_data, self.reader.xarray_dask_data
        pixels = super().xarray_data
        self._xarray_dask_data = lazy
        self.reader._xarray_dask_data = reader_lazy
        return pixels

    @property
    def reference_xarray(self) -> xr.DataArray:
        """Image data as xarray DataArray for metadata determination.

        Lazily loads xarray on first access. Uses in-memory or dask array
        based on file size (determined automatically).

        Returns
        -------
        xr.DataArray
            Squeezed xarray for napari dimensions.

        Notes
        -----
        BioImage.xarray_data and BioImage.xarray_dask_data automatically
        handle mosaic tile reconstruction when reconstruct_mosaic=True
        (the default). No special mosaic handling needed here.

        """
        if self._reference_xarray is None:
            # Ensure we're at the highest-res level for metadata consistency
            current_res = self.current_resolution_level
            self.set_resolution_level(0)
            try:
                self._reference_xarray = _orient_samples(
                    (
                        self.xarray_dask_data
                        if self._use_dask
                        else self.xarray_data
                    ).squeeze()
                )
            finally:
                self.set_resolution_level(current_res)
        return self._reference_xarray

    @property
    def layer_data(self) -> list[ArrayLike]:
        """Image data arrays shaped for napari, one per resolution level.

        Returns a list of arrays ordered from highest to lowest resolution.
        For single-resolution images the list has one element.
        napari automatically treats multi-element lists as multiscale data.

        Multiscale images are always dask-backed for memory efficiency.
        Single-resolution images use numpy or dask based on file size.

        Returns
        -------
        list[ArrayLike]
            Squeezed image arrays (C dim retained for multichannel split
            in :meth:`get_layer_data_tuples`).

        """
        if self._layer_data is None:
            self._layer_data = self._build_layer_data()
        return self._layer_data

    def _build_layer_data(self) -> list[ArrayLike]:
        """Build the list of arrays for all resolution levels."""
        current_res = self.current_resolution_level
        levels = self.resolution_levels
        use_dask = self._use_dask

        # Determine which dims to keep from level 0's squeezed metadata.
        # Using isel instead of squeeze ensures all levels have
        # consistent ndim (lower levels may have extra singleton spatial dims
        # that squeeze would incorrectly remove).
        ref = self.reference_xarray
        keep_dims = set(ref.dims)

        arrays: list[ArrayLike] = []
        try:
            for level in levels:
                self.set_resolution_level(level)
                xr_data = (
                    self.xarray_dask_data if use_dask else self.xarray_data
                )
                indexer = {d: 0 for d in xr_data.dims if d not in keep_dims}
                arrays.append(_orient_samples(xr_data.isel(indexer)).data)
        finally:
            self.set_resolution_level(current_res)
        return arrays

    @property
    def is_rgb(self) -> bool:
        """True when the layer data ends in a Samples dim napari can draw.

        A reader reporting a Samples (``S``) dim is not enough: napari only
        draws 3 (RGB) or 4 (RGBA) samples.  TIFFs whose tags claim another
        count (e.g. a ``(3, 35, Y, X)`` stack written as 35 samples per
        pixel) are opened as ordinary stacks instead, with ``S`` moved in
        front of ``Y`` and ``X`` so it becomes a slider.

        Only the size counts, not where ``S`` is: planar RGB files store it
        first.  Uses metadata only, no data load.

        """
        return (
            SAMPLES_DIM in self.dims.order
            and getattr(self.dims, SAMPLES_DIM) in RGB_SIZES
        )

    @property
    def channel_names(self) -> list[str]:
        """The channel names, as plain strings (bioio can give numpy ones)."""
        # pyrefly: ignore[unnecessary-type-conversion]
        return [str(name) for name in super().channel_names]

    @property
    def squeezed_dims(self) -> str:
        """The dimensions longer than 1, without channels and samples.

        Examples
        --------
        >>> nImage("zstack.tiff").squeezed_dims  # T=1, C=2, Z=5, Y=10, X=10
        'ZYX'

        """
        return ''.join(
            dim
            for dim, size in self.dims.items()
            if size > 1 and dim not in ('C', SAMPLES_DIM)
        )

    @property
    def _scene_names(self) -> list[str]:
        """Each scene's name in the OME metadata, or else bioio's name.

        For an OME-TIFF bioio gives the ID, such as ``Image:0``.
        """
        ome = self.layer_attrs.metadata.get('ome_metadata')
        names = [image.name for image in getattr(ome, 'images', ())]
        return [
            scene if i >= len(names) or names[i] is None else names[i]
            for i, scene in enumerate(self.scenes)
        ]

    @property
    def path_stem(self) -> str:
        """Filename stem derived from path or URI, used in layer names.

        Returns
        -------
        str
            The file name without its extension (``.ome.zarr`` counts as
            one) or parent path, or ``'unknown'`` when the image was created
            from array data.

        Examples
        --------
        >>> nImage("/data/cells.ome.tiff").path_stem
        'cells'
        >>> nImage("s3://bucket/experiment/image.zarr").path_stem
        'image'

        """
        if self.path is None:
            return 'unknown'
        if self._is_remote:
            from pathlib import PurePosixPath
            from urllib.parse import urlparse

            return file_stem(PurePosixPath(urlparse(self.path).path))
        return file_stem(Path(self.path))

    @property
    def _layer_channel_names(self) -> list[str]:
        """One name per channel, even when the reader gives too few.

        An OME-Zarr store with no ``omero`` block gives one name for any
        number of channels.  Missing names become the channel index.
        """
        names = list(self.channel_names or [])[: self.dims.C]
        return names + [str(i) for i in range(len(names), self.dims.C)]

    @property
    def _base_layer_name(self) -> str:
        """The file, after the scene if there are several.

        A scene without a name of its own is ``scene0``.
        """
        if len(self.scenes) == 1:
            return self.path_stem
        i, scenes = self.current_scene_index, self._scene_names
        scene = scenes[i]
        # tifffile names them Image0
        if scene in ('', str(i), f'Image:{i}', f'Image{i}'):
            scene = f'scene{i}'
        elif scenes.count(scene) > 1:
            scene = f'{i} :: {scene}'
        return f'{scene} :: {self.path_stem}'

    @property
    def layer_names(self) -> list[str]:
        """Per-channel layer names for napari.

        Returns one name per channel (or one for RGB), without the label
        images that :meth:`get_layer_data_tuples` adds. A name has the
        channel, the scene if there are several, and :attr:`path_stem`,
        with ``' :: '`` between them.

        A channel without a name in the file is ``ch0``, or left out when it
        is the only one.

        Returns
        -------
        list[str]
            e.g. ``['membrane :: cells', 'nuclei :: cells']`` for a
            2-channel file, or ``['cells']`` for one unnamed channel.

        Examples
        --------
        >>> nImage("cells.ome.tiff").layer_names
        ['membrane :: cells', 'nuclei :: cells']

        """
        base_name = self._base_layer_name

        # RGB (Samples dim): single layer, no channel prefix
        if self.is_rgb:
            return [base_name]

        # Metadata only, no data load
        channel_names = self._layer_channel_names

        # Single channel (C=1 is squeezed out of layer_data)
        if self.dims.C == 1:
            (name,) = channel_names
            # Saving a layer named after its file gives the channel that name.
            if _is_default_channel_name(name, 0) or name == self.path_stem:
                return [base_name]
            return [f'{name} :: {base_name}']

        # Multichannel
        return [
            f'ch{i} :: {base_name}'
            if _is_default_channel_name(name, i)
            else f'{name} :: {base_name}'
            for i, name in enumerate(channel_names)
        ]

    @property
    def layer_attrs(self) -> LayerAttrs:
        """What the current scene's layers have in common.

        Each field has the name of the napari layer attribute it is for:
        ``axis_labels``, ``scale``, ``units`` and ``metadata``.  The Channel
        and singleton dimensions are left out.

        Examples
        --------
        >>> img = nImage("timelapse.tiff")  # T=3, Z=1, Y=10, X=10
        >>> img.layer_attrs.axis_labels
        ('T', 'Y', 'X')
        >>> img.layer_attrs.scale
        (2.0, 0.2, 0.2)
        >>> img.layer_attrs.units
        ('s', 'µm', 'µm')

        """
        # Computed on first access; set_scene() clears it.
        if self._layer_attrs is None:
            self._layer_attrs = build_layer_attrs(
                self, self.reference_xarray.dims, rgb=self.is_rgb
            )
        return self._layer_attrs

    @property
    def layer_scale(self) -> tuple[float, ...]:
        """Deprecated since 0.11: use ``layer_attrs.scale``."""
        warn_deprecated(
            'nImage.layer_scale',
            'nImage.layer_attrs.scale',
            since='0.11',
            window='2027-Q2',
        )
        return self.layer_attrs.scale

    @property
    def layer_axis_labels(self) -> tuple[str, ...]:
        """Deprecated since 0.11: use ``layer_attrs.axis_labels``."""
        warn_deprecated(
            'nImage.layer_axis_labels',
            'nImage.layer_attrs.axis_labels',
            since='0.11',
            window='2027-Q2',
        )
        return self.layer_attrs.axis_labels

    @property
    def layer_units(self) -> tuple[str | None, ...]:
        """Deprecated since 0.11: use ``layer_attrs.units``."""
        warn_deprecated(
            'nImage.layer_units',
            'nImage.layer_attrs.units',
            since='0.11',
            window='2027-Q2',
        )
        return self.layer_attrs.units

    @property
    def layer_metadata(self) -> dict[str, Any]:
        """Deprecated since 0.11: use ``layer_attrs.metadata``."""
        warn_deprecated(
            'nImage.layer_metadata',
            'nImage.layer_attrs.metadata',
            since='0.11',
            window='2027-Q2',
        )
        return self.layer_attrs.metadata

    @property
    def _channel_display(self) -> tuple[ChannelDisplay, ...]:
        """Per channel, the colour, contrast and visibility the file states."""
        metadata = self.layer_attrs.metadata
        # Only OME-Zarr readers give a zarr group's metadata, with attributes.
        attrs = getattr(metadata['raw_image_metadata'], 'attributes', None)
        return display_from_omero(
            attrs, self.dtype, self._notes
        ) or display_from_ome(
            metadata.get('ome_metadata'), self.current_scene_index, self._notes
        )

    @property
    def _zarr_group(self) -> zarr.Group | None:
        """The group of an OME-Zarr image, None for other formats."""
        return getattr(self.reader, '_zarr', None)  # only bioio-ome-zarr

    @property
    def _zarr_attrs(self) -> dict[str, Any]:
        """The attributes of an OME-Zarr image, empty for other formats."""
        raw = self.layer_attrs.metadata['raw_image_metadata']
        return getattr(raw, 'attributes', None) or {}

    @property
    def _is_label_image(self) -> bool:
        """Whether the whole image is an OME-Zarr label image."""
        attrs = self._zarr_attrs
        # napari refuses labels that aren't integers.
        return (
            'image-label' in attrs.get('ome', attrs)
            and self.dtype.kind in 'iub'
        )

    @property
    def _recorded_layer_types(self) -> list[SavedLayerType]:
        """Per channel, the type that the file records, else ``'image'``.

        OME-Zarr has a word for a whole image of labels, but not for one
        channel, so ndevio's writers record those.
        """
        if self._is_label_image:
            return ['labels'] * self.dims.C
        return recorded_layer_types(
            self.layer_attrs.metadata['raw_image_metadata'],
            self.current_scene_index,
            self.dims.C,
        )

    def create_id_string(self, identifier: str) -> str:
        """
        Create an ID string for the current scene, to name saved files.

        Parameters
        ----------
        identifier : str
            The start of the ID, usually the file's stem.

        Returns
        -------
        str
            ``'{identifier}__{scene_idx}__{scene_name}'``, with the scene's
            name from the OME metadata if it has one.

        Examples
        --------
        >>> img.create_id_string('test')
        'test__0__Image:0'

        """
        i = self.current_scene_index
        return f'{identifier}__{i}__{self._scene_names[i]}'

    def get_layer_data_tuples(
        self,
        layer_type: LayerName | None = None,
        channel_types: Mapping[str, LayerName] | None = None,
        channel_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> list[FullLayerDataTuple]:
        """Build layer data tuples for napari.

        Splits multichannel data into separate layers, each with appropriate
        metadata. A channel is an image unless the file was saved by ndevio
        as labels, or the arguments below say otherwise: bioio can't tell
        labels from images.

        Label images stored inside an OME-Zarr image are added after the
        channels, as Labels layers.  The arguments below don't affect them.

        Parameters
        ----------
        layer_type : str, optional
            Override layer type for ALL channels. Valid values: 'image',
            'labels', 'shapes', 'points', 'surface', 'tracks', 'vectors'.
            Takes precedence over channel_types.
        channel_types : dict[str, str], optional
            Layer types by channel name. Channels left out keep theirs.
            e.g., {"DAPI": "image", "nuclei_mask": "labels"}
            Ignored if layer_type is set.
        channel_kwargs : dict[str, dict], optional
            Per-channel napari kwargs overrides.
            e.g., {"DAPI": {"colormap": "blue", "contrast_limits": (0, 1000)}}
            These override the automatically generated metadata and the
            colours, contrast limits and visibility stored in the file.

        Returns
        -------
        list[FullLayerDataTuple]
            List of (data, metadata, layer_type) tuples.

        Examples
        --------
        Add layers to napari:

        >>> from napari.layers import Layer
        >>> img = nImage("path/to/image.tiff")
        >>> for ldt in img.get_layer_data_tuples():
        ...     viewer.add_layer(Layer.create(*ldt))

        Mixed image/labels:

        >>> img.get_layer_data_tuples(
        ...     channel_types={"DAPI": "image", "nuclei_mask": "labels"}
        ... )

        See Also
        --------
        napari.layers.Layer.create : Creates a layer from a LayerDataTuple.
        https://napari.org/dev/plugins/building_a_plugin/guides.html

        """
        self._notes = []
        root = self._zarr_group
        if (
            root is not None
            and self._is_label_image
            and not (layer_type or channel_types or channel_kwargs)
        ):
            try:
                return [self._label_image_tuple(root)]
            except KeyError as e:
                # No axes, in an old or invalid file.  bioio guesses them.
                logger.warning('Opening labels without their %s.', e)
        channels = self._channel_layer_tuples(
            layer_type, channel_types, channel_kwargs
        )
        if all(kwargs.get('visible') is False for _, kwargs, _ in channels):
            self._notes.append('Every channel is stored as hidden.')
        return [*channels, *self._label_layer_tuples()]

    def _label_image_tuple(self, root: zarr.Group) -> FullLayerDataTuple:
        """The Labels layer of an OME-Zarr that is itself a label image."""
        attrs = self._zarr_attrs
        multiscale = attrs.get('ome', attrs)['multiscales'][0]
        name = multiscale.get('name') or 'labels'
        label = read_label(root, name, self.reference_xarray.dims)
        return self._label_tuple(label, self._base_layer_name)

    def _label_layer_tuples(self) -> list[FullLayerDataTuple]:
        """Labels layers for the label images inside an OME-Zarr image."""
        root = self._zarr_group
        if root is None:
            return []

        tuples = []
        for label in read_labels(
            root, self.reference_xarray.dims, self._notes
        ):
            try:
                tuples.append(self._label_tuple(label, self._base_layer_name))
            except Exception as e:  # noqa: BLE001 - e.g. a damaged chunk
                logger.warning('Skipping label image %r: %s', label.name, e)
                self._notes.append(LABELS_SKIPPED)
        return tuples

    def _label_tuple(
        self, label: LabelImage, source: str
    ) -> FullLayerDataTuple:
        """One Labels layer, in memory if it fits, named after *source*."""
        image_units = dict(
            zip(
                self.layer_attrs.axis_labels,
                self.layer_attrs.units,
                strict=True,
            )
        )
        data: ArrayLike | list[da.Array] = label.levels
        full = label.levels[0]
        nbytes = math.prod(full.shape) * full.dtype.itemsize
        if not self._is_remote and self._fits_in_memory(nbytes):
            # napari can only paint on a single level, in memory.
            data = np.asarray(full)
        elif len(label.levels) > 1:
            kind = 'Remote' if self._is_remote else 'Large'
            self._notes.append(f'{kind} multiscale labels are read-only.')
        colormap = label.colormap(self._notes)
        return build_layer_tuple(
            data,
            layer_type='labels',
            name=f'{label.name} :: {source}',
            metadata=self.layer_attrs.metadata,
            scale=label.scale,
            axis_labels=label.axis_labels,
            # A layer without units makes napari drop everyone's.
            units=tuple(
                unit or image_units.get(axis)
                for axis, unit in zip(
                    label.axis_labels, label.units, strict=True
                )
            ),
            extra_kwargs={'colormap': colormap} if colormap else None,
        )

    def _channel_layer_tuples(
        self,
        layer_type: LayerName | None,
        channel_types: Mapping[str, LayerName] | None,
        channel_kwargs: Mapping[str, Mapping[str, Any]] | None,
    ) -> list[FullLayerDataTuple]:
        """One layer per channel (or one RGB layer) of the current scene."""
        ref = self.reference_xarray
        data = self.layer_data
        names = self.layer_names
        layer_meta = self.layer_attrs
        base_metadata = layer_meta.metadata
        scale = layer_meta.scale
        axis_labels = layer_meta.axis_labels
        units = layer_meta.units

        # RGB(A): one layer.  Any other dims, a C dim included (a stack of
        # RGB pages is read as channels), stay as sliders.
        if self.is_rgb:
            return [
                build_layer_tuple(
                    data,
                    layer_type='image',
                    name=names[0],
                    metadata=base_metadata,
                    scale=scale,
                    axis_labels=axis_labels,
                    units=units,
                    rgb=True,
                )
            ]

        display = self._channel_display
        recorded = self._recorded_layer_types
        given = channel_types or {}
        layer_types = [
            layer_type or given.get(name, stored)
            for name, stored in zip(
                self._layer_channel_names, recorded, strict=True
            )
        ]
        channel_dim = 'C'

        # Single channel (no C dimension to split)
        if channel_dim not in ref.dims:
            channel_name = self._layer_channel_names[0]
            (effective_type,) = layer_types
            if recorded[0] == effective_type == 'labels':
                data = _as_label_ids(data)
            extra_kwargs: dict[str, Any] = {
                **(
                    display[0] if display and effective_type == 'image' else {}
                ),
                **((channel_kwargs or {}).get(channel_name) or {}),
            }
            return [
                build_layer_tuple(
                    data,
                    layer_type=effective_type,
                    name=names[0],
                    metadata=base_metadata,
                    scale=scale,
                    axis_labels=axis_labels,
                    units=units,
                    extra_kwargs=extra_kwargs,
                )
            ]

        # Multichannel - split into separate layers
        channel_names = self._layer_channel_names
        channel_axis = ref.dims.index(channel_dim)

        # Slide scans are often stored as a photo split into three plain
        # channels, with nothing in the file saying so.  napari shows uint8
        # at its full range, so the photo's colours come out right.
        if (
            ref.dtype == 'uint8'
            and layer_types == ['image'] * 3
            and not any('colormap' in kwargs for kwargs in display)
        ):
            default_colors: list[dict[str, str]] = [
                {'colormap': color} for color in RGB
            ]
        else:
            default_colors = [{}] * len(layer_types)

        tuples: list[FullLayerDataTuple] = []
        for i, effective_type in enumerate(layer_types):
            channel_name = channel_names[i]

            # Slice along channel axis for each resolution level
            slices: list[slice | int] = [slice(None)] * ref.ndim
            slices[channel_axis] = i
            channel_data = [arr[tuple(slices)] for arr in data]
            if recorded[i] == effective_type == 'labels':
                channel_data = _as_label_ids(channel_data)

            extra_kwargs = {
                **default_colors[i],
                **(
                    display[i]
                    if i < len(display) and effective_type == 'image'
                    else {}
                ),
                **((channel_kwargs or {}).get(channel_name) or {}),
            }

            tuples.append(
                build_layer_tuple(
                    channel_data,
                    layer_type=effective_type,
                    name=names[i],
                    metadata=base_metadata,
                    scale=scale,
                    axis_labels=axis_labels,
                    units=units,
                    # Labels take no color: one image next to them is gray.
                    channel_idx=layer_types[:i].count('image'),
                    total_channels=layer_types.count('image'),
                    extra_kwargs=extra_kwargs,
                )
            )

        return tuples


def _as_label_ids(levels: list[ArrayLike]) -> list[ArrayLike]:
    """Integers, for labels that an OME-TIFF stores with a float image.

    napari refuses float labels.  The writer checked that none are rounded.
    """
    if levels[0].dtype.kind != 'f':
        return levels
    return [level.astype(f'i{level.dtype.itemsize}') for level in levels]


def _orient_samples(data: xr.DataArray) -> xr.DataArray:
    """Move a Samples dim that is not RGB(A) in front of the spatial dims.

    Readers put ``S`` last, which is where napari wants RGB(A) samples.  A
    Samples dim of any other size cannot be drawn as colour, so it is moved
    ahead of ``Z``/``Y``/``X`` and treated as one more axis to slide through.
    """
    dims = list(data.dims)
    if SAMPLES_DIM not in dims or data.sizes[SAMPLES_DIM] in RGB_SIZES:
        return data
    dims.remove(SAMPLES_DIM)
    first_spatial = next(
        (i for i, d in enumerate(dims) if d in ('Z', 'Y', 'X')), len(dims)
    )
    dims.insert(first_spatial, SAMPLES_DIM)
    return data.transpose(*dims)
