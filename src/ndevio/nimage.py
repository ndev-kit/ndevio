"""Additional functionality for BioImage objects to be used in napari-ndev."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from bioio import BioImage

from .bioio_plugins._manager import raise_unsupported_with_suggestions
from .utils._layer_metadata import LayerMetadata, build_layer_metadata
from .utils._layer_utils import (
    build_layer_tuple,
    resolve_layer_type,
)
from .utils._ome_zarr import take_channel

if TYPE_CHECKING:
    import xarray as xr
    from bioio_base.reader import Reader
    from bioio_base.types import ImageLike
    from napari.types import LayerDataTuple

logger = logging.getLogger(__name__)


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
        Reader class or priority list of readers. If not provided, bioio's
        default deterministic reader priority is used.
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

    Access layer properties:

    >>> img.layer_scale       # (1.0, 0.2, 0.2) - physical scale per dim
    >>> img.layer_axis_labels # ('Z', 'Y', 'X')
    >>> img.layer_units       # ('µm', 'µm', 'µm')

    """

    # Class-level type hints for instance attributes
    path: str | None
    _is_remote: bool
    _reference_xarray: xr.DataArray | None
    _layer_data: list | None
    _layer_metadata: LayerMetadata | None
    _use_dask_cache: bool | None

    def __init__(
        self,
        image: ImageLike,
        reader: type[Reader] | Sequence[type[Reader]] | None = None,
        **kwargs,
    ) -> None:
        """Initialize an nImage with an image, and optionally a reader."""
        from bioio_base.exceptions import UnsupportedFileFormatError

        # Strip trailing slashes from string paths/URLs (e.g. `store.zarr/`)
        # so that bioio's extension-based reader detection works correctly.
        if isinstance(image, str):
            image = image.rstrip('/')

        init_kwargs, fallback_kwargs = _prepare_bioimage_init_kwargs(kwargs)
        resolved_reader = _resolve_reader(image, reader)

        try:
            _initialize_bioimage(
                self,
                image=image,
                resolved_reader=resolved_reader,
                init_kwargs=init_kwargs,
                fallback_kwargs=fallback_kwargs,
            )
        except UnsupportedFileFormatError:
            if isinstance(image, str | Path):
                raise_unsupported_with_suggestions(image)
            raise

        # Instance state
        self._reference_xarray = None
        self._layer_data = None
        self._layer_metadata = None
        self._use_dask_cache = None
        self._initialize_source_state(image)

        # Any compatibility warnings for old formats should be emitted at this point
        # Cheaply check without imports by looking at the reader's module name
        if self.reader.__module__.startswith('bioio_ome_zarr'):
            from .bioio_plugins._compatibility import (
                apply_ome_zarr_compat_patches,
            )

            apply_ome_zarr_compat_patches(self.reader)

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
        ``_layer_metadata`` caches, which are scene-specific.  Callers (scene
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
        self._layer_metadata = None

    def _fits_in_memory(self, nbytes: int | None = None) -> bool:
        """Return True if *nbytes* fits comfortably in RAM.

        The default is the uncompressed size of the image.
        """
        if self.path is None:
            return True

        from psutil import virtual_memory

        from ._settings import get_ndevio_settings

        max_bytes = float(get_ndevio_settings().reader.max_in_mem_gb) * 1e9
        available = int(virtual_memory().available)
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
                self._reference_xarray = (
                    self.xarray_dask_data
                    if self._use_dask
                    else self.xarray_data
                ).squeeze()
            finally:
                self.set_resolution_level(current_res)
        return self._reference_xarray

    @property
    def layer_data(self) -> list:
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

    def _build_layer_data(self) -> list:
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

        if use_dask:
            views = self._zarr_level_views(tuple(str(d) for d in ref.dims))
            if views is not None:
                return views

        arrays: list = []
        try:
            for level in levels:
                self.set_resolution_level(level)
                xr_data = (
                    self.xarray_dask_data if use_dask else self.xarray_data
                )
                indexer = {d: 0 for d in xr_data.dims if d not in keep_dims}
                arrays.append(xr_data.isel(indexer).data)
        finally:
            self.set_resolution_level(current_res)
        return arrays

    @property
    def _is_ome_zarr(self) -> bool:
        return type(self.reader).__module__.startswith('bioio_ome_zarr')

    def _zarr_level_views(self, dims: tuple[str, ...]) -> list | None:
        """An OME-Zarr image's own arrays, one per level, with no dask.

        napari reads ``zarr.Array`` slices directly, so a dask graph over
        each level adds a scheduler and nothing else.  Returns None for
        other formats, and for a store whose axes do not give *dims* by
        dropping size-1 axes; those keep bioio's dask path.

        Goes through the reader's open group, not the path, so that
        ``fs_kwargs`` (e.g. for a private bucket) still apply.
        """
        if not self._is_ome_zarr:
            return None
        from .utils._ome_zarr import level_views

        return level_views(
            self.reader._zarr,
            self.reader._multiscales_metadata[self.current_scene_index],
            dims,
        )

    @property
    def path_stem(self) -> str:
        """Filename stem derived from path or URI, used in layer names.

        Returns
        -------
        str
            The stem of the filename (no extension, no parent path), or
            ``'unknown'`` when the image was created from array data.

        Examples
        --------
        >>> nImage("/data/cells.ome.tiff").path_stem
        'cells.ome'
        >>> nImage("s3://bucket/experiment/image.zarr").path_stem
        'image'

        """
        if self.path is None:
            return 'unknown'
        if self._is_remote:
            from pathlib import PurePosixPath
            from urllib.parse import urlparse

            return PurePosixPath(urlparse(self.path).path).stem
        return Path(self.path).stem

    @property
    def _layer_channel_names(self) -> list[str]:
        """One name per channel, even when the reader gives too few.

        ``BioImage.channel_names`` reads metadata only (no data load), but
        some readers return a list that does not match the C dim (an
        OME-Zarr store with no ``omero`` block gives one name for any number
        of channels).  Missing names become the channel index.
        """
        names = list(self.channel_names or [])
        n_channels = self.dims.C
        if len(names) != n_channels:
            if names:
                logger.debug(
                    'Reader gave %d channel names for %d channels; '
                    'using indices for the rest.',
                    len(names),
                    n_channels,
                )
            names = names[:n_channels] + [
                str(i) for i in range(len(names), n_channels)
            ]
        return names

    @property
    def _base_layer_name(self) -> str:
        """The scene-qualified path stem every layer name ends with."""
        parts: list[str] = []
        if len(self.scenes) > 1 or self.current_scene != 'Image:0':
            parts.extend([str(self.current_scene_index), self.current_scene])
        parts.append(self.path_stem)
        return ' :: '.join(parts)

    @property
    def layer_names(self) -> list[str]:
        """Per-channel layer names for napari.

        Returns one name per output layer — the same count as
        :meth:`get_layer_data_tuples` returns tuples. The base name is the
        scene-qualified :attr:`path_stem`; channel names are prepended using
        ``' :: '`` as a delimiter when present.

        Returns
        -------
        list[str]
            e.g. ``['membrane :: cells.ome', 'nuclei :: cells.ome']``
            for a 2-channel file, or ``['0 :: cells.ome']`` for a
            single-channel OME image with a default ``C`` coordinate.
            Only when no ``C`` dimension is present at all will the name
            be just ``['cells.ome']``.

        Examples
        --------
        >>> nImage("cells.ome.tiff").layer_names
        ['0 :: cells.ome']

        """
        base_name = self._base_layer_name

        # RGB (Samples dim): single layer, no channel prefix
        if 'S' in self.dims.order:
            return [base_name]

        channel_names = self._layer_channel_names

        # Single channel (C=1 is squeezed out of layer_data)
        if self.dims.C == 1:
            ch_name = channel_names[0]
            return [f'{ch_name} :: {base_name}' if ch_name else base_name]

        # Multichannel
        return [f'{ch} :: {base_name}' for ch in channel_names]

    @property
    def _resolved_metadata(self) -> LayerMetadata:
        """LayerMetadata for the current scene, built lazily and cached.

        Mirrors the ``reference_xarray`` / ``layer_data`` cache idiom:
        computed once on first access and invalidated by :meth:`set_scene`.
        """
        if self._layer_metadata is None:
            self._layer_metadata = build_layer_metadata(
                self, self.reference_xarray.dims
            )
        return self._layer_metadata

    @property
    def layer_scale(self) -> tuple[float, ...]:
        """Physical scale for dimensions in layer data.

        Uses layer_axis_labels to determine which dimensions are present,
        then extracts scale values from BioImage.scale.
        Defaults to 1.0 for dimensions without scale metadata.

        Returns
        -------
        tuple[float, ...]
            Scale tuple matching layer_axis_labels.

        Examples
        --------
        >>> img = nImage("timelapse.tiff")  # T=3, Z=1, Y=10, X=10
        >>> img.layer_axis_labels
        ('T', 'Y', 'X')
        >>> img.layer_scale
        (2.0, 0.2, 0.2)

        """
        return self._resolved_metadata.scale

    @property
    def layer_axis_labels(self) -> tuple[str, ...]:
        """Dimension names for napari layers (excludes Channel and Samples).

        Returns
        -------
        tuple[str, ...]
            Dimension names (e.g., ('Z', 'Y', 'X')).

        Examples
        --------
        >>> img = nImage("multichannel.tiff")  # Shape (C=2, Z=10, Y=100, X=100)
        >>> img.layer_axis_labels
        ('Z', 'Y', 'X')

        """
        return self._resolved_metadata.axis_labels

    @property
    def layer_units(self) -> tuple[str | None, ...]:
        """Physical units for dimensions in layer data.

        Returns
        -------
        tuple[str | None, ...]
            Unit strings matching layer_axis_labels. None for dims without units.

        Examples
        --------
        >>> img = nImage("timelapse.tiff")  # T=3, Z=1, Y=10, X=10
        >>> # After squeezing, Z is removed
        >>> img.layer_axis_labels
        ('T', 'Y', 'X')
        >>> img.layer_units
        ('s', 'µm', 'µm')

        """
        return self._resolved_metadata.units

    @property
    def layer_metadata(self) -> dict:
        """Base metadata dict for napari layers.

        Contains bioimage reference, raw metadata, and OME metadata if available.

        Returns
        -------
        dict
            Keys: 'bioimage', 'raw_image_metadata', and optionally 'ome_metadata'.

        """
        return self._resolved_metadata.metadata

    def get_layer_data_tuples(
        self,
        layer_type: str | None = None,
        channel_types: dict[str, str] | None = None,
        channel_kwargs: dict[str, dict] | None = None,
        *,
        include_labels: bool = True,
    ) -> list[LayerDataTuple]:
        """Build layer data tuples for napari.

        Splits multichannel data into separate layers, each with appropriate
        metadata. Automatically detects label layers from channel names
        containing keywords like 'label', 'mask', 'segmentation'.

        For OME-Zarr, each channel takes the colour, contrast limits and
        visibility the store's ``omero`` block gives it, and every label
        image in the store's ``labels/`` group is added after the channels
        as a Labels layer.

        Parameters
        ----------
        layer_type : str, optional
            Override layer type for ALL channels. Valid values: 'image',
            'labels', 'shapes', 'points', 'surface', 'tracks', 'vectors'.
            If None, auto-detection is used (based on channel names).
            Takes precedence over channel_types.
        channel_types : dict[str, str], optional
            Per-channel layer type overrides.
            e.g., {"DAPI": "image", "nuclei_mask": "labels"}
            Ignored if layer_type is set.
        channel_kwargs : dict[str, dict], optional
            Per-channel napari kwargs overrides.
            e.g., {"DAPI": {"colormap": "blue", "contrast_limits": (0, 1000)}}
            These override the automatically generated metadata and the
            file's own display hints.
        include_labels : bool
            Whether to add the label images of an OME-Zarr store's
            ``labels/`` group.  Default True.

        Returns
        -------
        list[LayerDataTuple]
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
        tuples = self._channel_layer_tuples(
            layer_type, channel_types, channel_kwargs
        )
        if include_labels:
            tuples.extend(self._label_layer_tuples())
        return tuples

    def _recorded_layer_type(self, channel_idx: int) -> str | None:
        """The layer type the file records for a channel, if it records one."""
        types = self._resolved_metadata.channel_layer_types
        return types[channel_idx] if channel_idx < len(types) else None

    def _channel_layer_kwargs(
        self,
        channel_idx: int,
        layer_type: str,
        override: dict | None,
    ) -> dict | None:
        """The file's display hints for a channel, under the caller's."""
        display = self._resolved_metadata.channel_display
        hints = (
            display[channel_idx]
            if layer_type == 'image' and channel_idx < len(display)
            else {}
        )
        merged = {**hints, **(override or {})}
        return merged or None

    def _label_layer_tuples(self) -> list[LayerDataTuple]:
        """Labels layers for the image-labels of an OME-Zarr store."""
        if not self._is_ome_zarr:
            return []
        from .utils._ome_zarr import read_labels

        base_name = self._base_layer_name
        tuples: list[LayerDataTuple] = []
        for label in read_labels(
            self.reader._zarr, self.reference_xarray.dims
        ):
            data = label.levels
            if len(data) == 1:
                # In memory when it fits: napari can only paint on that.
                data = data[0]
                if not self._is_remote and self._fits_in_memory(data.nbytes):
                    data = np.asarray(data)
            extra: dict = {}
            if label.colors:
                extra['colormap'] = {
                    None: (0.5, 0.5, 0.5, 1.0),
                    0: (0.0, 0.0, 0.0, 0.0),
                    **label.colors,
                }
            tuples.append(
                build_layer_tuple(
                    data,
                    layer_type='labels',
                    name=f'{label.name} :: {base_name}',
                    metadata=self.layer_metadata,
                    scale=label.scale,
                    axis_labels=label.axis_labels,
                    units=label.units,
                    extra_kwargs=extra or None,
                )
            )
        return tuples

    def _channel_layer_tuples(
        self,
        layer_type: str | None,
        channel_types: dict[str, str] | None,
        channel_kwargs: dict[str, dict] | None,
    ) -> list[LayerDataTuple]:
        """One layer per channel (or one RGB layer) of the current scene."""
        ref = self.reference_xarray
        data = self.layer_data
        if layer_type is not None:
            channel_types = None  # Global override ignores per-channel
        names = self.layer_names
        layer_meta = self._resolved_metadata
        base_metadata = layer_meta.metadata
        scale = layer_meta.scale
        axis_labels = layer_meta.axis_labels
        units = layer_meta.units

        # Handle RGB images (Samples dimension 'S')
        if 'S' in self.dims.order:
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

        channel_dim = 'C'

        # Single channel (no C dimension to split)
        if channel_dim not in ref.dims:
            channel_name = self._layer_channel_names[0]
            effective_type = resolve_layer_type(
                global_override=layer_type,
                channel_types=channel_types,
                channel_name=channel_name or '',
                path_stem=self.path_stem,
                recorded=self._recorded_layer_type(0),
            )
            extra_kwargs = self._channel_layer_kwargs(
                0,
                effective_type,
                channel_kwargs.get(channel_name)
                if channel_kwargs and channel_name
                else None,
            )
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
        total_channels = ref.shape[channel_axis]

        tuples: list[LayerDataTuple] = []
        for i in range(total_channels):
            channel_name = channel_names[i]
            effective_type = resolve_layer_type(
                global_override=layer_type,
                channel_types=channel_types,
                channel_name=channel_name,
                path_stem=self.path_stem,
                recorded=self._recorded_layer_type(i),
            )

            # Channel i of each resolution level, still unread.
            channel_data = [take_channel(arr, channel_axis, i) for arr in data]

            extra_kwargs = self._channel_layer_kwargs(
                i,
                effective_type,
                channel_kwargs.get(channel_name) if channel_kwargs else None,
            )

            tuples.append(
                build_layer_tuple(
                    channel_data,
                    layer_type=effective_type,
                    name=names[i],
                    metadata=base_metadata,
                    scale=scale,
                    axis_labels=axis_labels,
                    units=units,
                    channel_idx=i,
                    total_channels=total_channels,
                    extra_kwargs=extra_kwargs,
                )
            )

        return tuples


def _prepare_bioimage_init_kwargs(
    kwargs: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build BioImage init kwargs and a fallback without chunk_dims."""
    # Default to per-plane chunks so each Z/T slice is a separate dask
    # task (~one TIFF page) rather than the entire ZYX volume.
    # bioio's DEFAULT_CHUNK_DIMS includes Z, meaning each (T,C) pair is
    # one giant task and every Z-slice navigation decompresses the full
    # volume. ["Y", "X"] gives O(Z) tasks with ~1 page per compute.
    init_kwargs = {
        **kwargs,
        'chunk_dims': kwargs.get('chunk_dims', ['Y', 'X']),
    }
    fallback_kwargs = {
        k: v for k, v in init_kwargs.items() if k != 'chunk_dims'
    }
    return init_kwargs, fallback_kwargs


def _initialize_bioimage(
    instance: BioImage,
    *,
    image: ImageLike,
    resolved_reader: type[Reader] | Sequence[type[Reader]] | None,
    init_kwargs: dict[str, Any],
    fallback_kwargs: dict[str, Any],
) -> None:
    """Initialize BioImage with preferred-reader fallback to default.

    Tries ``chunk_dims=['Y','X']`` for per-plane chunking, falling back to
    the reader's default chunking if ``chunk_dims`` is not supported.
    If a preferred reader is given but cannot read the file, falls back to
    BioImage's automatic reader selection.
    """
    from bioio_base.exceptions import UnsupportedFileFormatError

    def _init(reader: type[Reader] | Sequence[type[Reader]] | None) -> None:
        """Initialize with chunk_dims, silently falling back without it."""
        try:
            BioImage.__init__(
                instance, image=image, reader=reader, **init_kwargs
            )
        except TypeError as exc:
            if 'chunk_dims' not in str(exc):
                raise
            BioImage.__init__(
                instance, image=image, reader=reader, **fallback_kwargs
            )

    if resolved_reader is not None:
        try:
            _init(resolved_reader)
            return
        except UnsupportedFileFormatError:
            pass

    _init(None)


def _resolve_reader(
    image: ImageLike,
    explicit_reader: type[Reader] | Sequence[type[Reader]] | None,
) -> type[Reader] | Sequence[type[Reader]] | None:
    """Resolve the reader to use for an image.

    An explicit reader (passed to ``nImage.__init__``) is honored as-is;
    otherwise ``None`` is returned and bioio selects the reader using its
    default plugin priority.

    Note that a settings-driven "preferred reader" was previously consulted
    here, but that dynamic setting cannot be expressed as an npe2
    ``ConfigurationContribution`` and was removed — bioio handles reader
    priority and fallback internally (see bioio#162).

    Parameters
    ----------
    image : ImageLike
        The image to resolve a reader for.
    explicit_reader : type[Reader] | Sequence[type[Reader]] | None
        Explicit reader class(es) passed by user.

    Returns
    -------
    type[Reader] | Sequence[type[Reader]] | None
        The reader to use, or None to let bioio choose.

    """
    return explicit_reader
