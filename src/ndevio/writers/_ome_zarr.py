"""Write napari layers to OME-Zarr (NGFF 0.5, Zarr v3).

:func:`write_layers_to_ome_zarr` is the public API.  napari's own save uses it
through :func:`napari_write_ome_zarr`.

What is written, so that :class:`ndevio.nImage` reads back the same layers:

=====================  ==================================================
napari layer           OME-Zarr
=====================  ==================================================
image layers           channels of the root image, stacked on a ``c`` axis
name                   ``omero.channels[].label``
colormap               ``omero.channels[].color`` (the colormap's brighter end)
contrast_limits        ``omero.channels[].window.start`` / ``.end``
visible                ``omero.channels[].active``
scale, units, axes     ``multiscales[].axes`` and ``coordinateTransformations``
multiscale data        one dataset per level
labels layers          ``labels/<name>``, an image-label with the image's
                       levels; a direct colormap becomes ``image-label.colors``
=====================  ==================================================

One labels layer saved alone is an image-label at the root.  The spec has no
place for several without an image, so those are stacked as the channels of
the root image.  An ``ndevio`` attribute records the layer type of each
channel, so that nImage doesn't guess it from the names.

Data is written chunk by chunk through dask.  To convert files, use
bioio-conversion (https://github.com/bioio-devs/bioio-conversion), which
writes the same layout.
"""

from __future__ import annotations

import logging
import re
import shutil
import uuid
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from ._layers import (
    LayerSaveSpec,
    SaveNormalizationError,
    normalize_layer_data,
)

if TYPE_CHECKING:
    import dask.array as da
    from bioio_ome_zarr.writers import OMEZarrWriter

logger = logging.getLogger(__name__)

NGFF_VERSION = '0.5'
LABELS_GROUP = 'labels'

# The root attribute that records layer types NGFF has no word for.
NDEVIO_ATTR = 'ndevio'
NDEVIO_ATTR_VERSION = 1

# Used for an image layer that says nothing about its colour.
_FALLBACK_COLORS = ('FF00FF', '00FF00', '00FFFF', 'FFFF00', 'FF0000', '0000FF')


def write_layers_to_ome_zarr(
    path: str,
    layer_data: list[tuple[Any, dict[str, Any], str]],
    *,
    overwrite: bool = False,
) -> list[str]:
    """Write napari image and labels layers to one OME-Zarr store.

    Parameters
    ----------
    path : str
        The folder to write, on a local disk, e.g. ``cells.ome.zarr``.
    layer_data : list of (data, attributes, layer_type)
        napari's FullLayerData tuples, as napari hands them to a writer or
        as ``Layer.as_layer_data_tuple()`` returns them.  Image layers must
        share axes, scale, units and number of levels; labels layers must
        have the image's axes and level-0 shape.
    overwrite : bool
        Replace a store that is already there, once the new one is
        complete.  The whole store goes, including images and labels that
        are not in *layer_data*.  Without it, and always for a folder that
        is not a Zarr store, ``FileExistsError`` is raised.  A store that a
        layer still loads its data from is never replaced either, nor is
        one with several images (bioformats2raw or a plate), and labels
        layers alone never replace a store that holds an image.

    Returns
    -------
    list of str
        The path written, as napari's writer protocol expects.

    """
    specs = normalize_layer_data(layer_data)
    if re.match(r'^[a-z0-9]+://', str(path)):
        raise SaveNormalizationError(
            f'Save to a local folder: OME-Zarr is not written to {path}.'
        )
    target = Path(path)
    is_empty_folder = target.is_dir() and not any(target.iterdir())
    if target.exists() and not is_empty_folder:
        if not _is_zarr(target):
            raise FileExistsError(f'{path} exists and is not a Zarr store.')
        if _holds_several_images(target):
            raise FileExistsError(
                f'Save under another name: {path} holds several images, '
                'which saving would delete.'
            )
        only_labels = all(spec.layer_type == 'labels' for spec in specs)
        if only_labels and _holds_an_image(target):
            raise FileExistsError(
                f'Save under another name: {path} holds an image, which '
                'saving only labels would delete.'
            )
        if not overwrite:
            raise FileExistsError(
                f'Save under another name: {path} already exists. From '
                'Python, overwrite=True replaces it, with everything in it.'
            )
        for spec in specs:
            if any(_reads_from(level, target) for level in spec.data_levels):
                raise FileExistsError(
                    f'Save under another name: {spec.name!r} still loads '
                    f'its data from {path}.'
                )
    _write_and_replace(target, specs)
    return [str(path)]


def napari_write_ome_zarr(
    path: str, layer_data: list[tuple[Any, dict[str, Any], str]]
) -> list[str]:
    """Save from napari, which never replaces a store.

    A store is a folder, so a save dialog may not ask before it is replaced,
    and it can hold images and labels that aren't in the viewer.
    """
    return write_layers_to_ome_zarr(path, layer_data)


# --- the store ------------------------------------------------------------


def _write_and_replace(path: Path, specs: list[LayerSaveSpec]) -> None:
    """Write next to *path*, then swap the finished store in.

    A save that fails leaves the old store as it was.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.parent / f'.{uuid.uuid4().hex[:8]}.tmp'
    staging.mkdir()
    new, old = staging / 'new', staging / 'old'
    try:
        _write_specs(str(new), specs, image_name=path.stem)
        if path.exists():
            path.rename(old)
        try:
            new.rename(path)
        except OSError:
            if old.exists():
                old.rename(path)
            raise
    finally:
        if old.exists() and not path.exists():
            logger.error('Could not put %s back. It is in %s', path, old)
        else:
            shutil.rmtree(staging, ignore_errors=True)


def _is_zarr(path: Path) -> bool:
    return any(
        (path / f).exists() for f in ('zarr.json', '.zgroup', '.zarray')
    )


def _holds_several_images(path: Path) -> bool:
    """Whether the store is a bioformats2raw collection, a plate or a well.

    One scene of it can be open and in memory, so nothing else would stop
    that scene from replacing all the others.
    """
    import zarr

    attrs = zarr.open(str(path), mode='r').attrs.asdict()
    ome = attrs.get('ome', attrs)  # NGFF 0.4 has its keys at the top level
    return not ome.keys().isdisjoint(
        {'bioformats2raw.layout', 'plate', 'well'}
    )


def _holds_an_image(path: Path) -> bool:
    """Whether the store's root is an image.

    Labels saved alone are a root image too, so those don't count.
    """
    import zarr

    attrs = zarr.open(str(path), mode='r').attrs.asdict()
    ome = attrs.get('ome', attrs)  # NGFF 0.4 has its keys at the top level
    ours = attrs.get(NDEVIO_ATTR) or {}
    is_labels = 'image-label' in ome or (
        set(ours.get('layer_types', ())) == {'labels'}
    )
    return 'multiscales' in ome and not is_labels


def _reads_from(level: Any, folder: Path) -> bool:
    """Whether *level* is loaded on demand from a Zarr array in *folder*.

    Replacing that store would change what an open layer shows, with no
    error: chunks that moved read as zeros.  Saving again would then write
    those zeros.
    """
    folder = folder.resolve()
    for array in _zarr_arrays(getattr(level, 'dask', level)):
        store = array.store
        root = getattr(store, 'root', None) or getattr(store, 'path', None)
        if root is not None:
            location = Path(root, array.path).resolve()
            if folder in (location, *location.parents):
                return True
    return False


def _zarr_arrays(node: Any) -> Iterator[Any]:
    """Every Zarr array in a dask graph, whoever made it and however."""
    import zarr

    if isinstance(node, zarr.Array):
        yield node
    elif isinstance(node, Mapping):
        for child in node.values():
            yield from _zarr_arrays(child)
    elif isinstance(node, (list, tuple)):
        for child in node:
            yield from _zarr_arrays(child)
    else:  # dask's own task types
        for name in ('value', 'args', 'kwargs'):
            child = getattr(node, name, None)
            if isinstance(child, (zarr.Array, Mapping, list, tuple)):
                yield from _zarr_arrays(child)


def _write_specs(
    path: str, specs: list[LayerSaveSpec], image_name: str
) -> None:
    import zarr

    images = [s for s in specs if s.layer_type == 'image']
    labels = [s for s in specs if s.layer_type == 'labels']
    if not images and len(labels) == 1:
        _write_label(path, labels[0], _lazy_levels(labels[0]))
        return
    root_specs, label_specs = (images, labels) if images else (labels, [])

    level_shapes = _write_root_image(path, root_specs, image_name)

    root = zarr.open_group(path, mode='r+')
    root.attrs[NDEVIO_ATTR] = {
        'version': NDEVIO_ATTR_VERSION,
        'layer_types': [s.layer_type for s in root_specs],
    }
    if label_specs:
        folders = _label_folders([s.name for s in label_specs])
        root.require_group(LABELS_GROUP).attrs['ome'] = {
            'version': NGFF_VERSION,
            'labels': folders,
        }
        for spec, folder in zip(label_specs, folders, strict=True):
            # The spec wants the image's levels.
            data = _lazy_levels(spec)[0]
            _write_label(
                f'{path}/{LABELS_GROUP}/{folder}',
                spec,
                [_nearest(data, shape) for shape in level_shapes],
                image='../../',
            )


def _label_folders(names: list[str]) -> list[str]:
    """A folder name for each label image, valid and distinct on any OS."""
    folders: list[str] = []
    for name in names:
        base = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', name).strip(' .')
        base = folder = base or 'labels'
        n = 1
        while folder.lower() in (f.lower() for f in folders):
            n += 1
            folder = f'{base}_{n}'
        folders.append(folder)
    return folders


def _write_root_image(
    path: str, specs: list[LayerSaveSpec], image_name: str
) -> list[tuple[int, ...]]:
    """Write *specs* as the channels of one image.

    Returns the shape of each level, without the channel axis.
    """
    import dask.array as da
    from bioio_ome_zarr.writers import Channel, OMEZarrWriter

    first = specs[0]
    # NGFF orders axes time, channel, space.
    c = 1 if first.axis_labels[0] == 'T' else 0

    def with_channel(values: Iterable[Any], channel: Any) -> list[Any]:
        values = list(values)
        return [*values[:c], channel, *values[c:]]

    # The layers' own levels are kept, not made again from the first.
    levels = [
        da.stack(same_level, axis=c)
        for same_level in zip(*(_lazy_levels(s) for s in specs), strict=True)
    ]
    dtype = levels[0].dtype
    level_shapes = [
        tuple(int(d) for d in np.shape(level)) for level in first.data_levels
    ]
    channels = [
        Channel(
            label=spec.name,
            color=spec.color or _FALLBACK_COLORS[i % len(_FALLBACK_COLORS)],
            active=spec.visible,
            window=_window(spec, dtype),
        )
        for i, spec in enumerate(specs)
    ]
    writer = OMEZarrWriter(
        store=path,
        level_shapes=[with_channel(s, len(specs)) for s in level_shapes],
        dtype=dtype,
        zarr_format=3,
        image_name=image_name,
        channels=channels,
        axes_names=with_channel((a.lower() for a in first.axis_labels), 'c'),
        axes_units=with_channel(first.units, None),
        physical_pixel_size=with_channel(first.scale, 1.0),
    )
    _write_levels(writer, levels)
    return level_shapes


def _write_label(
    path: str,
    spec: LayerSaveSpec,
    levels: list[da.Array],
    image: str | None = None,
) -> None:
    """Write one image-label.  *image* is where its image is, if it has one."""
    import zarr
    from bioio_ome_zarr.writers import OMEZarrWriter

    writer = OMEZarrWriter(
        store=path,
        level_shapes=[level.shape for level in levels],
        dtype=levels[0].dtype,
        zarr_format=3,
        image_name=spec.name,
        axes_names=[a.lower() for a in spec.axis_labels],
        axes_units=list(spec.units),
        physical_pixel_size=list(spec.scale),
    )
    _write_levels(writer, levels)

    image_label: dict[str, Any] = {'version': NGFF_VERSION}
    if image:
        image_label['source'] = {'image': image}
    if spec.label_colors:
        image_label['colors'] = [
            {'label-value': value, 'rgba': list(rgba)}
            for value, rgba in sorted(spec.label_colors.items())
        ]
    group = zarr.open_group(path, mode='r+')
    ome = dict(group.attrs.get('ome', {}))
    ome.pop('omero', None)  # a label image has no rendering channels
    ome['image-label'] = image_label
    group.attrs['ome'] = ome


def _write_levels(writer: OMEZarrWriter, levels: list[da.Array]) -> None:
    """Fill the arrays that bioio-ome-zarr made, chunk by chunk.

    Its own functions make every level from the first, a block at a time,
    which moves pixels when the sizes don't divide evenly.
    """
    import dask.array as da

    writer.initialize()
    # No two tasks share a chunk of the file, so they need no lock.
    chunked = [
        level.astype(array.dtype).rechunk(array.chunks)
        for level, array in zip(levels, writer.datasets, strict=True)
    ]
    da.store(chunked, writer.datasets, lock=False)


def _nearest(data: da.Array, shape: tuple[int, ...]) -> da.Array:
    """*data* at a smaller size, without values that weren't there."""
    for axis, (size, small) in enumerate(zip(data.shape, shape, strict=True)):
        if size != small:
            centers = (2 * np.arange(small) + 1) * size // (2 * small)
            data = data[(slice(None),) * axis + (centers,)]
    return data


def _window(spec: LayerSaveSpec, dtype: np.dtype) -> dict[str, float]:
    """OMERO window: the dtype's range, and the layer's contrast limits.

    Floats have no useful range, so theirs is the contrast limits.
    """
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        low, high = float(info.min), float(info.max)
    else:
        low, high = spec.contrast_limits or (0.0, 1.0)
    start, end = spec.contrast_limits or (low, high)
    return {'min': low, 'max': high, 'start': start, 'end': end}


def _lazy_levels(spec: LayerSaveSpec) -> list[da.Array]:
    """The layer's levels, with boolean labels as the integers NGFF needs."""
    levels = [_lazy(level) for level in spec.data_levels]
    if spec.layer_type == 'labels':
        levels = [x.astype('uint8') if x.dtype == bool else x for x in levels]
    return levels


def _lazy(level: Any) -> Any:
    """A dask view of one level, so it is written chunk by chunk."""
    import dask.array as da

    if isinstance(level, da.Array):
        return level
    if not hasattr(level, 'shape'):
        level = np.asarray(level)
    return da.from_array(level, chunks='auto')
