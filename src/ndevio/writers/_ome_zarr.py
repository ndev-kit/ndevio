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
multiscale data        one dataset per level; an image over 2048 pixels wide
                       or high that has one level gets smaller ones
labels layers          ``labels/<name>``, an image-label with the image's
                       levels; a direct colormap becomes ``image-label.colors``
=====================  ==================================================

One labels layer saved alone is an image-label at the root.  The spec has no
place for several without an image, so those are stacked as the channels of
the root image.  An ``ndevio`` attribute then records that they are labels.

Labels layers saved to a store that holds an image are added to it, in the
store's own version (NGFF 0.4 or 0.5).

Data is written chunk by chunk through dask.  To convert files, use
bioio-conversion (https://github.com/bioio-devs/bioio-conversion), which
writes the same layout.
"""

from __future__ import annotations

import logging
import re
import shutil
import uuid
import warnings
from collections.abc import Callable, Generator, Iterable, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from ..utils._layer_utils import file_stem
from ..utils._zarr_groups import ome_attrs, subgroup
from ..utils._zarr_labels import open_multiscale
from ._layers import (
    FullLayerDataTuple,
    LayerSaveSpec,
    SaveNormalizationError,
    graph_parts,
    local_path,
    normalize_layer_data,
    validate_compatible_layers,
)

if TYPE_CHECKING:
    import dask.array as da
    import zarr
    from zarr.core.common import ZarrFormat

logger = logging.getLogger(__name__)

# An image larger than this in Y or X gets levels, down to the second size.
# napari shows a smaller one quickly enough without them.
_NEEDS_LEVELS = 2048
_SMALLEST_LEVEL = 1024

# The NGFF version that goes with each Zarr format.
NGFF_VERSIONS: dict[ZarrFormat, str] = {2: '0.4', 3: '0.5'}
LABELS_GROUP = 'labels'

# The root attribute that records layer types NGFF has no word for.
NDEVIO_ATTR = 'ndevio'
NDEVIO_ATTR_VERSION = 1

# Used for an image layer that says nothing about its colour.
_FALLBACK_COLORS = ('FF00FF', '00FF00', '00FFFF', 'FFFF00', 'FF0000', '0000FF')


class _Move(NamedTuple):
    """Put *new* at *place*, and what was there at *old*."""

    new: Path
    place: Path
    old: Path


def write_layers_to_ome_zarr(
    path: str | Path,
    layer_data: Sequence[FullLayerDataTuple],
    *,
    overwrite: bool = False,
) -> list[str]:
    """Write napari image and labels layers to one OME-Zarr store.

    Labels layers alone, saved to a store that holds an image, are added to
    that store: the image and the other labels stay as they are.  Anything
    else is written as a whole store.

    Parameters
    ----------
    path : str or Path
        The folder to write, on a local disk, e.g. ``cells.ome.zarr``.
    layer_data : list of (data, attributes, layer_type)
        napari's FullLayerData tuples, as napari hands them to a writer or
        as ``Layer.as_layer_data_tuple()`` returns them.  Image layers must
        share axes, scale, units and number of levels; labels layers must
        have the image's axes and level-0 shape.  Labels added to a store
        must also have the image's scale; they may leave out its axes of
        size 1, and get its units and levels.
    overwrite : bool
        Replace a store that is already there, once the new one is
        complete.  The whole store goes, including images and labels that
        are not in *layer_data*.  When labels are added to a store, only
        labels of the same name are replaced; new names don't need it.
        Without it, and always for a folder that is not a Zarr store,
        ``FileExistsError`` is raised.  Data that a layer in *layer_data*
        still loads from the store is never replaced either, nor is a store
        with several images (bioformats2raw or a plate).

    Returns
    -------
    list of str
        The path written, as napari's writer protocol expects.

    """
    specs = normalize_layer_data(layer_data)
    only_labels = all(spec.layer_type == 'labels' for spec in specs)
    target = local_path(path, 'OME-Zarr')
    is_empty_folder = target.is_dir() and not any(target.iterdir())
    if target.exists() and not is_empty_folder:
        if not _is_zarr(target):
            raise FileExistsError(f'{path} exists and is not a Zarr store.')
        if _holds_several_images(target):
            raise FileExistsError(
                f'Save labels in the folder of one image: {path} holds '
                f'several images, such as {target.name}/0, or '
                f'{target.name}/A/1/0 in a plate.'
                if only_labels
                else f'Save under another name: {path} holds several images, '
                'which saving would delete.'
            )
        if only_labels and _holds_an_image(target):
            _add_labels(target, specs, overwrite)
            return [str(path)]
        if not overwrite:
            has_labels = any(spec.layer_type == 'labels' for spec in specs)
            advice = (
                'Save only the labels to add them, or use a new name'
                if has_labels and _holds_an_image(target)
                else 'Save under another name'
            )
            raise FileExistsError(
                f'{advice}: {path} already exists. From Python, '
                'overwrite=True replaces it, with everything in it.'
            )
        _refuse_if_read_from(target, specs)
    validate_compatible_layers(specs)
    _write_and_replace(target, specs)
    return [str(path)]


def napari_write_ome_zarr(
    path: str, layer_data: Sequence[FullLayerDataTuple]
) -> list[str]:
    """Save from napari, which never replaces a store, or labels in it.

    A store is a folder, so a save dialog may not ask before it is replaced,
    and it can hold images and labels that aren't in the viewer.

    The dialog can't pick a store that exists: it opens the folder.  Labels
    saved from in there are added to that store, whatever name was typed.
    """
    only_labels = all(kind == 'labels' for _, _, kind in layer_data)
    store = _store_to_save_to(local_path(path, 'OME-Zarr'), only_labels)
    return write_layers_to_ome_zarr(str(store), layer_data)


def _store_to_save_to(path: Path, only_labels: bool) -> Path:
    """*path*, or the image that a new *path* is somewhere inside."""
    if _is_zarr(path):
        return path
    around = [p for p in path.absolute().parents if _is_zarr(p)]
    if not around:
        return path
    if only_labels:
        for store in around:
            if _holds_an_image(store) or _holds_several_images(store):
                return store
    advice = (
        'Save it in another folder'
        if only_labels
        else 'Save only the labels to add them, or use another folder'
    )
    raise FileExistsError(f'{advice}: {path} is inside {around[-1]}.')


# --- the store ------------------------------------------------------------


def _write_and_replace(path: Path, specs: list[LayerSaveSpec]) -> None:
    """Write next to *path*, then swap the finished store in."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with _staging(path) as (new, old):
        _write_specs(str(new), specs, image_name=file_stem(path))
        _swap_in([_Move(new, path, old)])


def _add_labels(
    path: Path, specs: list[LayerSaveSpec], replace_labels: bool
) -> None:
    """Add labels to the image at *path*, whose own files don't change.

    They are written next to the store and moved in when complete.
    """
    import zarr

    root = zarr.open_group(str(path), mode='r', use_consolidated=False)
    zarr_format = root.metadata.zarr_format
    ome = ome_attrs(root)
    version = ome.get('version') or ome['multiscales'][0].get('version')
    if version != NGFF_VERSIONS[zarr_format]:
        raise SaveNormalizationError(
            'Labels can only be added to OME-Zarr 0.4 and 0.5: '
            f'{path} is version {version} (Zarr v{zarr_format}).'
        )
    specs, level_shapes = _fit_to_image(specs, root)

    labels = path / LABELS_GROUP
    folders = _label_folders([spec.name for spec in specs])
    taken = _taken_names(root, labels, folders)
    if taken and not (replace_labels and taken <= set(folders)):
        raise FileExistsError(
            f'Rename the layer: {", ".join(sorted(taken))} is already in '
            f'{path}. From Python, overwrite=True replaces labels of exactly '
            'the same name.'
        )
    for name in taken:
        _refuse_if_read_from(labels / name, specs)

    with _staging(path) as (new, old):
        new.mkdir()
        for file in ('zarr.json', '.zgroup', '.zattrs'):
            if (labels / file).exists():
                shutil.copy(labels / file, new)
        group = zarr.open_group(str(new), mode='a', zarr_format=zarr_format)
        _write_labels(group, new, specs, folders, level_shapes)

        moves = [_Move(new, labels, old)]
        if labels.exists():
            old.mkdir()
            # The list of names goes last, when all that it names is there.
            parts = sorted(new.iterdir(), key=Path.is_file)
            moves = [_Move(p, labels / p.name, old / p.name) for p in parts]
        _swap_in(moves, finish=lambda: _renew_consolidated(path))


def _fit_to_image(
    specs: list[LayerSaveSpec], root: zarr.Group
) -> tuple[list[LayerSaveSpec], list[tuple[int, ...]]]:
    """The labels with every axis of the stored image but C, and its levels.

    nImage drops axes of size 1, so labels drawn on its layers lack them.
    """
    image = open_multiscale(root)
    keep = [i for i, dim in enumerate(image.dims) if dim != 'C']
    dims = tuple(image.dims[i] for i in keep)
    scale = tuple(image.scale[i] for i in keep)
    units = tuple(image.units[i] for i in keep)
    level_shapes = [
        tuple(level.shape[i] for i in keep) for level in image.levels
    ]
    shape = level_shapes[0]

    fitted = []
    for spec in specs:
        data = _lazy(spec.data_levels[0])
        here = [i for i, size in enumerate(data.shape) if size > 1]
        there = [i for i, size in enumerate(shape) if size > 1]
        if [(spec.axis_labels[i], data.shape[i]) for i in here] != [
            (dims[i], shape[i]) for i in there
        ]:
            raise SaveNormalizationError(
                f'Labels {spec.name!r} must have the same axes and shape as '
                f'the stored image: {spec.axis_labels} {data.shape} vs '
                f'{dims} {shape}.'
            )
        if not np.allclose(
            [spec.scale[i] for i in here],
            [scale[i] for i in there],
            rtol=1e-4,
            atol=0,
        ):
            raise SaveNormalizationError(
                f'Labels {spec.name!r} must have the same scale as the '
                f'stored image: {spec.axis_labels} {spec.scale} vs '
                f'{dims} {scale}.'
            )
        fitted.append(
            replace(
                spec,
                # Only the arrays of dask's experimental mode lack reshape.
                # pyrefly: ignore[missing-attribute]
                data_levels=(data.reshape(shape),),
                axis_labels=dims,
                scale=scale,
                units=units,
            )
        )
    return fitted, level_shapes


def _taken_names(
    root: zarr.Group, labels: Path, folders: list[str]
) -> set[str]:
    """What the store already has under the names in *folders*.

    Case is ignored: Windows and macOS would mix up ``Cells`` and ``cells``.
    """
    stored = {part.name for part in labels.glob('*')}
    if LABELS_GROUP in root:
        stored.update(
            ome_attrs(subgroup(root, LABELS_GROUP)).get('labels') or ()
        )
    wanted = {folder.lower() for folder in folders}
    return {name for name in stored if name.lower() in wanted}


def _renew_consolidated(path: Path) -> None:
    """Update the copy of all metadata that some stores keep at their root.

    Readers trust the copy, so they would not see the new labels.
    """
    import zarr

    root = zarr.open_group(str(path), mode='r')
    if root.metadata.consolidated_metadata is not None:
        with warnings.catch_warnings():
            # zarr warns that v3 doesn't define it, but this store has it.
            warnings.simplefilter('ignore')
            zarr.consolidate_metadata(str(path))


@contextmanager
def _staging(path: Path) -> Generator[tuple[Path, Path], None, None]:
    """Paths next to *path* for new data, and for what it replaces.

    Both are deleted at the end, but not old data that couldn't be put back.
    """
    staging = path.parent / f'.{uuid.uuid4().hex[:8]}.tmp'
    new, old = staging / 'new', staging / 'old'
    try:
        staging.mkdir()
        yield new, old
    except BaseException as e:
        if any(old.glob('*')):
            logger.error('Could not put %s back. It is in %s', path, old)
        else:
            shutil.rmtree(staging, ignore_errors=True)
        if isinstance(e, PermissionError):
            raise PermissionError(
                f'Read-only or in use: cannot write to {path}.'
            ) from e
        raise
    shutil.rmtree(staging, ignore_errors=True)


def _swap_in(
    moves: list[_Move],
    finish: Callable[[], None] = lambda: None,
) -> None:
    """Make all the moves.

    An error, also one in *finish*, moves everything back.
    """
    try:
        for new, place, old in moves:
            if place.exists():
                place.rename(old)
            new.rename(place)
        finish()
    except BaseException:
        for new, place, old in reversed(moves):
            if not new.exists():
                place.rename(new)
            if old.exists():
                old.rename(place)
        raise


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

    ome = ome_attrs(zarr.open(str(path), mode='r'))
    return not ome.keys().isdisjoint(
        {'bioformats2raw.layout', 'plate', 'well'}
    )


def _holds_an_image(path: Path) -> bool:
    """Whether the store's root is an image.

    Labels saved alone are a root image too, so those don't count.
    """
    import zarr

    root = zarr.open(str(path), mode='r')
    ome = ome_attrs(root)
    attrs: dict[str, Any] = root.attrs.asdict()
    ours = attrs.get(NDEVIO_ATTR) or {}
    is_labels = 'image-label' in ome or (
        set(ours.get('layer_types', ())) == {'labels'}
    )
    return 'multiscales' in ome and not is_labels


def _refuse_if_read_from(folder: Path, specs: list[LayerSaveSpec]) -> None:
    for spec in specs:
        if any(_reads_from(level, folder) for level in spec.data_levels):
            raise FileExistsError(
                f'Save under another name: {spec.name!r} still loads '
                f'its data from {folder}.'
            )


def _reads_from(level: Any, folder: Path) -> bool:
    """Whether *level* is loaded on demand from a Zarr array in *folder*.

    Replacing that store would change what an open layer shows, with no
    error: chunks that moved read as zeros.  Saving again would then write
    those zeros.
    """
    import zarr

    folder = folder.resolve()
    for array in graph_parts(getattr(level, 'dask', level)):
        if not isinstance(array, zarr.Array):
            continue
        store = array.store
        root = getattr(store, 'root', None) or getattr(store, 'path', None)
        if root is not None:
            location = Path(root, array.path).resolve()
            if folder in (location, *location.parents):
                return True
    return False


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
    if not images:
        root.attrs[NDEVIO_ATTR] = {
            'version': NDEVIO_ATTR_VERSION,
            'layer_types': ['labels'] * len(labels),
        }
    if label_specs:
        folders = _label_folders([s.name for s in label_specs])
        group = root.require_group(LABELS_GROUP)
        parent = Path(path, LABELS_GROUP)
        _write_labels(group, parent, label_specs, folders, level_shapes)


def _write_labels(
    group: zarr.Group,
    path: Path,
    specs: list[LayerSaveSpec],
    folders: list[str],
    level_shapes: list[tuple[int, ...]],
) -> None:
    """Write image-labels into the ``labels`` group at *path*, and list them."""
    zarr_format = group.metadata.zarr_format
    for spec, folder in zip(specs, folders, strict=True):
        # The spec wants the image's levels.
        data = _lazy_levels(spec)[0]
        _write_label(
            str(path / folder),
            spec,
            [_nearest(data, shape) for shape in level_shapes],
            image='../../',
            zarr_format=zarr_format,
        )

    names = list(ome_attrs(group).get('labels') or ())
    names += [folder for folder in folders if folder not in names]
    attrs: dict[str, Any] = group.attrs.asdict()
    ome = attrs
    if zarr_format == 3:
        ome = attrs.setdefault('ome', {'version': NGFF_VERSIONS[3]})
    ome['labels'] = names
    group.attrs.put(attrs)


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
    if len(levels) == 1 and first.layer_type == 'image':
        levels = _with_smaller_levels(levels[0])
    channels = [
        {
            'label': spec.name,
            'color': spec.color or _FALLBACK_COLORS[i % len(_FALLBACK_COLORS)],
            'active': spec.visible,
            'window': _window(spec, levels[0].dtype),
        }
        for i, spec in enumerate(specs)
    ]
    _write_multiscale(
        path,
        levels,
        name=image_name,
        axes=with_channel(first.axis_labels, 'C'),
        units=with_channel(first.units, None),
        scale=with_channel(first.scale, 1.0),
        channels=channels,
    )
    shapes = [_shape(level) for level in levels]
    return [(*shape[:c], *shape[c + 1 :]) for shape in shapes]


def _write_label(
    path: str,
    spec: LayerSaveSpec,
    levels: list[da.Array],
    image: str | None = None,
    zarr_format: ZarrFormat = 3,
) -> None:
    """Write one image-label.  *image* is where its image is, if it has one."""
    image_label: dict[str, Any] = {'version': NGFF_VERSIONS[zarr_format]}
    if image:
        image_label['source'] = {'image': image}
    if spec.label_colors:
        image_label['colors'] = [
            {'label-value': value, 'rgba': list(rgba)}
            for value, rgba in sorted(spec.label_colors.items())
        ]
    _write_multiscale(
        path,
        levels,
        name=spec.name,
        axes=spec.axis_labels,
        units=spec.units,
        scale=spec.scale,
        image_label=image_label,
        zarr_format=zarr_format,
    )


def _with_smaller_levels(image: da.Array) -> list[da.Array]:
    """*image*, and if it is large, copies with Y and X halved each time.

    Zoomed out, a viewer then doesn't have to load all of it.  Z is kept, so
    that every slice can be shown.
    """
    import dask.array as da

    def mean(block: np.ndarray, axis: Any = None) -> np.ndarray:
        average = block.mean(axis=axis)
        return average if block.dtype.kind == 'f' else np.rint(average)

    levels = [image]
    if max(image.shape[-2:]) <= _NEEDS_LEVELS:
        return levels
    halve = {image.ndim - 2: 2, image.ndim - 1: 2}
    while (
        max(levels[-1].shape[-2:]) > _SMALLEST_LEVEL
        and min(levels[-1].shape[-2:]) > 1
    ):
        smaller = da.coarsen(mean, levels[-1], halve, trim_excess=True)
        levels.append(smaller.astype(image.dtype))
    return levels


def _write_multiscale(
    path: str,
    levels: list[da.Array],
    *,
    name: str,
    axes: Iterable[str],
    units: Iterable[str | None],
    scale: Iterable[float],
    channels: Iterable[dict[str, Any]] = (),
    image_label: dict[str, Any] | None = None,
    zarr_format: ZarrFormat = 3,
) -> None:
    """Write one image group.  Only this uses the bioio-ome-zarr writer.

    That makes the arrays and most of the metadata.  Its own functions for
    pixels make every level from the first, a block at a time, which moves
    pixels when the sizes don't divide evenly.
    """
    import dask.array as da
    from bioio_ome_zarr.writers import Channel, OMEZarrWriter

    writer = OMEZarrWriter(
        store=path,
        level_shapes=[_shape(level) for level in levels],
        dtype=levels[0].dtype,
        zarr_format=zarr_format,
        image_name=name,
        channels=[Channel(**channel) for channel in channels],
        axes_names=[axis.lower() for axis in axes],
        axes_units=list(units),
        physical_pixel_size=list(scale),
    )
    writer.initialize()

    root = writer.root
    assert root is not None  # made by initialize()
    attrs: dict[str, Any] = root.attrs.asdict()
    ome = attrs.get('ome', attrs)  # NGFF 0.4 has its keys at the top level
    # A pixel's position is its center, also in napari.  The first pixel of a
    # smaller level covers several, so its center is further from the corner.
    full, *smaller = (
        dataset['coordinateTransformations']
        for dataset in ome['multiscales'][0]['datasets']
    )
    for steps in smaller:
        pairs = zip(steps[0]['scale'], full[0]['scale'], strict=True)
        shift = [(size - size_0) / 2 for size, size_0 in pairs]
        steps.append({'type': 'translation', 'translation': shift})
    if image_label:
        ome.pop('omero', None)  # a label image has no rendering channels
        ome['image-label'] = image_label
    root.attrs.put(attrs)

    # No two tasks share a chunk of the file, so they need no lock.
    chunked = [
        level.astype(array.dtype).rechunk(array.chunks)
        for level, array in zip(levels, writer.datasets, strict=True)
    ]
    # Its type leaves out the arrays of dask's experimental mode.
    # pyrefly: ignore[bad-argument-type]
    da.store(chunked, writer.datasets, lock=False)


def _shape(array: da.Array) -> tuple[int, ...]:
    """dask's own type allows NaN, for sizes that are not known yet."""
    return tuple(int(size) for size in array.shape)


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


def _lazy(level: Any) -> da.Array:
    """A dask view of one level, so it is written chunk by chunk."""
    import dask.array as da

    if isinstance(level, da.Array):
        return level
    if not hasattr(level, 'shape'):
        level = np.asarray(level)
    return da.from_array(level, chunks='auto')
