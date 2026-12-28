"""Write napari layers to OME-Zarr (NGFF 0.5, Zarr v3).

:func:`write_layers_to_ome_zarr` is the public API and the napari writer.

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

When only labels layers are saved there is no image to put them under, so
they are stacked as the root image and an ``ndevio`` attribute records
that they are labels.

Data is written chunk by chunk through dask.  To convert files, use
bioio-conversion (https://github.com/bioio-devs/bioio-conversion), which
writes the same layout.
"""

from __future__ import annotations

import json
import re
import shutil
import uuid
import zipfile
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np

from ._save_normalize import LayerSaveSpec, normalize_layer_data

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
) -> list[str]:
    """Write napari image and labels layers to one OME-Zarr store.

    Parameters
    ----------
    path : str
        Where to write the store, on a local disk: a folder
        (``.ome.zarr``), or one zip file (``.ozx``).  A store that is
        already there is replaced, once the new one is complete; anything
        else there raises ``FileExistsError``.
    layer_data : list of (data, attributes, layer_type)
        napari's FullLayerData tuples, as napari hands them to a writer or
        as ``Layer.as_layer_data_tuple()`` returns them.  Image layers must
        share axes, scale, units and number of levels; labels layers must
        have the image's axes and level-0 shape.

    Returns
    -------
    list of str
        The path written, as napari's writer protocol expects.

    """
    specs = normalize_layer_data(layer_data)
    if re.match(r'^[a-z0-9]+://', str(path)):
        raise ValueError(f'OME-Zarr is only written to a local path: {path}')
    _write_and_replace(Path(path), specs)
    return [str(path)]


# --- the store ------------------------------------------------------------


def _write_and_replace(path: Path, specs: list[LayerSaveSpec]) -> None:
    """Write next to *path*, then swap the finished store in.

    The layers may read lazily from the very store being replaced, and
    clearing it first would silently write zeros.  It also means that a
    save that fails leaves the old store as it was.
    """
    if path.exists() and not _is_zarr(path):
        raise FileExistsError(f'{path} exists and is not a Zarr store.')
    path.parent.mkdir(parents=True, exist_ok=True)
    staging = path.parent / f'.{uuid.uuid4().hex[:8]}.tmp'
    staging.mkdir()
    new, old = staging / 'new', staging / 'old'
    try:
        _write_specs(str(new), specs, image_name=path.stem)
        if _is_ozx(path):
            new = _zip_store(new, staging / 'new.ozx')
        if path.exists():
            path.rename(old)
        try:
            new.rename(path)
        except OSError:
            if old.exists():
                old.rename(path)
            raise
    finally:
        shutil.rmtree(staging, ignore_errors=True)


def _is_ozx(path: Path) -> bool:
    return path.suffix.lower() == '.ozx'


def _zip_store(store: Path, target: Path) -> Path:
    """Zip a finished store as NGFF's RFC-9 asks, and return *target*.

    Metadata first (the root's, then by depth) and no zip compression, as
    the chunks are compressed already.  bioio-ome-zarr's writer makes
    ``.ozx`` files too, but cannot put labels in them.
    """
    files = [
        f.relative_to(store).as_posix()
        for f in store.rglob('*')
        if f.is_file()
    ]
    files.sort(key=lambda f: (not f.endswith('zarr.json'), f.count('/'), f))
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_STORED) as archive:
        for file in files:
            archive.write(store / file, file)
        archive.comment = json.dumps(
            {
                'ome': {
                    'version': NGFF_VERSION,
                    'zipFile': {'centralDirectory': {'jsonFirst': True}},
                }
            }
        ).encode()
    return target


def _is_zarr(path: Path) -> bool:
    """Whether *path* is a Zarr store (or an empty folder)."""
    if _is_ozx(path):
        return path.is_file()
    return path.is_dir() and (
        any((path / f).exists() for f in ('zarr.json', '.zgroup', '.zarray'))
        or not any(path.iterdir())
    )


def _write_specs(
    path: str, specs: list[LayerSaveSpec], image_name: str
) -> None:
    import zarr

    images = [s for s in specs if s.layer_type == 'image']
    labels = [s for s in specs if s.layer_type == 'labels']
    root_specs, label_specs = (images, labels) if images else (labels, [])

    level_shapes = _write_root_image(path, root_specs, image_name)

    root = zarr.open_group(path, mode='r+')
    if not images:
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
            _write_label(f'{path}/{LABELS_GROUP}/{folder}', spec, level_shapes)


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

    stacked = da.stack([_lazy(s.data_levels[0]) for s in specs], axis=c)
    level_shapes = [
        tuple(int(d) for d in np.shape(level)) for level in first.data_levels
    ]
    channels = [
        Channel(
            label=spec.name,
            color=spec.color or _FALLBACK_COLORS[i % len(_FALLBACK_COLORS)],
            active=spec.visible,
            window=_window(spec, stacked.dtype),
        )
        for i, spec in enumerate(specs)
    ]
    writer = OMEZarrWriter(
        store=path,
        level_shapes=[with_channel(s, len(specs)) for s in level_shapes],
        dtype=stacked.dtype,
        zarr_format=3,
        image_name=image_name,
        channels=channels,
        axes_names=with_channel((a.lower() for a in first.axis_labels), 'c'),
        axes_units=with_channel(first.units, None),
        physical_pixel_size=with_channel(first.scale, 1.0),
    )
    writer.write_full_volume(stacked)
    return level_shapes


def _write_label(
    path: str,
    spec: LayerSaveSpec,
    level_shapes: list[tuple[int, ...]],
) -> None:
    """Write one image-label with the image's levels."""
    import zarr
    from bioio_ome_zarr.writers import OMEZarrWriter

    data = _lazy(spec.data_levels[0])
    writer = OMEZarrWriter(
        store=path,
        level_shapes=level_shapes,
        dtype=data.dtype,
        zarr_format=3,
        image_name=spec.name,
        axes_names=[a.lower() for a in spec.axis_labels],
        axes_units=list(spec.units),
        physical_pixel_size=list(spec.scale),
    )
    writer.write_full_volume(data)

    image_label: dict[str, Any] = {
        'version': NGFF_VERSION,
        'source': {'image': '../../'},
    }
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


def _lazy(level: Any) -> Any:
    """A dask view of one level, so it is written chunk by chunk."""
    import dask.array as da

    if isinstance(level, da.Array):
        return level
    if not hasattr(level, 'shape'):
        level = np.asarray(level)
    return da.from_array(level, chunks='auto')
