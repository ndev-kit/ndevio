"""Write napari layers to one OME-TIFF, and record which are labels.

:func:`write_layers_to_ome_tiff` is the public API.  napari's own save uses it
through :func:`napari_write_ome_tiff`, and the I/O Utilities widget writes its
files with :func:`write_ome_tiff`.

Every layer is a channel.  OME has no word for a channel that holds labels, so
the types go in an annotation, which other software ignores::

    <CommentAnnotation ID="Annotation:0" Namespace="ndevio">
      <Value>{"version": 1, "layer_types": ["image", "labels"]}</Value>
    </CommentAnnotation>

The image refers to it, so that a file with several images can say it for each.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from dataclasses import replace
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

import numpy as np

from ..utils._layer_utils import file_stem
from ._layers import (
    FullLayerDataTuple,
    LayerSaveSpec,
    SaveNormalizationError,
    check_same_grid,
    graph_parts,
    local_path,
    normalize_layer_data,
)
from ._ome_zarr import NDEVIO_ATTR, NDEVIO_ATTR_VERSION, _staging

if TYPE_CHECKING:
    from ome_types import OME

    from ..utils._layer_types import SavedLayerType

# What an OME-TIFF can hold.  Not complex numbers, which napari can't show.
_OME_DTYPES = tuple(
    np.dtype(t) for t in ('u1', 'i1', 'u2', 'i2', 'i4', 'u4', 'f4', 'f8')
)
# Tried in this order when the layers' own dtype doesn't hold every value.
_WIDER_DTYPES = tuple(np.dtype(t) for t in ('u2', 'i4', 'u4', 'f4', 'f8'))


_Unit = TypeVar('_Unit', bound=Enum)


def write_layers_to_ome_tiff(
    path: str | Path,
    layer_data: Sequence[FullLayerDataTuple],
    *,
    overwrite: bool = False,
) -> list[str]:
    """Write napari image and labels layers to one OME-TIFF.

    :class:`ndevio.nImage` reads back the same layers, with their names,
    types, scale, units and axes, and one color per image.  OME-TIFF has no
    place for contrast limits, label colors or visibility, so those are not
    saved.  Of a multiscale layer only the full resolution is.

    All channels of a TIFF have one dtype: that of the images, if it holds
    every label id, and otherwise the first of uint16, int32, uint32, float32
    and float64 that holds every value exactly.  The images then have that
    dtype when they are opened again.  Everything is loaded into memory.

    Parameters
    ----------
    path : str or Path
        The file to write, on a local disk, e.g. ``cells.ome.tiff``.
    layer_data : list of (data, attributes, layer_type)
        napari's FullLayerData tuples, as napari hands them to a writer or
        as ``Layer.as_layer_data_tuple()`` returns them.  All must share
        axes, shape, scale and units; labels may leave out the units.  An RGB
        layer must be the only one.  A time step without a unit is saved as
        seconds, OME's default.
    overwrite : bool
        Replace a file that is already there, once the new one is complete.
        Without it ``FileExistsError`` is raised, and always for a file that
        a layer in *layer_data* still loads its data from.

    Returns
    -------
    list of str
        The path written, as napari's writer protocol expects.

    """
    target = local_path(path, 'OME-TIFF')
    if target.exists():
        if not overwrite:
            raise FileExistsError(
                f'{path} already exists. Pass overwrite=True to replace it.'
            )
        _refuse_if_read_from(target, layer_data)
    try:
        _write_layers(target, layer_data)
    except ValueError as e:
        # From OME, e.g. for a negative scale.  napari hides ValueErrors.
        raise SaveNormalizationError(f'Not saved as OME-TIFF: {e}') from e
    return [str(path)]


def napari_write_ome_tiff(
    path: str, layer_data: Sequence[FullLayerDataTuple]
) -> list[str]:
    """Save from napari, which replaces a file that is already there."""
    return write_layers_to_ome_tiff(path, layer_data, overwrite=True)


def write_ome_tiff(
    path: Path,
    data: Any,
    ome: OME,
    layer_types: Sequence[SavedLayerType] | None = None,
) -> None:
    """Write *data* with its metadata, and the layer type of each channel.

    The file appears at *path* when it is complete, so an error leaves the old
    one, and data that is still read from there arrives.
    """
    from bioio_ome_tiff.writers import OmeTiffWriter
    from ome_types.model import (
        AnnotationRef,
        CommentAnnotation,
        StructuredAnnotations,
    )

    if layer_types is not None:
        note = CommentAnnotation(
            id='Annotation:0',
            namespace=NDEVIO_ATTR,
            value=json.dumps(
                {
                    'version': NDEVIO_ATTR_VERSION,
                    'layer_types': list(layer_types),
                }
            ),
        )
        if ome.structured_annotations is None:
            ome.structured_annotations = StructuredAnnotations()
        ome.structured_annotations.append(note)
        ome.images[0].annotation_refs.append(AnnotationRef(id=note.id))
    path.parent.mkdir(parents=True, exist_ok=True)
    with _staging(path) as (new, _):
        OmeTiffWriter.save(data, str(new), ome_xml=ome)
        os.replace(new, path)


def _write_layers(
    path: Path, layer_data: Sequence[FullLayerDataTuple]
) -> None:
    if any((attrs or {}).get('rgb') for _, attrs, _ in layer_data):
        if len(layer_data) > 1:
            raise SaveNormalizationError(
                'Save each RGB layer on its own: an OME-TIFF can hold it '
                'only without other layers.'
            )
        data, specs = _rgb_channel(layer_data[0])
        dim_order = 'TCZYXS'
    else:
        specs = _on_one_grid(normalize_layer_data(layer_data))
        data = _stack_channels(specs)
        dim_order = 'TCZYX'
    ome = _build_ome(data, dim_order, specs, image_name=file_stem(path))
    write_ome_tiff(path, data, ome, [spec.layer_type for spec in specs])


def _rgb_channel(
    layer: FullLayerDataTuple,
) -> tuple[np.ndarray, list[LayerSaveSpec]]:
    """An RGB(A) layer as one channel with samples, and its spec."""
    data, attrs, kind = layer
    level = data[0] if isinstance(data, Sequence) else data
    pixels = np.asarray(level)
    # The samples aren't an axis of the layer.
    grid = (pixels[..., 0], {**attrs, 'rgb': False}, kind)
    specs = normalize_layer_data([grid])
    pixels = pixels.astype(_common_dtype([pixels], [pixels]), copy=False)
    return _as_tzyx(pixels, specs[0].axis_labels)[:, None], specs


def _on_one_grid(specs: list[LayerSaveSpec]) -> list[LayerSaveSpec]:
    """The full resolution of each layer, if they all fit in one image."""
    units = next((s.units for s in specs if s.layer_type == 'image'), None)
    specs = [
        replace(
            spec,
            data_levels=spec.data_levels[:1],
            # A layer made in napari may have no unit.
            units=spec.units if any(spec.units) else units or spec.units,
        )
        for spec in specs
    ]
    check_same_grid(specs)
    return specs


def _stack_channels(specs: list[LayerSaveSpec]) -> np.ndarray:
    """All layers as the channels of one TCZYX array."""
    arrays = [np.asarray(spec.data_levels[0]) for spec in specs]
    # bioio can't write booleans.
    arrays = [a.astype('u1') if a.dtype == bool else a for a in arrays]
    for spec, array in zip(specs, arrays, strict=True):
        if spec.layer_type == 'labels' and array.dtype.kind not in 'iu':
            raise SaveNormalizationError(
                f'Labels {spec.name!r} must be integers, not {array.dtype}.'
            )
    images = [
        array
        for spec, array in zip(specs, arrays, strict=True)
        if spec.layer_type == 'image'
    ]
    dtype = _common_dtype(arrays, images or arrays)
    return np.stack(
        [
            _as_tzyx(array.astype(dtype, copy=False), spec.axis_labels)
            for spec, array in zip(specs, arrays, strict=True)
        ],
        axis=1,
    )


def _as_tzyx(array: np.ndarray, axes: tuple[str, ...]) -> np.ndarray:
    """The array with an axis of size 1 for each of TZYX that it lacks."""
    return array[tuple(slice(None) if a in axes else None for a in 'TZYX')]


def _common_dtype(
    arrays: list[np.ndarray], preferred: list[np.ndarray]
) -> np.dtype:
    """The dtype of the *preferred* arrays, or a wider one that fits all."""
    own = np.result_type(*(array.dtype for array in preferred))
    for dtype in (own, *_WIDER_DTYPES):
        if dtype in _OME_DTYPES and all(_fits(a, dtype) for a in arrays):
            return dtype
    raise SaveNormalizationError(
        'OME-TIFF has no dtype that holds every value of these layers: '
        f'{[str(a.dtype) for a in arrays]}.'
    )


def _fits(array: np.ndarray, dtype: np.dtype) -> bool:
    """Whether *dtype* holds every value of *array* exactly."""
    if array.dtype.kind not in 'iu':
        return np.can_cast(array.dtype, dtype)
    low, high = int(array.min()), int(array.max())
    if dtype.kind == 'f':
        limit = 2 ** (np.finfo(dtype).nmant + 1)
        return -limit <= low and high <= limit
    return np.iinfo(dtype).min <= low and high <= np.iinfo(dtype).max


def _build_ome(
    data: np.ndarray,
    dim_order: str,
    specs: list[LayerSaveSpec],
    image_name: str,
) -> OME:
    from bioio_ome_tiff.writers import OmeTiffWriter
    from ome_types.model import UnitsLength, UnitsTime

    is_rgb = dim_order.endswith('S')
    ome = OmeTiffWriter.build_ome(
        [data.shape],
        [data.dtype],
        dimension_order=[dim_order],
        channel_names=[[spec.name for spec in specs]],
        image_name=[image_name],
        # White says that nobody chose a color.
        channel_colors=None
        if is_rgb
        else [[list(bytes.fromhex(s.color or 'FFFFFF')) for s in specs]],
    )
    pixels = ome.images[0].pixels
    grid = specs[0]
    for axis, size, unit in zip(
        grid.axis_labels, grid.scale, grid.units, strict=True
    ):
        if axis != 'T':
            setattr(pixels, f'physical_size_{axis.lower()}', size)
            setattr(
                pixels,
                f'physical_size_{axis.lower()}_unit',
                _ome_unit(UnitsLength, unit or 'pixel'),
            )
        elif unit or size != 1:
            pixels.time_increment = size
            pixels.time_increment_unit = _ome_unit(UnitsTime, unit or 's')
    return ome


def _ome_unit(units: type[_Unit], unit: str) -> _Unit:
    """The OME unit for ``'micrometer'``, as napari says it, or ``'µm'``."""
    for known in units:
        if unit in (known.name.lower(), known.value):
            return known
    raise SaveNormalizationError(
        f'OME-TIFF cannot hold the unit {unit!r}. Change it to one like '
        "'micrometer' or 'second'."
    )


def _refuse_if_read_from(
    path: Path, layer_data: Sequence[FullLayerDataTuple]
) -> None:
    """Refuse to replace a file that a layer opens each time it draws.

    The layer would then show the new file's data, or fail.
    """
    for data, attrs, _ in layer_data:
        for level in data if isinstance(data, Sequence) else [data]:
            for part in graph_parts(getattr(level, 'dask', None)):
                if (
                    isinstance(part, str)
                    and Path(part).name.lower() == path.name.lower()
                    and os.path.exists(part)
                    and os.path.samefile(part, path)
                ):
                    raise FileExistsError(
                        f'Save under another name: {(attrs or {}).get("name")!r} '
                        f'still loads its data from {path}.'
                    )
