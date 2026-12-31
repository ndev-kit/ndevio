"""Turn napari's layer data tuples into what the writers need.

napari hands a writer ``(data, attributes, layer_type)`` tuples, where
``data`` is one array or a multiscale sequence of them.  Each becomes a
validated :class:`LayerSaveSpec`.
"""

from __future__ import annotations

import logging
import math
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..utils._layer_types import SavedLayerType

logger = logging.getLogger(__name__)

# napari's name for the (data, attributes, layer_type) of a layer.
FullLayerDataTuple = tuple[Any, dict[str, Any], str]

# The axes a layer may have, in NGFF's order; the writer adds C.
_AXES = ('T', 'Z', 'Y', 'X')

# napari names unnamed axes '-1', '-2', ... ('axis -1' in older versions).
_PLACEHOLDER_AXIS = re.compile(r'^(axis )?-\d+$')

# napari's default unit says nothing physical.
_NO_UNIT = frozenset({'pixel', 'px', ''})

_HEX = re.compile(r'^#?([0-9a-fA-F]{6})([0-9a-fA-F]{2})?$')

# Between the channel and the file in the names nImage gives layers.
_NAME_DELIMITER = ' :: '


class SaveNormalizationError(Exception):
    """Raised when napari layer data cannot be normalized for saving.

    Not a ``ValueError``: napari takes those to mean that no writer fits, and
    doesn't show the message.
    """


@dataclass(frozen=True)
class LayerSaveSpec:
    """One napari layer, checked and ready to write."""

    data_levels: tuple[Any, ...]  # level 0 first (highest resolution)
    layer_type: SavedLayerType
    name: str
    scale: tuple[float, ...]
    axis_labels: tuple[str, ...]
    units: tuple[str | None, ...]
    # Display, written to omero.channels (images) or image-label (labels).
    color: str | None = None  # 'RRGGBB'
    contrast_limits: tuple[float, float] | None = None
    visible: bool = True
    label_colors: dict[int, tuple[int, int, int, int]] = field(
        default_factory=dict
    )


def normalize_layer_data(
    layer_data: list[FullLayerDataTuple],
) -> list[LayerSaveSpec]:
    """Normalize a list of FullLayerData tuples into LayerSaveSpec objects.

    RGB layers (``rgb=True`` in attributes) are expanded into one spec per
    colour channel (R, G, B) so they map onto the C-first
    OME-Zarr layout without adding a spurious sample axis.
    """
    specs: list[LayerSaveSpec] = []
    for entry in _with_short_names(layer_data):
        _, attrs, _ = entry
        _warn_if_moved(attrs)
        if attrs.get('rgb'):
            specs.extend(_normalize_rgb_as_channel_specs(entry))
        else:
            specs.append(_normalize_single_layer(entry))
    if not specs:
        raise SaveNormalizationError('At least one layer is required.')
    return specs


def _with_short_names(
    layer_data: list[FullLayerDataTuple],
) -> list[FullLayerDataTuple]:
    """Name layers ``'DAPI'``, not ``'DAPI :: 0 :: Image :: cells.ome'``.

    nImage adds the scene and file to the names of the layers it opens.
    Written back, they would pile up with every save.  Layers of one type
    whose short names would clash keep their full names.
    """
    short: dict[str, list[str]] = {}
    for _, attrs, kind in layer_data:
        name = str((attrs or {}).get('name') or '')
        short.setdefault(kind, []).append(name.split(_NAME_DELIMITER)[0])
    named: list[FullLayerDataTuple] = []
    for data, attrs, kind in layer_data:
        attrs = dict(attrs or {})
        name = str(attrs.get('name') or '').split(_NAME_DELIMITER)[0]
        # nImage gives an RGB layer no channel name to shorten to.
        if not attrs.get('rgb') and short[kind].count(name) == 1:
            attrs['name'] = name
        named.append((data, attrs, kind))
    return named


def _warn_if_moved(attrs: Mapping[str, Any]) -> None:
    """Say so when a layer has a transform that is not written."""
    lost = []
    for key in ('translate', 'shear'):
        value = attrs.get(key)
        if value is not None and np.any(np.asarray(value, dtype=float)):
            lost.append(key)
    for key in ('rotate', 'affine'):
        value = attrs.get(key)
        if value is None:
            continue
        value = np.asarray(value, dtype=float)
        still = np.eye(len(value)) if value.ndim == 2 else 0
        if not np.allclose(value, still):
            lost.append(key)
    if lost:
        logger.warning(
            'Layer %r: %s not saved, only scale is.',
            attrs.get('name'),
            ', '.join(lost),
        )


def _normalize_rgb_as_channel_specs(
    entry: FullLayerDataTuple,
) -> list[LayerSaveSpec]:
    """Expand a single RGB layer ``(..., S)`` into one LayerSaveSpec per colour channel.

    napari stores RGB images with the samples axis last ``(Y, X, S)`` and sets
    ``rgb=True`` in layer attributes.  OME-Zarr has no Samples axis; each
    colour channel is written as a separate C slice so the on-disk shape is
    ``(3, Y, X)``, stacked naturally by the writer.  Alpha is dropped.
    """
    data, attrs, _ = entry
    data_levels = _normalize_levels(data)
    shape = np.shape(data_levels[0])
    if shape[-1] == 4:
        # As a channel, an opaque alpha would add white over the image.
        logger.warning(
            'Layer %r: alpha not saved to OME-Zarr.', attrs.get('name')
        )
    channel_labels = ('R', 'G', 'B')
    axis_labels = _normalize_axis_labels(
        attrs.get('axis_labels'), len(shape) - 1
    )
    scale = _normalize_scale(attrs.get('scale'), len(axis_labels))
    units = _normalize_units(attrs.get('units'), len(axis_labels))
    base_name = str(attrs.get('name') or 'Image')
    colors = {'R': 'FF0000', 'G': '00FF00', 'B': '0000FF'}
    return [
        LayerSaveSpec(
            data_levels=tuple(lvl[..., i] for lvl in data_levels),
            layer_type='image',
            name=f'{base_name}_{ch}',
            scale=scale,
            axis_labels=axis_labels,
            units=units,
            color=colors[ch],
            visible=bool(attrs.get('visible', True)),
        )
        for i, ch in enumerate(channel_labels)
    ]


def _saved_layer_type(layer_type: str) -> SavedLayerType:
    match (layer_type or 'image').lower():
        case 'image':
            return 'image'
        case 'labels':
            return 'labels'
        case other:
            raise SaveNormalizationError(
                f'Only image and labels layers can be saved, not {other}.'
            )


def _normalize_single_layer(entry: FullLayerDataTuple) -> LayerSaveSpec:
    data, attrs, layer_type = entry
    normalized_type = _saved_layer_type(layer_type)

    data_levels = _normalize_levels(data)
    axis_labels = _normalize_axis_labels(
        attrs.get('axis_labels'), len(np.shape(data_levels[0]))
    )
    scale = _normalize_scale(attrs.get('scale'), len(axis_labels))
    units = _normalize_units(attrs.get('units'), len(axis_labels))

    display: dict[str, Any] = {'visible': bool(attrs.get('visible', True))}
    if normalized_type == 'image':
        display['color'] = colormap_color(attrs.get('colormap'))
        display['contrast_limits'] = _normalize_limits(
            attrs.get('contrast_limits')
        )
    else:
        dtype = np.dtype(data_levels[0].dtype)
        if dtype.kind not in 'iub':
            raise SaveNormalizationError(
                f'Labels {attrs.get("name")!r} must be integers, not {dtype}.'
            )
        display['label_colors'] = label_colors(attrs.get('colormap'))

    return LayerSaveSpec(
        data_levels=data_levels,
        layer_type=normalized_type,
        name=str(attrs.get('name') or normalized_type.title()),
        scale=scale,
        axis_labels=axis_labels,
        units=units,
        **display,
    )


def colormap_color(colormap: Any) -> str | None:
    """The brighter end of a colormap, as OMERO's ``'RRGGBB'``.

    OMERO stores one colour per channel, drawn from black, which is what a
    single-hue napari colormap is.  For a many-colour LUT (``'magma'``) or
    an inverted one, the brighter end is the closest OMERO can say.

    Accepts napari's layer state (a dict with ``colors``), a ``Colormap``, a
    hex string, or a colormap name (looked up in napari, if it is
    installed).
    """
    if colormap is None:
        return None
    if isinstance(colormap, str):
        match = _HEX.match(colormap)
        if match:
            return match.group(1).upper()
        try:
            from napari.utils.colormaps import ensure_colormap
        except ImportError:
            return None
        try:
            colormap = ensure_colormap(colormap)
        except KeyError:
            return None
    colors = (
        colormap.get('colors')
        if isinstance(colormap, Mapping)
        else getattr(colormap, 'colors', None)
    )
    if colors is None:
        return None
    colors = np.asarray(colors, dtype=float)[:, :3]
    brighter = max(colors[-1], colors[0], key=lambda c: c.sum())
    return ''.join(f'{round(float(c) * 255):02X}' for c in brighter)


def label_colors(colormap: Any) -> dict[int, tuple[int, int, int, int]]:
    """Label value to RGBA (0-255) for colours set per label.

    Only a direct colormap (napari's ``DirectLabelColormap``, or a dict)
    names colours per label; a cyclic one is a palette, which
    ``image-label`` cannot say, so it gives nothing.  The background and
    the default (``None``) entry are left out.
    """
    color_dict = getattr(colormap, 'color_dict', None)
    if color_dict is None and isinstance(colormap, Mapping):
        color_dict = colormap.get('color_dict', colormap)
    if not isinstance(color_dict, Mapping):
        return {}
    out: dict[int, tuple[int, int, int, int]] = {}
    for key, value in color_dict.items():
        if key is None or isinstance(key, str):
            continue
        try:
            label = int(key)
            rgba = np.asarray(value, dtype=float).ravel()
        except (TypeError, ValueError):
            continue
        if label == 0 or rgba.size not in (3, 4):
            continue
        if rgba.size == 3:
            rgba = np.append(rgba, 1.0)
        r, g, b, a = (round(float(c) * 255) for c in rgba)
        out[label] = (r, g, b, a)
    return out


def _normalize_limits(limits: Any) -> tuple[float, float] | None:
    """Contrast limits someone or something chose, else None.

    napari gives a layer (0, 1) until it is first shown, so a hidden layer
    may have it whatever its data holds.
    """
    try:
        low, high = (float(v) for v in limits)
    except (TypeError, ValueError):
        return None
    if (low, high) == (0.0, 1.0):
        return None
    return (low, high) if low < high and math.isfinite(high - low) else None


def _normalize_levels(data: Any) -> tuple[Any, ...]:
    """A tuple of arrays, highest resolution first.

    napari's ``MultiScaleData`` is a sequence of arrays that also has the
    ``shape`` and ``dtype`` of level 0.
    """
    if not isinstance(data, Sequence):
        return (data,)
    if not data:
        raise SaveNormalizationError('Layer data sequence cannot be empty.')
    if hasattr(data[0], 'shape'):
        return tuple(data)
    return (np.asarray(data),)


def _normalize_axis_labels(
    axis_labels: Sequence[object] | None,
    ndim: int,
) -> tuple[str, ...]:
    """Upper-case axis names, with napari's placeholders filled in."""
    if ndim > len(_AXES):
        raise SaveNormalizationError(
            f'Layers can be saved with at most {len(_AXES)} axes '
            f'({"".join(_AXES)}); this layer has {ndim}.'
        )
    defaults = _AXES[-ndim:]
    if axis_labels is None:
        return defaults
    if len(axis_labels) != ndim:
        raise SaveNormalizationError(
            'axis_labels length must match the saved data ndim.'
        )
    names = tuple(
        default if _PLACEHOLDER_AXIS.match(str(label)) else str(label).upper()
        for label, default in zip(axis_labels, defaults, strict=True)
    )
    in_order = names == tuple(a for a in _AXES if a in names)
    if not in_order or sum(a != 'T' for a in names) < 2:
        raise SaveNormalizationError(
            f'Layer axes {tuple(axis_labels)} cannot be written: OME files '
            'need axes named T, Z, Y and X, in that order. Split a '
            'channel axis into one layer per channel first.'
        )
    return names


def _normalize_scale(
    scale: Sequence[float] | None,
    ndim: int,
) -> tuple[float, ...]:
    if scale is None:
        return (1.0,) * ndim
    if len(scale) != ndim:
        raise SaveNormalizationError('scale length must match axis_labels.')
    return tuple(float(v) for v in scale)


def _normalize_units(
    units: Sequence[object] | None,  # strings, or units of pint
    ndim: int,
) -> tuple[str | None, ...]:
    if units is None:
        return (None,) * ndim
    if len(units) != ndim:
        raise SaveNormalizationError('units length must match axis_labels.')
    return tuple(
        None if u is None or str(u) in _NO_UNIT else str(u) for u in units
    )


def local_path(path: str | Path, file_format: str) -> Path:
    """*path*, unless it is on the web, where nothing can be saved."""
    if re.match(r'^[a-z0-9]+://', str(path)):
        raise SaveNormalizationError(
            f'Save to a local folder: {file_format} is not written to {path}.'
        )
    return Path(path)


def graph_parts(node: Any) -> Iterator[Any]:
    """Everything in a dask graph, whoever made it and however.

    Shows which files a lazy layer still reads from.
    """
    yield node
    if isinstance(node, Mapping):
        children = list(node.values())
    elif isinstance(node, (list, tuple)):
        children = list(node)
    else:  # dask's own task types
        children = [
            getattr(node, name, None) for name in ('value', 'args', 'kwargs')
        ]
    for child in children:
        if child is not None:
            yield from graph_parts(child)


def validate_compatible_layers(specs: list[LayerSaveSpec]) -> None:
    """Validate specs for writing to a single OME-Zarr store.

    Image specs are stacked along the C axis at the store root; they must all
    share axis_labels, shape, scale, units, and resolution level count.

    Labels specs each go to a ``labels/<name>/`` NGFF subgroup when images are
    also present.  In a pure-labels export they are stacked to the root and are
    subject to the same C-axis compatibility rules.
    """
    image_specs = [s for s in specs if s.layer_type == 'image']
    labels_specs = [s for s in specs if s.layer_type == 'labels']

    # Image specs stacked to root must be mutually compatible.
    if len(image_specs) > 1:
        _check_group_compatible(image_specs)
    # Pure-labels: stacked to root, must also be mutually compatible.
    if not image_specs and len(labels_specs) > 1:
        _check_group_compatible(labels_specs)
    # Mixed: each label image lives under the image and shares its grid.
    # Its pyramid is rebuilt to the image's levels, so only level 0 must
    # match.
    if image_specs and labels_specs:
        first = image_specs[0]
        shape = tuple(np.shape(first.data_levels[0]))
        for spec in labels_specs:
            if spec.axis_labels != first.axis_labels or (
                tuple(np.shape(spec.data_levels[0])) != shape
            ):
                raise SaveNormalizationError(
                    f'Labels {spec.name!r} must have the same axes and shape '
                    f'as the image to be saved under it: '
                    f'{spec.axis_labels} {np.shape(spec.data_levels[0])} vs '
                    f'{first.axis_labels} {shape}.'
                )


def check_same_grid(specs: list[LayerSaveSpec]) -> None:
    """Raise SaveNormalizationError if specs differ in more than their values."""
    facts = {
        'axis_labels': [s.axis_labels for s in specs],
        'shape': [np.shape(s.data_levels[0]) for s in specs],
        'scale': [s.scale for s in specs],
        'units': [s.units for s in specs],
        'number of resolution levels': [len(s.data_levels) for s in specs],
        'the shape of every resolution level': [
            [np.shape(level) for level in s.data_levels] for s in specs
        ],
    }
    for what, values in facts.items():
        if any(value != values[0] for value in values):
            raise SaveNormalizationError(
                f'All layers must share {what} to be exported together: '
                f'{values}.'
            )


def _check_group_compatible(specs: list[LayerSaveSpec]) -> None:
    """Raise SaveNormalizationError if specs cannot be stacked along the C axis."""
    check_same_grid(specs)
    dtypes = [np.dtype(s.data_levels[0].dtype) for s in specs]
    common = np.result_type(*dtypes)
    if common.kind == 'f' and any(
        d.kind in 'iu' and d.itemsize == 8 for d in dtypes
    ):
        # float64 cannot hold every 64-bit integer.
        raise SaveNormalizationError(
            'Layers cannot be stacked as channels without changing their '
            f'values: {[str(d) for d in dtypes]}. Convert them to one dtype.'
        )
