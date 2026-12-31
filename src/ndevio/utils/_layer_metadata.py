"""Translate physical metadata from a BioImage for napari layers.

This module owns the OME-Zarr spec-version quirks and fallback behaviour that
previously lived scattered across ``nImage``'s ``layer_*`` properties.  Its
interface is deliberately small: given a ``BioImage`` (or any other
:class:`HasMetadata`) plus the squeezed dimension names, it returns a fully-resolved
:class:`LayerAttrs`.

Tests pass a lightweight stand-in for ``BioImage`` — no real files or BioImage
instances required.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable

logger = logging.getLogger(__name__)

# The dimension that is not a napari layer axis.  Channels are split into
# separate layers; an RGB(A) layer instead keeps its channels as an axis and
# hands its trailing Samples dim to napari as colour.
_CHANNEL_DIM = 'C'
_SAMPLES_DIM = 'S'

# Exceptions raised by BioImage readers when physical metadata is missing or
# stored in an old OME-Zarr format:
# - array-like inputs lack physical_pixel_sizes -> AttributeError
# - OME-Zarr v0.1/v0.2 lack 'coordinateTransformations' -> KeyError
# - v0.3 string-axes aren't normalised -> TypeError
_METADATA_UNAVAILABLE = (AttributeError, KeyError, TypeError)

# OME units that mean "no unit" in napari, or that make it refuse the layer.
_UNITS_NOT_FOR_NAPARI = frozenset(
    {'pixel', 'referenceframe', 'line', 'astronomicalunit'}
)


class HasMetadata(Protocol):
    """What is read from a ``BioImage``."""

    @property
    def scale(self) -> Any: ...
    @property
    def dimension_properties(self) -> Any: ...
    @property
    def metadata(self) -> Any: ...
    @property
    def ome_metadata(self) -> Any: ...
    @property
    def current_scene_index(self) -> int: ...


@dataclass(frozen=True)
class LayerAttrs:
    """Resolved physical metadata for a napari layer.

    The tuples are aligned 1:1 with the (squeezed) layer data dimensions —
    napari requires ``axis_labels`` and ``units`` to have exactly ``ndim``
    entries.
    """

    axis_labels: tuple[str, ...]
    scale: tuple[float, ...]
    units: tuple[str | None, ...]
    metadata: dict[str, Any]


def build_layer_attrs(
    image: HasMetadata, dims: Iterable[Hashable], *, rgb: bool = False
) -> LayerAttrs:
    """Resolve napari layer metadata from a BioImage.

    Parameters
    ----------
    image : BioImage
        The image to read physical metadata from (e.g. an ``nImage``).
    dims : iterable of str
        The squeezed dimension names of the layer data (e.g. from the
        reference xarray).
    rgb : bool
        Whether the layer is drawn as RGB(A).  If so the Samples dim is the
        colour and every other dim is an axis, a Channel dim included (an
        RGB layer is not split by channel).  Otherwise the Channel dim is
        excluded, because each channel becomes its own layer, and a Samples
        dim that is still present is an ordinary axis.  Either one is left
        unnamed when it stays as an axis.

    Returns
    -------
    LayerAttrs
        Axis labels, scale, units, and the layer metadata dict.  Physical
        metadata that cannot be read falls back to ``scale=1.0`` / ``units=None``
        rather than raising.
    """
    excluded = _SAMPLES_DIM if rgb else _CHANNEL_DIM
    axes = tuple(str(d) for d in dims if d != excluded)
    # A Channel or Samples dim left as a slider is often a reader's guess, so
    # give it napari's default name (its negative index) instead.
    axis_labels = tuple(
        str(i - len(axes)) if d in (_CHANNEL_DIM, _SAMPLES_DIM) else d
        for i, d in enumerate(axes)
    )
    scale = list(_resolve_scale(image, axes))
    units = list(_resolve_units(image, axes))
    stated = _ome_sizes(image)
    for i, axis in enumerate(axes):
        if units[i] is None and axis in stated:
            scale[i], units[i] = stated[axis]
    return LayerAttrs(
        axis_labels=axis_labels,
        scale=tuple(scale),
        units=tuple(units),
        metadata=_resolve_metadata(image),
    )


def _ome_sizes(image: HasMetadata) -> dict[str, tuple[float, str]]:
    """The size and unit of each axis that an OME-TIFF states.

    bioio-ome-tiff gives sizes without their units, and no time step.  Its
    raw metadata is the file's own OME.  ``ome_metadata`` isn't used, because
    for other formats bioio makes it up, always in micrometers.
    """
    images = getattr(image.metadata, 'images', ())
    if not images:
        return {}
    pixels = images[image.current_scene_index].pixels
    sizes = {'T': (pixels.time_increment, pixels.time_increment_unit)}
    for axis in 'zyx':
        size = getattr(pixels, f'physical_size_{axis}')
        unit = getattr(pixels, f'physical_size_{axis}_unit')
        sizes[axis.upper()] = (size, unit)
    return {
        axis: (float(size), unit.name.lower())
        for axis, (size, unit) in sizes.items()
        if size and unit.name.lower() not in _UNITS_NOT_FOR_NAPARI
    }


def _resolve_scale(
    image: HasMetadata, axis_labels: tuple[str, ...]
) -> tuple[float, ...]:
    """Read per-axis scale from *image*, defaulting each axis to 1.0."""
    try:
        bio_scale = image.scale
    except _METADATA_UNAVAILABLE:
        return tuple(1.0 for _ in axis_labels)
    return tuple(getattr(bio_scale, dim, None) or 1.0 for dim in axis_labels)


def _resolve_units(
    image: HasMetadata, axis_labels: tuple[str, ...]
) -> tuple[str | None, ...]:
    """Read per-axis units from *image*, defaulting each axis to None."""
    try:
        dim_props = image.dimension_properties
    except _METADATA_UNAVAILABLE:
        return tuple(None for _ in axis_labels)

    def _get_unit(dim: str) -> str | None:
        prop = getattr(dim_props, dim, None)
        return prop.unit if prop else None

    return tuple(_get_unit(dim) for dim in axis_labels)


def _resolve_metadata(image: HasMetadata) -> dict[str, Any]:
    """Build the layer metadata dict, tolerating unparseable OME metadata."""
    meta: dict[str, Any] = {
        'nimage': image,
        # The old key, for the same object.  It can't warn, because napari
        # copies this into a plain dict.  Remove it in 2027-Q2.
        'bioimage': image,
        'raw_image_metadata': image.metadata,
    }

    try:
        meta['ome_metadata'] = image.ome_metadata
    except NotImplementedError:
        pass  # Reader doesn't support OME metadata
    except (ValueError, TypeError, KeyError) as e:
        # Some files have metadata that doesn't conform to OME schema, despite
        # bioio attempting to parse it (e.g. CZI files with LatticeLightsheet
        # acquisition mode).  Log a warning but keep the raw metadata.
        logger.warning(
            'Could not parse OME metadata: %s. '
            "Raw metadata is still available in 'raw_image_metadata'.",
            e,
        )
    return meta


__all__ = ['LayerAttrs', 'build_layer_attrs']
