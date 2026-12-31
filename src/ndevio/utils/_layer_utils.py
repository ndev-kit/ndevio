"""Utilities for building napari layer data from BioImage objects."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import PurePath

    from bioio_base.types import ArrayLike

    from ._layer_types import FullLayerDataTuple


def file_stem(path: PurePath) -> str:
    """The file name without its extension: ``cells`` for ``cells.ome.zarr``."""
    stem = path.stem
    if stem.lower().endswith('.ome') and len(stem) > len('.ome'):
        return stem[: -len('.ome')]
    return stem


def build_layer_tuple(
    data: ArrayLike | Sequence[ArrayLike],
    *,
    layer_type: str,
    name: str,
    metadata: dict[str, Any],
    scale: tuple[float, ...],
    axis_labels: tuple[str, ...],
    units: tuple[str | None, ...],
    channel_idx: int = 0,
    total_channels: int = 1,
    rgb: bool = False,
    extra_kwargs: Mapping[str, Any] | None = None,
) -> FullLayerDataTuple:
    """Build a single FullLayerDataTuple for napari.

    Parameters
    ----------
    data : ArrayLike | Sequence[ArrayLike]
        Image data for this layer. A sequence of arrays is interpreted by
        napari as multiscale data (highest to lowest resolution).
    layer_type : str
        Layer type ('image', 'labels', etc.).
    name : str
        Layer name.
    metadata : dict
        Base metadata dict (bioimage, raw_metadata, etc.).
    scale : tuple[float, ...]
        Scale for each dimension.
    axis_labels : tuple[str, ...]
        Dimension labels.
    units : tuple[str | None, ...]
        Physical units for each dimension.
    channel_idx : int
        Channel index (for colormap/blending selection). Default 0.
    total_channels : int
        Total channels (for colormap selection). Default 1.
    rgb : bool
        Whether this is an RGB image.
    extra_kwargs : dict, optional
        Additional napari layer kwargs to merge (overrides defaults).

    Returns
    -------
    FullLayerDataTuple
        (data, metadata, layer_type) tuple.

    """
    from ._colormap_utils import get_colormap_for_channel

    layer_kwargs: dict[str, Any] = {
        'name': name,
        'metadata': metadata,
        'scale': scale,
        'axis_labels': axis_labels,
        'units': units,
    }

    if rgb:
        layer_kwargs['rgb'] = True
    elif layer_type == 'image':
        # Add colormap/blending for non-RGB images
        layer_kwargs['colormap'] = get_colormap_for_channel(
            channel_idx, total_channels
        )
        layer_kwargs['blending'] = (
            'additive'
            if channel_idx > 0 and total_channels > 1
            else 'translucent_no_depth'
        )

    # Apply extra overrides last
    if extra_kwargs:
        layer_kwargs.update(extra_kwargs)

    return (data, layer_kwargs, layer_type)
