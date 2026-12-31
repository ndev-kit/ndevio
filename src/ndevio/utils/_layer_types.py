"""Read which channels ndevio's writers saved as labels.

OME can't say whether a channel is an image or labels, so the writers add it:
an ``ndevio`` attribute in OME-Zarr, an ``ndevio`` annotation in OME-TIFF.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

if TYPE_CHECKING:
    from npe2.types import LayerName
    from ome_types import OME

# The layers that ndevio's writers can save.
SavedLayerType = Literal['image', 'labels']


class LayerData(NamedTuple):
    """A layer for napari: its ``LayerDataTuple``, with names.

    ``Layer.create(*layer)`` makes the layer.
    """

    data: Any
    """An array, or a list of them for a multiscale layer."""

    attributes: dict[str, Any]
    """Keyword arguments of the layer, such as ``name`` and ``scale``."""

    layer_type: LayerName


def recorded_layer_types(
    raw_metadata: Any, scene_index: int, n_channels: int
) -> list[SavedLayerType]:
    """``'image'`` or ``'labels'`` per channel; ``'image'`` if not recorded.

    *raw_metadata* is what the bioio reader gives: the OME of an OME-TIFF, or
    the metadata of a zarr group.  Types that don't match the channels are
    left out, as other software may have changed the file.
    """
    if hasattr(raw_metadata, 'structured_annotations'):
        ours = _annotation(raw_metadata, scene_index)
    else:
        ours = (getattr(raw_metadata, 'attributes', None) or {}).get('ndevio')
    types = ours.get('layer_types') if isinstance(ours, dict) else None
    if (
        not isinstance(types, list)
        or len(types) != n_channels
        or any(t not in ('image', 'labels') for t in types)
    ):
        return ['image'] * n_channels
    return ['labels' if t == 'labels' else 'image' for t in types]


def _annotation(ome: OME, scene_index: int) -> Any:
    """What ndevio's annotation of this image says, if it has one."""
    refs = {ref.id for ref in ome.images[scene_index].annotation_refs}
    for note in ome.structured_annotations or ():
        if note.namespace == 'ndevio' and note.id in refs:
            try:
                return json.loads(note.value)
            except (TypeError, ValueError):
                return None
    return None
