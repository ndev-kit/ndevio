"""Read which channels ndevio's writers saved as labels.

OME can't say whether a channel is an image or labels, and a guess from its
name can be wrong, so the writers add it: an ``ndevio`` attribute in OME-Zarr,
an ``ndevio`` annotation in OME-TIFF.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ome_types import OME


def recorded_layer_types(
    raw_metadata: Any, scene_index: int, n_channels: int
) -> list[str]:
    """``'image'`` or ``'labels'`` per channel, or empty if not recorded.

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
        return []
    return types


def _annotation(ome: OME, scene_index: int) -> Any:
    """What ndevio's annotation of this image says, if it has one."""
    refs = {ref.id for ref in ome.images[scene_index].annotation_refs}
    for note in ome.structured_annotations:
        if note.namespace == 'ndevio' and note.id in refs:
            try:
                return json.loads(note.value)
            except (TypeError, ValueError):
                return None
    return None
