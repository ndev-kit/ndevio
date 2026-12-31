"""Names and dimensions of an image, for ``nImage`` and ``helpers``."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from bioio import BioImage


def channel_names(img: BioImage) -> list[str]:
    """Return the channel names, or red, green and blue for an RGB image."""
    if 'S' in img.dims.order:
        return ['red', 'green', 'blue']
    # Ensure we have plain Python strings, not numpy string types
    # pyrefly: ignore[unnecessary-type-conversion]
    return [str(c) for c in img.channel_names]


def squeezed_dim_order(
    img: BioImage, skip_dims: tuple[str, ...] | list[str] | str
) -> str:
    """Return the dimensions longer than 1, without ``skip_dims``."""
    if isinstance(skip_dims, str):
        skip_dims = (skip_dims,)
    return ''.join(
        {k: v for k, v in img.dims.items() if v > 1 and k not in skip_dims}
    )


def id_string(img: BioImage, identifier: str) -> str:
    """Return ``'{identifier}__{scene_idx}__{scene_name}'``."""
    scene_idx = img.current_scene_index
    # Use ome_metadata.name because this gets saved with OmeTiffWriter
    try:
        if img.ome_metadata.images[scene_idx].name is None:
            scene = img.current_scene
        else:
            scene = img.ome_metadata.images[scene_idx].name
    except NotImplementedError:
        scene = img.current_scene  # not useful with OmeTiffReader, atm
    return f'{identifier}__{scene_idx}__{scene}'
