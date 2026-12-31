"""Look inside Zarr groups whose layout other software chose."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import zarr


def ome_attrs(node: zarr.Group | zarr.Array[Any]) -> Mapping[str, Any]:
    """OME-Zarr 0.5 nests its metadata under 'ome'; 0.4 does not."""
    attrs: dict[str, Any] = node.attrs.asdict()
    ome = attrs.get('ome')
    return ome if isinstance(ome, Mapping) else attrs


def subgroup(group: zarr.Group, name: str) -> zarr.Group:
    """The group called *name*.

    ``KeyError`` if there is none, ``TypeError`` if it is an array.
    """
    import zarr

    node = group[name]
    if not isinstance(node, zarr.Group):
        raise TypeError(f'{name!r} is an array, not a group.')
    return node


def subarray(group: zarr.Group, name: str) -> zarr.Array[Any]:
    """The array called *name*.

    ``KeyError`` if there is none, ``TypeError`` if it is a group.
    """
    import zarr

    node = group[name]
    if not isinstance(node, zarr.Array):
        raise TypeError(f'{name!r} is a group, not an array.')
    return node
