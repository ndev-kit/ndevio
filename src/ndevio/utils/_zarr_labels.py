"""Read the label images stored inside an OME-Zarr image.

The OME-Zarr spec keeps segmentations in a ``labels/`` group next to the
image's resolution levels.  bioio doesn't read that group, so it is done here
from the zarr group bioio has already opened.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import dask.array as da
    import zarr

logger = logging.getLogger(__name__)


@dataclass
class LabelImage:
    """One label image, ready to become a napari Labels layer."""

    name: str
    levels: list[da.Array]  # full resolution first
    axis_labels: tuple[str, ...]
    scale: tuple[float, ...]
    units: tuple[str | None, ...]
    colors: dict[int, tuple[float, ...]]  # label value to RGBA, 0 to 1

    @property
    def is_one_color(self) -> bool:
        """Whether several labels have a colour, and it is always the same."""
        colors = [c for value, c in self.colors.items() if value != 0]
        return len(colors) > 1 and len(set(colors)) == 1


def read_labels(
    root: zarr.Group, image_dims: Sequence[str]
) -> list[LabelImage]:
    """Open every label image that the ``labels/`` group lists.

    Nothing is loaded until the levels are computed.  A label that can't be
    opened is logged and skipped, so that the image still opens.

    Parameters
    ----------
    root : zarr.Group
        The image's group.
    image_dims : sequence of str
        The squeezed dims of the image.  Size-1 axes of a label that the
        image doesn't have are dropped, so that both line up in napari.

    """
    try:
        group = root['labels']
    except KeyError:
        return []
    except Exception as e:  # noqa: BLE001 - e.g. a bucket that answers 403
        logger.warning('Could not look for labels: %s', e)
        return []

    names = _ome_attrs(group).get('labels')
    if not isinstance(names, list):
        return []

    labels = []
    for name in names:
        try:
            labels.append(_read_label(group[name], str(name), image_dims))
        except Exception as e:  # noqa: BLE001 - other people's files
            logger.warning('Skipping label image %r: %s', name, e)
    return labels


def _read_label(
    group: zarr.Group, name: str, image_dims: Sequence[str]
) -> LabelImage:
    import dask.array as da

    attrs = _ome_attrs(group)
    multiscale = attrs['multiscales'][0]
    datasets = multiscale['datasets']
    arrays = [group[dataset['path']] for dataset in datasets]
    if arrays[0].dtype.kind not in 'iub':
        raise TypeError(f'labels must be integers, not {arrays[0].dtype}')

    # OME-Zarr 0.3 has plain strings as axes, later versions have dicts.
    axes = [
        axis if isinstance(axis, Mapping) else {'name': axis}
        for axis in multiscale['axes']
    ]
    dims = [axis['name'].upper() for axis in axes]
    # The scale of the whole multiscale applies on top of the level's own.
    scale = [
        level * whole
        for level, whole in zip(
            _scale(datasets[0], len(dims)),
            _scale(multiscale, len(dims)),
            strict=True,
        )
    ]
    keep = [
        i
        for i, (dim, size) in enumerate(
            zip(dims, arrays[0].shape, strict=True)
        )
        if size > 1 or (dim in image_dims and dim != 'C')
    ]
    index = tuple(slice(None) if i in keep else 0 for i in range(len(dims)))

    return LabelImage(
        name=name,
        levels=[da.from_array(a, chunks=a.chunks)[index] for a in arrays],
        axis_labels=tuple(dims[i] for i in keep),
        scale=tuple(scale[i] for i in keep),
        units=tuple(axes[i].get('unit') for i in keep),
        colors=_colors(attrs.get('image-label')),
    )


def _ome_attrs(group: zarr.Group) -> Mapping[str, Any]:
    """OME-Zarr 0.5 nests its metadata under 'ome'; 0.4 does not."""
    attrs = group.attrs.asdict()
    ome = attrs.get('ome')
    return ome if isinstance(ome, Mapping) else attrs


def _scale(node: Mapping[str, Any], ndim: int) -> list[float]:
    for transform in node.get('coordinateTransformations') or []:
        if transform.get('type') == 'scale':
            return [float(s) for s in transform['scale']]
    return [1.0] * ndim


def _colors(image_label: Any) -> dict[int, tuple[float, ...]]:
    colors = {}
    if isinstance(image_label, Mapping):
        for entry in image_label.get('colors') or []:
            try:
                r, g, b, a = (c / 255 for c in entry['rgba'])
                colors[int(entry['label-value'])] = (r, g, b, a)
            except (KeyError, TypeError, ValueError):
                continue  # 'rgba' is optional
    return colors
