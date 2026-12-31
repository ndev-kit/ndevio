"""Read the label images stored inside an OME-Zarr image.

The OME-Zarr spec keeps segmentations in a ``labels/`` group next to the
image's resolution levels.  bioio doesn't read that group, so it is done here
from the zarr group bioio has already opened.
"""

from __future__ import annotations

import logging
from collections.abc import Container, Hashable, Mapping
from dataclasses import dataclass
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, NamedTuple

from ..bioio_plugins._compatibility import multiscale_as_v05
from ._zarr_groups import ome_attrs, subarray, subgroup

if TYPE_CHECKING:
    import dask.array as da
    import zarr

logger = logging.getLogger(__name__)

# Shown as a warning, because part of the file is missing from the viewer.
LABELS_SKIPPED = 'Some labels could not be opened (see the log).'

# The highest label value that napari can give its own colour without numba.
_MAX_WITHOUT_NUMBA = 2**16


@dataclass
class LabelImage:
    """One label image, ready to become a napari Labels layer."""

    name: str
    levels: list[da.Array]  # full resolution first
    axis_labels: tuple[str, ...]
    scale: tuple[float, ...]
    units: tuple[str | None, ...]
    colors: dict[int, tuple[float, ...]]  # label value to RGBA, 0 to 1

    def colormap(
        self, notes: list[str]
    ) -> dict[int | None, tuple[float, ...]] | None:
        """The stored colours as a napari colormap, or None for napari's own.

        Stored colours that are not used are explained in *notes*.
        """
        if not self.colors:
            return None
        if len(self.colors) > 1 and len(set(self.colors.values())) == 1:
            # Labels that touch couldn't be told apart.
            notes.append("Labels stored in one color use napari's colors.")
            return None
        if max(self.colors) > _MAX_WITHOUT_NUMBA and not find_spec('numba'):
            notes.append('Install numba to see the stored label colors.')
            return None
        return {
            None: (0.5, 0.5, 0.5, 1.0),  # labels without a colour
            0: (0.0, 0.0, 0.0, 0.0),
            **self.colors,
        }


class Multiscale(NamedTuple):
    """The levels of an image or label image, and what level 0's axes mean."""

    levels: list[zarr.Array[Any]]  # full resolution first
    dims: list[str]
    scale: list[float]
    units: list[str | None]


def read_labels(
    root: zarr.Group, image_dims: Container[Hashable], notes: list[str]
) -> list[LabelImage]:
    """Open every label image that the ``labels/`` group lists.

    Nothing is loaded until the levels are computed.  A label that can't be
    opened is skipped, so that the image still opens.

    Parameters
    ----------
    root : zarr.Group
        The image's group.
    image_dims : container of str
        The squeezed dims of the image.  Size-1 axes of a label that the
        image doesn't have are dropped, so that both line up in napari.
    notes : list of str
        Gets ``LABELS_SKIPPED`` for each label that is skipped; the log
        says which one, and why.

    """
    try:
        group = subgroup(root, 'labels')
    except KeyError:
        return []
    except Exception as e:  # noqa: BLE001 - e.g. a bucket that answers 403
        logger.warning('Could not look for labels: %s', e)
        return []

    names = ome_attrs(group).get('labels')
    if not isinstance(names, list):
        return []

    labels = []
    for name in names:
        try:
            labels.append(
                read_label(subgroup(group, name), str(name), image_dims)
            )
        except Exception as e:  # noqa: BLE001 - other people's files
            logger.warning('Skipping label image %r: %s', name, e)
            notes.append(LABELS_SKIPPED)
    return labels


def read_label(
    group: zarr.Group, name: str, image_dims: Container[Hashable]
) -> LabelImage:
    """Open one label image.  See :func:`read_labels` for the arguments."""
    import dask.array as da

    arrays, dims, scale, units = open_multiscale(group)
    if arrays[0].dtype.kind not in 'iub':
        raise TypeError(f'labels must be integers, not {arrays[0].dtype}')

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
        units=tuple(units[i] for i in keep),
        colors=_colors(ome_attrs(group).get('image-label')),
    )


def open_multiscale(group: zarr.Group) -> Multiscale:
    """The levels, dims, level-0 scale and units of an image or label image."""
    multiscale = multiscale_as_v05(ome_attrs(group)['multiscales'][0])
    datasets = multiscale['datasets']
    arrays = [subarray(group, dataset['path']) for dataset in datasets]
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
    return Multiscale(arrays, dims, scale, [axis.get('unit') for axis in axes])


def _scale(node: Mapping[str, Any], ndim: int) -> list[float]:
    for transform in node.get('coordinateTransformations') or []:
        if transform.get('type') == 'scale':
            return [float(s) for s in transform['scale']]
    return [1.0] * ndim


def _colors(image_label: Any) -> dict[int, tuple[float, ...]]:
    colors: dict[int, tuple[float, ...]] = {}
    if isinstance(image_label, Mapping):
        for entry in image_label.get('colors') or []:
            try:
                r, g, b, a = (c / 255 for c in entry['rgba'])
                value = int(entry['label-value'])
            except (KeyError, TypeError, ValueError):
                continue  # 'rgba' is optional
            # An opaque background would hide the image under the labels.
            if value != 0 and all(0 <= c <= 1 for c in (r, g, b, a)):
                colors[value] = (r, g, b, a)
    return colors
