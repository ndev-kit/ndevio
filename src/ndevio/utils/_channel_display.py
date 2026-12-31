"""Read how a file wants its channels shown: colour, contrast, visibility.

OME-Zarr says it in the ``omero`` block, other formats at most in the OME
``Channel.color``.  Both are optional and writers often fill in a value that
nobody chose, so those are treated as missing and ndevio's defaults apply.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, TypedDict

import numpy as np

if TYPE_CHECKING:
    from ome_types import OME

_HEX_COLOR = re.compile(r'^#?([0-9a-fA-F]{6})$')
_WHITE = '#ffffff'
_BLACK = '#000000'
_RGB = ['#ff0000', '#00ff00', '#0000ff']


class ChannelDisplay(TypedDict, total=False):
    """The napari layer kwargs that a file states for one channel."""

    colormap: str
    contrast_limits: tuple[float, float]
    visible: bool


def _full_range(dtype: Any) -> tuple[float, float]:
    dtype = np.dtype(dtype)
    if dtype.kind not in 'iu':
        return (0.0, 1.0)
    info = np.iinfo(dtype)
    return (float(info.min), float(info.max))


# What writers put in ``window`` when nobody chose one: a dtype's range
# (0-255 whatever the dtype, from bioio-ome-zarr), or 0-1 for floats.
_UNCHOSEN_WINDOWS = {
    _full_range(t)
    for t in ('i1', 'i2', 'i4', 'i8', 'u1', 'u2', 'u4', 'u8', 'f4')
}


def display_from_omero(
    attrs: Mapping[str, Any] | None, dtype: Any, notes: list[str]
) -> tuple[ChannelDisplay, ...]:
    """Napari layer kwargs per channel, from an OME-Zarr group's attributes.

    Each dict holds only what the store states: ``colormap``,
    ``contrast_limits`` and ``visible``.  Empty without an ``omero`` block.
    A stored colour that is not used is explained in *notes*.
    """
    if not isinstance(attrs, Mapping):
        return ()
    # OME-Zarr 0.5 nests its metadata under 'ome'; 0.4 does not.
    ome = attrs.get('ome')
    omero = (ome if isinstance(ome, Mapping) else attrs).get('omero')
    channels = omero.get('channels') if isinstance(omero, Mapping) else None
    if not isinstance(channels, list):
        return ()

    channels = [ch if isinstance(ch, Mapping) else {} for ch in channels]
    colors = [_hex_color(ch.get('color')) for ch in channels]
    display = _with_colors(colors, notes)
    for kwargs, channel in zip(display, channels, strict=True):
        limits = _window_limits(channel.get('window'))
        # A photo keeps its full range: stretching red, green and blue
        # separately would change its colours.
        is_photo = colors == _RGB and limits == _full_range(dtype)
        if limits and (is_photo or not _is_unchosen(channel['window'])):
            kwargs['contrast_limits'] = limits
        if isinstance(channel.get('active'), bool):
            kwargs['visible'] = channel['active']
    return tuple(display)


def display_from_ome(
    ome: OME | None, scene_index: int, notes: list[str]
) -> tuple[ChannelDisplay, ...]:
    """Napari layer kwargs per channel, from the OME channel colours."""
    if ome is None or scene_index >= len(ome.images):
        return ()
    channels = ome.images[scene_index].pixels.channels
    return tuple(
        _with_colors(
            [
                '#{:02x}{:02x}{:02x}'.format(*ch.color.as_rgb_tuple()[:3])
                for ch in channels
            ],
            notes,
        )
    )


def _with_colors(
    colors: list[str | None], notes: list[str]
) -> list[ChannelDisplay]:
    """One dict per channel.  White on all of them means nobody chose.

    Neither does black on any: napari would draw it as an inverted gray, whose
    white background hides the other channels.
    """
    if all(color == _WHITE for color in colors):
        return [{} for _ in colors]
    if _BLACK in colors:
        notes.append('Channels stored as black use a default color.')
    return [
        {'colormap': color} if color and color != _BLACK else {}
        for color in colors
    ]


def _hex_color(color: Any) -> str | None:
    match = _HEX_COLOR.match(color) if isinstance(color, str) else None
    return f'#{match.group(1).lower()}' if match else None


def _window_limits(window: Any) -> tuple[float, float] | None:
    try:
        start, end = float(window['start']), float(window['end'])
    except (KeyError, TypeError, ValueError):
        return None
    if not (math.isfinite(start) and math.isfinite(end)):
        return None
    return (start, end) if start < end else None


def _is_unchosen(window: Mapping[str, Any]) -> bool:
    limits = _window_limits(window)
    return limits in _UNCHOSEN_WINDOWS and limits == (
        window.get('min'),
        window.get('max'),
    )
