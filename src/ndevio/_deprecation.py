"""Deprecation warnings that say when something may be removed."""

from __future__ import annotations

import warnings


def warn_deprecated(
    name: str, replacement: str = '', *, since: str, window: str
) -> None:
    """Warn that something public will be removed.

    Call it from the deprecated function itself: the warning points at
    whoever called that function.

    Parameters
    ----------
    name : str
        The deprecated name, such as ``'nImage.layer_scale'``.
    replacement : str
        What to use instead, if there is something.
    since : str
        The ndevio version that deprecated it.
    window : str
        The first quarter in which it may be removed, such as ``'2027-Q2'``.
        Search for it to find everything that is due.

    """
    instead = (
        f'Please use {replacement} instead.'
        if replacement
        else 'There is no direct replacement.'
    )
    warnings.warn(
        f'{name} is deprecated since ndevio {since}. '
        f'It may be removed as early as {window}. {instead}',
        FutureWarning,  # users see it, unlike a DeprecationWarning
        stacklevel=3,
    )
