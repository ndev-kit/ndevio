"""Access to ndevio's plugin settings.

ndevio's user-configurable behavior is declared in ``napari.yaml`` under
``contributions.configurations`` (two categories: ``reader`` and ``export``)
and surfaces in napari's **Preferences** dialog.  At runtime the values are
read through ``napari.settings.get_plugin_settings('ndevio')``.

On napari versions too old to expose plugin settings (i.e. it predates the
``get_plugin_settings`` API, released in 0.9.0), :func:`get_ndevio_settings`
falls back to the defaults declared in ``napari.yaml`` so ndevio keeps working
everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, cast

_PLUGIN_NAME = 'ndevio'

SceneHandling = Literal[
    'Open Scene Widget', 'View All Scenes', 'View First Scene Only'
]


# These mirror the ``contributions.configurations`` block in ``napari.yaml``:
# only the values that ndevio's code reads.
@dataclass(frozen=True)
class ReaderSettings:
    suggest_reader_plugins: bool = True
    scene_handling: SceneHandling = 'Open Scene Widget'
    clear_layers_on_new_scene: bool = False
    max_in_mem_gb: float = 8.0


@dataclass(frozen=True)
class ExportSettings:
    canvas_scale: float = 1.0
    override_canvas_size: bool = False
    canvas_width: int = 1024
    canvas_height: int = 1024


@dataclass(frozen=True)
class NdevioSettings:
    reader: ReaderSettings = field(default_factory=ReaderSettings)
    export: ExportSettings = field(default_factory=ExportSettings)


# Used when napari is too old to expose plugin settings; they are not
# user-configurable in that case.
_DEFAULTS = NdevioSettings()


def get_ndevio_settings() -> NdevioSettings:
    """Return ndevio's plugin settings, falling back to manifest defaults.

    Returns the napari-managed plugin preferences for ``ndevio`` when
    available; otherwise the manifest defaults
    (used when napari is too old for ``get_plugin_settings``).  Both expose
    the same ``.reader`` and ``.export`` attributes.
    """
    try:
        from napari.settings import get_plugin_settings

        # A cast, because napari builds the fields from napari.yaml when it
        # runs, so its type has none.  test_settings.py checks that they match.
        return cast(NdevioSettings, get_plugin_settings(_PLUGIN_NAME))
    except ImportError:  # pragma: no cover - napari < 0.9.0
        return _DEFAULTS
