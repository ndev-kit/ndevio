from __future__ import annotations

import logging
from functools import partial
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Callable

    from napari.types import PathLike

    from .nimage import nImage
    from .utils._layer_types import FullLayerDataTuple

logger = logging.getLogger(__name__)


def napari_get_reader(
    path: PathLike,
    open_first_scene_only: bool | None = None,
    open_all_scenes: bool | None = None,
) -> Callable[[PathLike], list[FullLayerDataTuple] | list[tuple[None]]]:
    """Get the appropriate reader function for a single given path.

    Parameters
    ----------
    path : PathLike
        Path to the file to be read
    open_first_scene_only : bool, optional
        Whether to ignore multi-scene files and just open the first scene,
        by default None, which uses the setting
    open_all_scenes : bool, optional
        Whether to open all scenes in a multi-scene file, by default None
        which uses the setting
        Ignored if open_first_scene_only is True


    Returns
    -------
    callable
        The reader function for the given path
    """

    from ._settings import get_ndevio_settings

    settings = get_ndevio_settings()

    open_first_scene_only = (
        open_first_scene_only
        if open_first_scene_only is not None
        else settings.reader.scene_handling == 'View First Scene Only'
    ) or False

    open_all_scenes = (
        open_all_scenes
        if open_all_scenes is not None
        else settings.reader.scene_handling == 'View All Scenes'
    ) or False

    # Return reader function; actual format validation happens in
    # napari_reader_function via nImage initialization.
    return partial(
        napari_reader_function,
        open_first_scene_only=open_first_scene_only,
        open_all_scenes=open_all_scenes,
    )


def napari_reader_function(
    path: PathLike,
    open_first_scene_only: bool = False,
    open_all_scenes: bool = False,
) -> list[FullLayerDataTuple] | list[tuple[None]]:
    """
    Read a file using bioio.

    nImage handles reader selection, relying on bioio's default plugin
    ordering (an explicit ``reader`` may be passed to ``nImage`` directly).

    Parameters
    ----------
    path : PathLike
        Path to the file to be read
    open_first_scene_only : bool, optional
        Whether to ignore multi-scene files and just open the first scene,
        by default False.
    open_all_scenes : bool, optional
        Whether to open all scenes in a multi-scene file, by default False.
        Ignored if open_first_scene_only is True.

    Returns
    -------
    list
        List containing image data, metadata, and layer type

    """
    from bioio_base.exceptions import UnsupportedFileFormatError

    from .nimage import nImage

    try:
        img = nImage(path)  # bioio picks the reader
    except UnsupportedFileFormatError:
        # Try to open plugin installer widget
        # If no viewer available, this will re-raise
        _open_plugin_installer(path)
        return _no_layers()

    logger.info('Bioio: Reading file with %d scenes', len(img.scenes))

    # open first scene only
    if len(img.scenes) == 1 or open_first_scene_only:
        layer_list = img.get_layer_data_tuples()
        _show_notes(img._notes)
        return layer_list

    # open all scenes as layers
    if open_all_scenes:
        layer_list = []
        notes: list[str] = []
        for scene in img.scenes:
            img.set_scene(scene)
            layer_list.extend(img.get_layer_data_tuples())
            notes.extend(img._notes)
        _show_notes(notes)
        return layer_list

    # else: open scene widget
    _open_scene_container(path=path, img=img)
    return _no_layers()


def _no_layers() -> list[tuple[None]]:
    """npe2's way to say that the file was read, but adds no layer."""
    return [(None,)]


def _show_notes(notes: list[str]) -> None:
    """Show each thing nImage noted about the layers once."""
    from napari.utils.notifications import show_info, show_warning

    from .utils._zarr_labels import LABELS_SKIPPED

    for note in dict.fromkeys(notes):
        if note == LABELS_SKIPPED:
            show_warning(note)
        else:
            show_info(note)


def _open_scene_container(path: PathLike, img: nImage) -> None:
    from pathlib import Path

    import napari

    from .widgets._scene_widget import DELIMITER, nImageSceneWidget

    viewer = napari.current_viewer()
    if viewer is None:
        raise RuntimeError(
            f'{path} has {len(img.scenes)} scenes, and there is no napari '
            'viewer to choose one in. Pass open_first_scene_only=True or '
            'open_all_scenes=True, or use nImage and its set_scene().'
        )
    viewer.window.add_dock_widget(
        nImageSceneWidget(viewer, path, img),
        area='right',
        name=f'{Path(path).stem}{DELIMITER}Scenes',
    )


def _open_plugin_installer(path: PathLike) -> None:
    """Open the plugin installer widget for an unsupported file.

    If no napari viewer is available, re-raises the UnsupportedFileFormatError
    with installation suggestions so programmatic users get a helpful message.

    Parameters
    ----------
    path : PathLike
        Path to the file that couldn't be read

    Raises
    ------
    UnsupportedFileFormatError
        If no napari viewer is available (programmatic usage)
    """
    import napari
    from bioio_base.exceptions import UnsupportedFileFormatError

    from .bioio_plugins._manager import ReaderPluginManager
    from .widgets._plugin_install_widget import PluginInstallerWidget

    # Get viewer, handle case where no viewer available
    viewer = napari.current_viewer()

    # If no viewer, re-raise with helpful message for programmatic users
    if viewer is None:
        logger.debug(
            'No napari viewer available, raising exception with suggestions'
        )
        manager = ReaderPluginManager(path)
        raise UnsupportedFileFormatError(
            reader_name='ndevio',
            path=str(path),
            msg_extra=manager.get_installation_message(),
        )

    # Create plugin manager for this file
    manager = ReaderPluginManager(path)

    widget = PluginInstallerWidget(plugin_manager=manager)
    viewer.window.add_dock_widget(
        widget,
        area='right',
        name='Install BioIO Plugin',
    )
