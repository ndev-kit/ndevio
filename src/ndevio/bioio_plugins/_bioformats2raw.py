"""Open the images of a bioformats2raw store as scenes.

bioformats2raw writes one folder with an OME-Zarr image per series: ``0/``,
``1/`` and so on.  Many IDR files look like this.  bioio-ome-zarr reads one
image at a time and refuses the folder, so :class:`Reader` puts the images
together again.

https://ngff.openmicroscopy.org/0.5/#bf2raw
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree

import zarr
from bioio_base import io
from bioio_ome_zarr import Reader as OmeZarrReader

from ._compatibility import apply_ome_zarr_compat_patches

if TYPE_CHECKING:
    from bioio_base.types import PathLike
    from fsspec import AbstractFileSystem
    from ome_types import OME

logger = logging.getLogger(__name__)

LAYOUT_KEY = 'bioformats2raw.layout'


def reader_for(
    image: PathLike, fs_kwargs: dict[str, Any]
) -> type[OmeZarrReader] | None:
    """The reader for a Zarr group that bioio itself can't place, if any.

    That is a bioformats2raw store, or one image inside a store
    (``cells.zarr/0``), which has no extension for bioio to go by.
    """
    folders = Path(image).parts
    if not any(name.lower().endswith('.zarr') for name in folders):
        return None
    try:
        root = _open_root(image, fs_kwargs)[2]
    except FileNotFoundError:
        raise FileNotFoundError(f'No OME-Zarr image at {image}.') from None
    except Exception as e:  # noqa: BLE001 - e.g. a server that says 403
        if str(image).startswith('s3://') and 'anon' not in fs_kwargs:
            # A public bucket, and no credentials.  bioio retries like this.
            return reader_for(image, {**fs_kwargs, 'anon': True})
        logger.debug('Could not open %s: %s', image, e)
        return None
    return Reader if LAYOUT_KEY in _ome_attrs(root) else OmeZarrReader


def no_images_message(image: PathLike, metadata: Any) -> str:
    """Why a store that bioio opened has nothing to show."""
    attrs = getattr(metadata, 'attributes', {})
    if 'plate' in attrs.get('ome', attrs):
        return (
            f'Plates (HCS) are not supported: {image}. Open one of its '
            'images by its path instead, like plate.zarr/A/1/0.'
        )
    return f'No images found in {image}.'


class Reader(OmeZarrReader):
    """Read a bioformats2raw store, with each image as a scene.

    An image is only opened when its scene is, by bioio-ome-zarr's reader.
    A plate has no scenes.
    """

    _ome_metadata: OME | None = None

    def __init__(
        self, image: PathLike, fs_kwargs: dict[str, Any] | None = None
    ) -> None:
        self._fs_kwargs = fs_kwargs or {}
        self._fs, self._path, self._zarr = _open_root(image, self._fs_kwargs)
        self._ome_xml = self._read_ome_xml()
        names = _image_names(self._ome_xml)
        self._image_paths = _image_paths(self._zarr, len(names))
        if len(names) != len(self._image_paths):
            # There is no telling which image is which.
            self._ome_xml = None
            names = [''] * len(self._image_paths)
        self._scenes = _scene_ids(names, self._image_paths)
        if self._scenes:
            self._open_image()

    def _read_ome_xml(self) -> bytes | None:
        """The metadata of the original file, which is optional."""
        try:
            return self._fs.cat_file(f'{self._path}/OME/METADATA.ome.xml')
        except Exception as e:  # noqa: BLE001 - e.g. missing, or a 403
            logger.debug('No OME metadata in %s: %s', self._path, e)
            return None

    @property
    def ome_metadata(self) -> OME:
        """The metadata of the original file.

        bioio-ome-zarr would open every image to put this together.
        """
        if self._ome_xml is None:
            raise NotImplementedError('This store has no OME metadata.')
        if self._ome_metadata is None:
            from ome_types import from_xml

            self._ome_metadata = from_xml(self._ome_xml)
        return self._ome_metadata

    def set_scene(self, scene_id: str | int) -> None:
        """Switch to another image, or stay on this one if that fails."""
        previous = self._current_scene_index
        super().set_scene(scene_id)
        if self._current_scene_index == previous:
            return
        try:
            self._open_image()
        except Exception:
            self._current_scene_index = previous
            raise

    def _open_image(self) -> None:
        """Become the reader of the current scene's image."""
        index = self._current_scene_index
        path = f'{self._path}/{self._image_paths[index]}'
        image = OmeZarrReader(path, fs_kwargs=self._fs_kwargs)
        if not image.scenes:
            raise ValueError(no_images_message(path, image.metadata))
        apply_ome_zarr_compat_patches(image)
        self._zarr = image._zarr
        # bioio looks up the current scene in this.
        self._multiscales_metadata = {index: image._multiscales_metadata[0]}
        self._channel_names = None
        self._current_resolution_level = 0


def _open_root(
    image: PathLike, fs_kwargs: dict[str, Any]
) -> tuple[AbstractFileSystem, str, zarr.Group]:
    fs, path = io.pathlike_to_fs(image, fs_kwargs=fs_kwargs)
    path = fs.unstrip_protocol(path)
    return fs, path, zarr.open_group(fs.get_mapper(path), mode='r')


def _ome_attrs(group: zarr.Group) -> Mapping[str, Any]:
    """OME-Zarr 0.5 nests its metadata under 'ome'; 0.4 does not."""
    attrs = group.attrs.asdict()
    ome = attrs.get('ome')
    return ome if isinstance(ome, Mapping) else attrs


def _image_names(ome_xml: bytes | None) -> list[str]:
    try:
        root = ElementTree.fromstring(ome_xml or b'')
    except ElementTree.ParseError:
        return []
    return [image.get('Name') or '' for image in root.iterfind('{*}Image')]


def _image_paths(root: zarr.Group, expected: int) -> list[str]:
    """Where the images are, in the order the spec gives.

    ``series`` in the ``OME`` group lists them.  Without it they are ``0``,
    ``1``, ...  *expected* is how many the original metadata names: if that is
    right, it saves looking for each image over a slow connection.
    """
    if 'plate' in _ome_attrs(root):
        return []
    try:
        series = _ome_attrs(root['OME']).get('series')
    except KeyError:
        series = None
    if series:
        return [str(path) for path in series]
    count = expected
    if str(count - 1) not in root or str(count) in root:
        count = 0
        while str(count) in root:
            count += 1
    return [str(i) for i in range(count)]


def _scene_ids(names: list[str], paths: list[str]) -> tuple[str, ...]:
    """A distinct id per image: its name if nothing else has it, or its path."""
    return tuple(
        name if name and (names + paths).count(name) == 1 else path
        for name, path in zip(names, paths, strict=True)
    )
