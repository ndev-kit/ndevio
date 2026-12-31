"""Open the images of a bioformats2raw store as scenes.

bioformats2raw writes one folder with an OME-Zarr image per series: ``0/``,
``1/`` and so on.  Many IDR files look like this.  bioio-ome-zarr reads one
image at a time and refuses the folder, so :class:`Reader` puts the images
together again.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any
from xml.etree import ElementTree

import zarr
from bioio_base import io
from bioio_base.exceptions import UnsupportedFileFormatError
from bioio_ome_zarr import Reader as OmeZarrReader

from ._compatibility import apply_ome_zarr_compat_patches

if TYPE_CHECKING:
    from bioio_base.types import PathLike
    from ome_types import OME

logger = logging.getLogger(__name__)

LAYOUT_KEY = 'bioformats2raw.layout'


def reader_for(
    image: PathLike, fs_kwargs: dict[str, Any] | None = None
) -> type[OmeZarrReader] | None:
    """The reader for a Zarr path that bioio itself can't place, if any."""
    *folders, name = str(image).replace('\\', '/').split('/')
    if name.endswith('.zarr'):
        try:
            root = _open_root(image, fs_kwargs or {})[1]
        except Exception:  # noqa: BLE001 - not a Zarr group after all
            return None
        return Reader if LAYOUT_KEY in _ome_attrs(root) else None
    if any(folder.endswith('.zarr') for folder in folders):
        return OmeZarrReader  # one image inside a store, e.g. cells.zarr/0
    return None


class Reader(OmeZarrReader):
    """Read a bioformats2raw store, with each image as a scene.

    An image is only opened when its scene is, by bioio-ome-zarr's reader.
    """

    _ome_metadata: OME | None = None

    def __init__(
        self, image: PathLike, fs_kwargs: dict[str, Any] | None = None
    ) -> None:
        self._fs_kwargs = fs_kwargs or {}
        (self._fs, self._path), root = _open_root(image, self._fs_kwargs)
        if 'plate' in _ome_attrs(root):
            raise UnsupportedFileFormatError(
                'ndevio', self._path, 'Plates (HCS) are not supported.'
            )
        self._ome_xml = self._read_ome_xml()
        names = _image_names(self._ome_xml)
        self._image_paths = _image_paths(root, len(names))
        self._scenes = _scene_ids(names, self._image_paths)
        self._open_image()

    def _read_ome_xml(self) -> bytes | None:
        """The metadata of the original file, which is optional."""
        try:
            return self._fs.cat_file(f'{self._path}/OME/METADATA.ome.xml')
        except Exception as e:  # noqa: BLE001 - e.g. FileNotFoundError, 403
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

    def _reset_self(self) -> None:
        """Called by ``set_scene``."""
        super()._reset_self()
        self._open_image()

    def _open_image(self) -> None:
        """Become the reader of the current scene's image."""
        index = self._current_scene_index
        image = OmeZarrReader(
            f'{self._path}/{self._image_paths[index]}',
            fs_kwargs=self._fs_kwargs,
        )
        apply_ome_zarr_compat_patches(image)
        self._zarr = image._zarr
        # bioio looks up the current scene in this.
        self._multiscales_metadata = {index: image._multiscales_metadata[0]}
        self._channel_metadata = getattr(image, '_channel_metadata', [])
        self._channel_names = None


def _open_root(image: PathLike, fs_kwargs: dict[str, Any]) -> Any:
    fs, path = io.pathlike_to_fs(
        image, enforce_exists=False, fs_kwargs=fs_kwargs
    )
    path = fs.unstrip_protocol(path).rstrip('/')
    return (fs, path), zarr.open_group(fs.get_mapper(path), mode='r')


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


def _image_paths(root: zarr.Group, count: int) -> list[str]:
    """Where the images are, in the order the spec gives.

    ``series`` in the ``OME`` group lists them.  Without it they are ``0``,
    ``1``, ...  *count* is how many the original metadata names, which saves
    a request per image when the last one is really there.
    """
    try:
        series = _ome_attrs(root['OME']).get('series')
    except KeyError:
        series = None
    if series:
        return [str(path) for path in series]
    if not (count and str(count - 1) in root):
        count = 0
        while str(count) in root:
            count += 1
    if not count:
        raise UnsupportedFileFormatError(
            'ndevio', str(root.store_path), 'The store has no images.'
        )
    return [str(i) for i in range(count)]


def _scene_ids(names: list[str], paths: list[str]) -> tuple[str, ...]:
    """A distinct id per image: its name, or its path if it has none."""
    if len(names) != len(paths):
        names = [''] * len(paths)
    return tuple(
        name if name and names.count(name) == 1 else path
        for name, path in zip(names, paths, strict=True)
    )
