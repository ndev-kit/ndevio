"""Stores written by bioformats2raw: one folder with an image per scene."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import zarr
from bioio_base.exceptions import UnsupportedFileFormatError

from ndevio import nImage
from ndevio._napari_reader import napari_get_reader
from ndevio.bioio_plugins import _bioformats2raw

if TYPE_CHECKING:
    from fsspec import AbstractFileSystem
    from napari import Viewer

COLORS = ['FF0000', '00FF00', '0000FF']
IDR_URL = (
    'https://livingobjects.ebi.ac.uk/idr/zarr/v0.5/idr0026/'
    '3.66.9-6.141020_15-41-29.00.ome.zarr'
)


def _pixels(i: int) -> np.ndarray:
    """What image *i* holds.  Every image has its own shape and values."""
    shape = (1, 1, 1, 16 + i, 24 - i)
    return np.arange(np.prod(shape), dtype='uint16').reshape(shape) + 1000 * i


def _set_attrs(group: zarr.Group, version: str, attrs: dict[str, Any]) -> None:
    group.attrs.update({'ome': attrs} if version == '0.5' else attrs)


def _write_image(root: zarr.Group, i: int, version: str, omero: bool) -> None:
    group = root.create_group(str(i))
    datasets: list[dict[str, Any]] = []
    for level in range(2):
        data = _pixels(i)[..., :: 2**level, :: 2**level]
        group.create_array(str(level), data=data)
        scale = [1.0, 1.0, 1.0, 0.5 * 2**level, 0.5 * 2**level]
        datasets.append({'path': str(level)})
        if version >= '0.4':
            datasets[-1]['coordinateTransformations'] = [
                {'type': 'scale', 'scale': scale}
            ]
    multiscale: dict[str, Any] = {'version': version, 'datasets': datasets}
    if version == '0.3':  # axes are plain strings
        multiscale['axes'] = list('tczyx')
    elif version >= '0.4':
        types = ['time', 'channel', 'space', 'space', 'space']
        multiscale['axes'] = [
            {'name': name, 'type': kind}
            for name, kind in zip('tczyx', types, strict=True)
        ]
    attrs: dict[str, Any] = {'multiscales': [multiscale]}
    if omero:
        attrs['omero'] = {'channels': [{'label': 'a', 'color': COLORS[i]}]}
    _set_attrs(group, version, attrs)


def _ome_xml(names: list[str]) -> str:
    """The original file's metadata.  Channel colours are RGBA integers."""
    images = ''.join(
        f'<Image ID="Image:{i}" Name="{name}">'
        f'<Pixels ID="Pixels:{i}" DimensionOrder="XYZCT" Type="uint16" '
        f'SizeX="{24 - i}" SizeY="{16 + i}" SizeZ="1" SizeC="1" SizeT="1">'
        f'<Channel ID="Channel:{i}:0" SamplesPerPixel="1" '
        f'Color="{np.int32(np.uint32(int(COLORS[i] + "FF", 16)))}"/>'
        '<MetadataOnly/></Pixels></Image>'
        for i, name in enumerate(names)
    )
    return (
        '<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">'
        f'{images}</OME>'
    )


@pytest.fixture
def make_store(tmp_path: Path) -> Callable[..., str]:
    """Write a store with *images* images and the metadata asked for."""

    def _make(
        images: int = 3,
        version: str = '0.4',
        series: list[str] | None = None,
        ome_xml: str | None = None,
        omero: bool = True,
        **attrs: Any,
    ) -> str:
        path = tmp_path / 'cells.zarr'
        root = zarr.open_group(
            path, mode='w', zarr_format=3 if version == '0.5' else 2
        )
        _set_attrs(root, version, {'bioformats2raw.layout': 3, **attrs})
        for i in range(images):
            _write_image(root, i, version, omero)
        if series:
            _set_attrs(root.create_group('OME'), version, {'series': series})
        if ome_xml:
            (path / 'OME').mkdir(exist_ok=True)
            (path / 'OME' / 'METADATA.ome.xml').write_text(ome_xml)
        return str(path)

    return _make


def _assert_shows(img: nImage, i: int, color: str | None = None) -> None:
    """The current scene is image *i*, at both resolution levels."""
    ((data, kwargs, _),) = img.get_layer_data_tuples()
    pixels = _pixels(i)[0, 0, 0]
    np.testing.assert_array_equal(data[0], pixels)
    np.testing.assert_array_equal(data[1], pixels[::2, ::2])
    if color:
        assert kwargs['colormap'] == f'#{color.lower()}'


@pytest.mark.parametrize('version', ['0.2', '0.3', '0.4', '0.5'])
def test_switching_scenes(
    make_store: Callable[..., str], version: str
) -> None:
    img = nImage(make_store(version=version))

    assert img.scenes == ('0', '1', '2')
    for i in (0, 1, 2, 0, 2):
        img.set_scene(i)
        _assert_shows(img, i, COLORS[i])
        assert img.layer_attrs.scale == (
            (0.5, 0.5) if version >= '0.4' else (1, 1)
        )


def test_only_the_shown_image_is_opened(
    make_store: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A store can hold hundreds of images, on a slow server."""
    opened = []

    class Spy(_bioformats2raw.OmeZarrReader):
        def __init__(self, image: str, **kwargs: Any) -> None:
            opened.append(image[-1])
            super().__init__(image, **kwargs)

    monkeypatch.setattr(_bioformats2raw, 'OmeZarrReader', Spy)
    img = nImage(make_store(ome_xml=_ome_xml(['a', 'b', 'c'])))
    img.get_layer_data_tuples()
    assert opened == ['0']

    img.set_scene('c')
    img.get_layer_data_tuples()
    assert opened == ['0', '2']


@pytest.mark.parametrize('version', ['0.4', '0.5'])
def test_series_gives_the_order(
    make_store: Callable[..., str], version: str
) -> None:
    """The names in the OME metadata are in the order of ``series``."""
    path = make_store(
        version=version,
        series=['2', '0', '1'],
        ome_xml=_ome_xml(['two', 'zero', 'one']),
    )
    img = nImage(path)

    assert img.scenes == ('two', 'zero', 'one')
    for scene, i in (('two', 2), ('one', 1), ('zero', 0)):
        img.set_scene(scene)
        _assert_shows(img, i)


@pytest.mark.parametrize(
    ('ome_xml', 'scenes'),
    [
        (_ome_xml(['a', 'b', 'c']), ('a', 'b', 'c')),
        (_ome_xml(['a', 'b', 'b']), ('a', '1', '2')),
        (_ome_xml(['macro', '', '']), ('macro', '1', '2')),
        (_ome_xml(['1', '', '']), ('0', '1', '2')),
        # These can't be matched to the images.
        (_ome_xml(['a']), ('0', '1', '2')),
        ('<OME', ('0', '1', '2')),
    ],
)
def test_scene_ids_are_distinct(
    make_store: Callable[..., str], ome_xml: str, scenes: tuple[str, ...]
) -> None:
    img = nImage(make_store(ome_xml=ome_xml))

    assert img.scenes == scenes
    for i, scene in enumerate(scenes):
        img.set_scene(scene)
        assert img.current_scene_index == i
        _assert_shows(img, i)


def test_colors_of_the_original_file(make_store: Callable[..., str]) -> None:
    """They are used if the images don't state their own."""
    path = make_store(ome_xml=_ome_xml(['a', 'b', 'c']), omero=False)
    img = nImage(path)

    for i in (2, 0, 1):
        img.set_scene(i)
        _assert_shows(img, i, COLORS[i])


def test_invalid_ome_metadata(make_store: Callable[..., str]) -> None:
    """The names are still readable, and the images open without the rest."""
    path = make_store(
        ome_xml=_ome_xml(['a', 'b', 'c']).replace('XYZCT', 'nonsense')
    )
    img = nImage(path)

    assert img.scenes == ('a', 'b', 'c')
    _assert_shows(img, 0, COLORS[0])
    assert 'ome_metadata' not in img.layer_attrs.metadata


def test_broken_image_leaves_the_scene_as_it_was(
    make_store: Callable[..., str],
) -> None:
    img = nImage(make_store(images=2, series=['0', 'missing', '1']))

    for _ in range(2):  # it isn't taken for the current scene afterwards
        with pytest.raises(UnsupportedFileFormatError, match='missing'):
            img.set_scene(1)
        assert img.current_scene == '0'
        _assert_shows(img, 0)

    img.set_scene(2)
    _assert_shows(img, 1)


def test_over_http(
    make_store: Callable[..., str], serve_directory: Callable[[Path], str]
) -> None:
    path = Path(make_store(ome_xml=_ome_xml(['a', 'b', 'c'])))
    url = f'{serve_directory(path.parent)}/{path.name}'

    img = nImage(f'{url}/')
    assert img.scenes == ('a', 'b', 'c')
    img.set_scene(1)
    _assert_shows(img, 1)
    assert img.path_stem == 'cells'

    _assert_shows(nImage(f'{url}/2'), 2)


def test_one_image_by_its_path(make_store: Callable[..., str]) -> None:
    """No ``reader=`` needed, though the path has no extension."""
    path = make_store()

    _assert_shows(nImage(f'{path}/1'), 1, COLORS[1])
    with pytest.raises(FileNotFoundError, match='No OME-Zarr image at .*/9'):
        nImage(f'{path}/9')


def test_public_bucket_without_credentials(
    make_store: Callable[..., str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """S3 refuses the first request, as bioio's own readers know."""
    local = _bioformats2raw._open_root(make_store(), {})

    def _open_root(
        image: str, fs_kwargs: dict[str, Any]
    ) -> tuple[AbstractFileSystem, str, zarr.Group]:
        if not fs_kwargs.get('anon'):
            raise PermissionError('Unable to locate credentials')
        return local

    monkeypatch.setattr(_bioformats2raw, '_open_root', _open_root)
    reader = _bioformats2raw.reader_for('s3://bucket/cells.zarr', {})
    assert reader is _bioformats2raw.Reader


@pytest.mark.parametrize('version', ['0.4', '0.5'])
@pytest.mark.parametrize(
    ('attrs', 'message'),
    [
        ({'plate': {}}, r'^Plates \(HCS\) are not supported: .*cells.zarr'),
        ({}, r'^No images found in .*cells.zarr'),
    ],
)
def test_nothing_to_open(
    make_store: Callable[..., str],
    make_napari_viewer: Callable[..., Viewer],
    version: str,
    attrs: dict[str, Any],
    message: str,
) -> None:
    """No reader would help, so napari doesn't offer to install one."""
    path = make_store(images=0, version=version, **attrs)
    with pytest.raises(ValueError, match=message):
        nImage(path)

    viewer = make_napari_viewer()
    with pytest.raises(ValueError, match=message):
        viewer.open(path, plugin='ndevio')
    assert not viewer.window._dock_widgets


def test_plate_without_the_layout_key(tmp_path: Path) -> None:
    """bioio opens these, and then fails on the first use."""
    path = tmp_path / 'plate.zarr'
    root = zarr.open_group(path, mode='w', zarr_format=3)
    root.attrs['ome'] = {'plate': {}}
    _write_image(root.create_group('A/1'), 0, '0.5', omero=True)

    with pytest.raises(ValueError, match='Plates'):
        nImage(path)
    _assert_shows(nImage(path / 'A' / '1' / '0'), 0)  # as the error suggests


def test_view_all_scenes(make_store: Callable[..., str]) -> None:
    path = make_store()
    layers: list[Any] = napari_get_reader(path, open_all_scenes=True)(path)

    assert len(layers) == 3
    for i, (data, _, _) in enumerate(layers):
        np.testing.assert_array_equal(data[0], _pixels(i)[0, 0, 0])


def test_napari_shows_the_scene_widget(
    make_store: Callable[..., str], make_napari_viewer: Callable[..., Viewer]
) -> None:
    viewer = make_napari_viewer()
    viewer.open(make_store(), plugin='ndevio')

    assert not viewer.layers
    widget: Any = viewer.window._dock_widgets['cells :: Scenes'].widget()
    select = widget._magic_widget._scene_list_widget
    assert select.choices[1:] == ('0 :: 0', '1 :: 1', '2 :: 2')
    select.value = ['1 :: 1']
    np.testing.assert_array_equal(
        viewer.layers[0].data[0], _pixels(1)[0, 0, 0]
    )


def test_napari_opens_a_single_image_directly(
    make_store: Callable[..., str], make_napari_viewer: Callable[..., Viewer]
) -> None:
    viewer = make_napari_viewer()
    viewer.open(make_store(images=1), plugin='ndevio')

    assert not viewer.window._dock_widgets
    np.testing.assert_array_equal(
        viewer.layers[0].data[0], _pixels(0)[0, 0, 0]
    )


@pytest.mark.network
def test_idr_store() -> None:
    img = nImage(IDR_URL)

    assert len(img.scenes) == 1
    assert img.shape == (47, 3, 21, 507, 507)
    assert img.layer_data[0][0, 0, 0].compute().any()
