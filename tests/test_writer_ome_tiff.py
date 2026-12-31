"""Writing napari layers to OME-TIFF, and reading them back as the same layers."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import numpy as np
import pytest
import tifffile
from napari.layers import Image, Labels
from ome_types import from_xml, validate_xml

from ndevio import nImage, write_layers_to_ome_tiff
from ndevio.writers._layers import SaveNormalizationError

if TYPE_CHECKING:
    from napari import Viewer
    from npe2._pytest_plugin import TestPluginManager

    from ndevio.writers._layers import FullLayerDataTuple

UM = 'micrometer'
IMAGE = np.random.default_rng(0).integers(0, 4000, (4, 32, 32), dtype='u2')


def _image(data: np.ndarray, name: str, **attrs: Any) -> FullLayerDataTuple:
    base = {
        'name': name,
        'scale': (2.0, 0.5, 0.25)[-data.ndim :],
        'axis_labels': ('Z', 'Y', 'X')[-data.ndim :],
        'units': (UM, UM, UM)[-data.ndim :],
    }
    return (data, {**base, **attrs}, 'image')


def _labels(
    highest: int, name: str, dtype: str = 'int64', **attrs: Any
) -> FullLayerDataTuple:
    data = np.zeros(IMAGE.shape, dtype=dtype)
    data[:, 4:10, 4:10] = 1
    data[1, 20, 20] = highest
    return (*_image(data, name, **attrs)[:2], 'labels')


def _round_trip(
    path: Path, layers: list[FullLayerDataTuple], **kwargs: Any
) -> list[FullLayerDataTuple]:
    write_layers_to_ome_tiff(str(path), layers)
    back = nImage(path).get_layer_data_tuples(**kwargs)
    return [(np.asarray(data[0]), attrs, kind) for data, attrs, kind in back]


def _set_annotation(path: Path, old: str, new: str) -> None:
    """Change the file's metadata, as other software might."""
    xml = tifffile.tiffcomment(path)
    assert isinstance(xml, str)
    assert old in xml
    tifffile.tiffcomment(path, xml.replace(old, new).encode())


class TestRoundTrip:
    @pytest.mark.parametrize(
        'layers',
        [
            pytest.param([_image(IMAGE, 'mask')], id='image'),
            pytest.param([_image(IMAGE[0], 'label-free')], id='2D'),
            pytest.param([_labels(7, 'DAPI')], id='labels'),
            pytest.param(
                [
                    _image(IMAGE, 'mask', colormap='blue'),
                    _labels(7, 'DAPI', units=None),
                    _image(IMAGE // 2, 'GFP', colormap='green'),
                ],
                id='mixed',
            ),
            pytest.param(
                [
                    _image(
                        IMAGE,
                        'movie',
                        axis_labels=('T', 'Y', 'X'),
                        units=('millisecond', 'nanometer', 'nanometer'),
                    )
                ],
                id='time',
            ),
            pytest.param(
                [
                    _image(
                        IMAGE.reshape(2, 2, 32, 32),
                        'movie',
                        scale=(3, 2, 0.5, 0.5),
                        axis_labels=('T', 'Z', 'Y', 'X'),
                        units=('second', UM, UM, UM),
                    )
                ],
                id='time and Z',
            ),
            pytest.param([_image(IMAGE, 'raw', units=[None] * 3)], id='unit'),
        ],
    )
    def test_layers_come_back(
        self, tmp_path: Path, layers: list[FullLayerDataTuple]
    ) -> None:
        # The file name says nothing either.
        path = tmp_path / 'cells_mask.ome.tiff'
        back = _round_trip(path, layers)
        assert len(back) == len(layers)
        for (data, attrs, kind), new in zip(layers, back, strict=True):
            new_data, new_attrs, new_kind = new
            assert new_kind == kind
            np.testing.assert_array_equal(new_data, data)
            assert new_attrs['name'] == f'{attrs["name"]} :: cells_mask.ome'
            for key in ('scale', 'axis_labels'):
                assert new_attrs[key] == tuple(attrs[key])
            units = attrs['units'] or (UM, UM, UM)
            assert new_attrs['units'] == tuple(units)
        if len(layers) == 3:
            assert back[0][1]['colormap'] == '#0000ff'
            assert back[2][1]['colormap'] == '#00ff00'

    def test_the_metadata_is_valid_ome(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.ome.tiff'
        _round_trip(path, [_image(IMAGE, 'DAPI'), _labels(7, 'nuclei')])
        xml = tifffile.tiffcomment(path)
        assert xml is not None
        validate_xml(xml)
        annotations = from_xml(xml).structured_annotations
        assert annotations is not None
        (note,) = annotations
        assert note.namespace == 'ndevio'
        assert json.loads(note.value) == {
            'version': 1,
            'layer_types': ['image', 'labels'],
        }
        with tifffile.TiffFile(path) as tiff:
            assert tiff.is_ome
            assert tiff.series[0].axes == 'CZYX'

    @pytest.mark.parametrize('shape', [(8, 9, 3), (8, 9, 4), (5, 8, 9, 3)])
    def test_rgb(self, tmp_path: Path, shape: tuple[int, ...]) -> None:
        rgb = np.arange(np.prod(shape), dtype='u2').reshape(shape)
        layer = (rgb, {'name': 'photo', 'rgb': True}, 'image')
        ((data, attrs, _),) = _round_trip(tmp_path / 'a.ome.tiff', [layer])
        assert attrs['rgb']
        np.testing.assert_array_equal(data, rgb)

    def test_only_the_full_resolution_of_a_multiscale(
        self, tmp_path: Path
    ) -> None:
        levels = [IMAGE, IMAGE[:, ::2, ::2]]
        layer = (levels, _image(IMAGE, 'DAPI')[1], 'image')
        ((data, _, _), _) = _round_trip(
            tmp_path / 'a.ome.tiff', [layer, _labels(7, 'nuclei')]
        )
        np.testing.assert_array_equal(data, IMAGE)

    def test_a_caller_can_choose_other_types(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.ome.tiff'
        layers = [_image(IMAGE, 'DAPI'), _labels(7, 'nuclei')]
        write_layers_to_ome_tiff(str(path), layers)
        cases: list[tuple[dict[str, Any], list[str]]] = [
            ({'layer_type': 'labels'}, ['labels', 'labels']),
            ({'channel_types': {'nuclei': 'image'}}, ['image', 'image']),
        ]
        for kwargs, expected in cases:
            back = nImage(path).get_layer_data_tuples(**kwargs)
            assert [kind for *_, kind in back] == expected


@pytest.mark.parametrize(
    ('image_dtype', 'highest', 'stored', 'labels_back'),
    [
        ('u2', 2**16 - 1, 'u2', 'u2'),  # the image keeps its dtype
        ('u2', 2**16, 'i4', 'i4'),
        ('u2', 2**32 - 1, 'u4', 'u4'),
        ('u2', 2**32, 'f8', 'i8'),
        ('u1', 300, 'u2', 'u2'),
        ('u2', -1, 'i4', 'i4'),
        ('bool', 1, 'u1', 'u1'),
        ('i8', 7, 'u2', 'u2'),
        ('f2', 7, 'f4', 'i4'),
        ('f4', 2**24, 'f4', 'i4'),
        ('f4', 2**24 + 1, 'f8', 'i8'),
        ('f8', 2**53, 'f8', 'i8'),
    ],
)
def test_every_value_survives(
    tmp_path: Path,
    image_dtype: str,
    highest: int,
    stored: str,
    labels_back: str,
) -> None:
    image = _image((IMAGE / 7).astype(image_dtype), 'DAPI')
    labels = _labels(highest, 'nuclei')
    new_image, new_labels = _round_trip(
        tmp_path / 'a.ome.tiff', [image, labels]
    )
    np.testing.assert_array_equal(new_image[0], image[0])
    np.testing.assert_array_equal(new_labels[0], labels[0])
    assert new_image[0].dtype == stored
    assert new_labels[0].dtype == labels_back


RGB = (np.zeros((8, 9, 3), 'u1'), {'name': 'photo', 'rgb': True}, 'image')


@pytest.mark.parametrize(
    ('layers', 'message'),
    [
        ([_image(IMAGE, 'a'), _labels(2**53 + 1, 'b')], 'no dtype that holds'),
        ([_image(IMAGE.astype('c8'), 'a')], 'no dtype that holds'),
        ([_labels(1, 'b', dtype='f4')], "Labels 'b' must be integers"),
        ([RGB, _image(IMAGE, 'a')], 'Save each RGB layer on its own'),
        ([_image(IMAGE, 'a'), _labels(1, 'b', scale=(1, 1, 1))], 'scale'),
        ([_image(IMAGE, 'a'), _image(IMAGE[:2], 'b')], 'shape'),
        ([_image(IMAGE, 'a', units=['furlong'] * 3)], "unit 'furlong'"),
        ([_image(IMAGE, 'a', scale=(1, -1, 1))], 'greater than 0'),
        ([_image(IMAGE, 'a\x00')], 'XML compatible'),
    ],
)
def test_what_does_not_fit_is_refused(
    tmp_path: Path, layers: list[FullLayerDataTuple], message: str
) -> None:
    """Not with a ValueError: napari takes that to mean there is no writer."""
    path = tmp_path / 'a.ome.tiff'
    path.write_text('old')
    with pytest.raises(SaveNormalizationError, match=message):
        write_layers_to_ome_tiff(str(path), layers, overwrite=True)
    assert [p.name for p in tmp_path.iterdir()] == ['a.ome.tiff']
    assert path.read_text() == 'old'


class TestReplacingAFile:
    def test_only_with_overwrite(self, tmp_path: Path) -> None:
        path = tmp_path / 'a.ome.tiff'
        write_layers_to_ome_tiff(str(path), [_image(IMAGE, 'old')])
        with pytest.raises(FileExistsError, match='overwrite=True'):
            write_layers_to_ome_tiff(str(path), [_image(IMAGE, 'new')])
        assert nImage(path).channel_names == ['old']
        write_layers_to_ome_tiff(
            str(path), [_image(IMAGE, 'new')], overwrite=True
        )
        assert nImage(path).channel_names == ['new']

    @pytest.mark.parametrize('derived', [True, False])
    def test_not_while_a_layer_reads_from_it(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, derived: bool
    ) -> None:
        path = tmp_path / 'a.ome.tiff'
        write_layers_to_ome_tiff(str(path), [_image(IMAGE, 'DAPI')])
        monkeypatch.setattr(nImage, '_use_dask', True)
        ((data, attrs, kind),) = nImage(path).get_layer_data_tuples()
        if derived:
            data = data[0] + 1
        with pytest.raises(FileExistsError, match='Save under another name'):
            write_layers_to_ome_tiff(
                str(path), [(data, attrs, kind)], overwrite=True
            )
        other = tmp_path / 'b.ome.tiff'
        ((copied, _, _),) = _round_trip(other, [(data, attrs, kind)])
        np.testing.assert_array_equal(copied, IMAGE + derived)

    def test_a_failure_halfway_leaves_the_old_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        path = tmp_path / 'a.ome.tiff'
        write_layers_to_ome_tiff(str(path), [_image(IMAGE, 'old')])
        before = path.read_bytes()

        def fail(
            self: tifffile.TiffWriter, *args: Any, **kwargs: Any
        ) -> NoReturn:
            self._fh.write(b'half')
            raise OSError('disk full')

        monkeypatch.setattr(tifffile.TiffWriter, 'write', fail)
        with pytest.raises(OSError, match='disk full'):
            write_layers_to_ome_tiff(
                str(path), [_image(IMAGE, 'new')], overwrite=True
            )
        assert path.read_bytes() == before
        assert list(tmp_path.iterdir()) == [path]

    def test_not_on_the_web(self) -> None:
        with pytest.raises(SaveNormalizationError, match='local folder'):
            write_layers_to_ome_tiff('s3://b/a.ome.tiff', [_image(IMAGE, 'a')])


@pytest.mark.parametrize(
    ('old', 'new'),
    [
        ('["image", "labels"]', '["labels"]'),
        ('["image", "labels"]', '["labels", {}]'),
        ('["image", "labels"]', '7'),
        ('{"version": 1, "layer_types": ["image", "labels"]}', '[1]'),
        ('{"version": 1,', 'not json {'),
        ('Namespace="ndevio"', 'Namespace="other"'),
        ('<AnnotationRef ID="Annotation:0"/>', ''),
    ],
)
def test_a_changed_annotation_does_not_stop_the_file(
    tmp_path: Path, old: str, new: str
) -> None:
    """What it says is used only if it fits the channels."""
    path = tmp_path / 'a.ome.tiff'
    write_layers_to_ome_tiff(
        str(path), [_image(IMAGE, 'DAPI'), _labels(7, 'FTN')]
    )
    _set_annotation(path, old, new)
    back = nImage(path).get_layer_data_tuples()
    assert [kind for *_, kind in back] == ['image', 'image']


@pytest.mark.parametrize('extension', ['.ome.tiff', '.ome.tif'])
def test_viewer_save_and_reopen(
    make_napari_viewer: Callable[..., Viewer],
    npe2pm: TestPluginManager,
    tmp_path: Path,
    extension: str,
) -> None:
    """With napari's own save, which replaces a file that is there."""
    path = str(tmp_path / f'cells{extension}')
    with npe2pm.tmp_plugin(package='ndevio'):
        viewer = make_napari_viewer()
        viewer.add_image(
            IMAGE, name='mask', colormap='cyan', scale=(2, 0.5, 0.5)
        )
        viewer.add_labels(
            _labels(70000, 'x')[0], name='DAPI', scale=(2, 0.5, 0.5)
        )
        for _ in range(2):
            assert viewer.layers.save(path) == [path]

        viewer.layers[1].scale = np.ones(3)
        with pytest.raises(SaveNormalizationError, match='share scale'):
            viewer.layers.save(path)

        viewer.layers.clear()
        viewer.open(path, plugin='ndevio')
        image, labels = viewer.layers
        assert isinstance(image, Image)
        assert isinstance(labels, Labels)
        assert image.colormap.name == 'cyan'
        assert tuple(labels.scale) == (2, 0.5, 0.5)
        np.testing.assert_array_equal(np.asarray(image.data), IMAGE)
        assert np.asarray(labels.data).max() == 70000
