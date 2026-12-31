"""Writing napari layers to OME-Zarr, and reading them back as the same layers.

Every test that writes also reads the store back with ``nImage``: the
round trip is the contract.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NoReturn

import dask.array as da
import numpy as np
import pytest
import yaozarrs
import zarr
from napari.layers import Image, Labels

from ndevio import nImage, write_layers_to_ome_zarr
from ndevio.writers._layers import SaveNormalizationError
from ndevio.writers._ome_zarr import napari_write_ome_zarr

if TYPE_CHECKING:
    from napari import Viewer
    from npe2._pytest_plugin import TestPluginManager

    from ndevio.writers._layers import FullLayerDataTuple

UM = 'micrometer'


def _image(data: Any, name: str, **attrs: Any) -> FullLayerDataTuple:
    base = {
        'name': name,
        'scale': (2.0, 0.5, 0.5),
        'axis_labels': ('Z', 'Y', 'X'),
        'units': (UM, UM, UM),
    }
    return (data, {**base, **attrs}, 'image')


def _labels(data: Any, name: str, **attrs: Any) -> FullLayerDataTuple:
    data_, attrs_, _ = _image(data, name, **attrs)
    return (data_, attrs_, 'labels')


@pytest.fixture
def stack() -> np.ndarray:
    rng = np.random.default_rng(0)
    return rng.integers(0, 4000, (4, 32, 32), dtype=np.uint16)


@pytest.fixture
def mask() -> np.ndarray:
    lab = np.zeros((4, 32, 32), dtype=np.uint32)
    lab[:, 4:10, 4:10] = 1
    lab[:, 20:30, 20:30] = 2
    return lab


def _level0(data: Any) -> np.ndarray:
    """Level 0 of layer data, which nImage gives as a list of levels."""
    return np.asarray(data[0] if isinstance(data, list) else data)


def _kinds(path: Path) -> list[str]:
    return [kind for _, _, kind in nImage(path).get_layer_data_tuples()]


class TestStoreLayout:
    def test_is_ngff_05_on_zarr_v3(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_image(stack, 'DAPI')])
        meta = json.loads((path / 'zarr.json').read_text())
        assert meta['zarr_format'] == 3
        assert meta['attributes']['ome']['version'] == '0.5'

    def test_labels_group_follows_the_image_label_spec(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        root: Any = zarr.open_group(str(path), mode='r')
        assert root['labels'].attrs['ome'] == {
            'version': '0.5',
            'labels': ['nuclei'],
        }
        ome = root['labels/nuclei'].attrs['ome']
        assert ome['image-label']['source'] == {'image': '../../'}
        assert 'multiscales' in ome
        assert 'omero' not in ome
        assert 'ndevio' not in root.attrs  # nothing that the spec can't say

    def test_overwrites_an_existing_store(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'GFP')], overwrite=True
        )
        assert _kinds(path) == ['image']
        assert not (path / 'labels').exists()


class TestValidStores:
    """yaozarrs, which we don't write with, finds every store valid."""

    @pytest.mark.parametrize(
        ('case', 'expected'),
        [
            ('image', 'Image'),
            ('channels', 'Image'),
            ('multiscale', 'Image'),
            ('rgb', 'Image'),
            ('time', 'Image'),
            ('image and labels', 'Image'),
            ('multiscale and labels', 'Image'),
            ('boolean labels', 'LabelImage'),
            ('labels alone', 'LabelImage'),
            ('several labels alone', 'Image'),
        ],
    )
    def test_store_is_valid(
        self,
        tmp_path: Path,
        stack: np.ndarray,
        mask: np.ndarray,
        case: str,
        expected: str,
    ) -> None:
        levels = [stack, stack[:, ::2, ::2]]
        time = {
            'scale': (1.0, 2.0, 0.5, 0.5),
            'axis_labels': ('T', 'Z', 'Y', 'X'),
            'units': ('second', UM, UM, UM),
        }
        rgb = np.zeros((4, 32, 32, 3), dtype=np.uint8)
        layers = {
            'image': [_image(stack, 'DAPI')],
            'channels': [
                _image(stack, 'DAPI', colormap='blue'),
                _image(stack, 'GFP', contrast_limits=(5, 500)),
            ],
            'multiscale': [_image(levels, 'DAPI', multiscale=True)],
            'rgb': [_image(rgb, 'photo', rgb=True)],
            'time': [_image(np.stack([stack, stack]), 'DAPI', **time)],
            'image and labels': [
                _image(stack, 'DAPI'),
                _labels(mask, 'nuclei'),
                _labels(mask, 'cells/a'),
            ],
            'multiscale and labels': [
                _image(levels, 'DAPI', multiscale=True),
                _labels(mask, 'nuclei'),
            ],
            'boolean labels': [_labels(mask > 0, 'nuclei')],
            'labels alone': [_labels(mask, 'nuclei')],
            'several labels alone': [
                _labels(mask, 'nuclei'),
                _labels(mask, 'cells'),
            ],
        }[case]
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), layers)

        # raises when the metadata or the arrays don't follow the spec
        group = yaozarrs.validate_zarr_store(str(path))
        assert type(group.ome_metadata()).__name__ == expected


class TestImageRoundTrip:
    def test_names_scale_units_and_data(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        other = stack[::-1].copy()
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _image(other, 'GFP')]
        )
        img = nImage(path)
        assert list(img.channel_names) == ['DAPI', 'GFP']
        assert img.layer_attrs.scale == (2.0, 0.5, 0.5)
        assert [str(u) for u in img.layer_attrs.units] == [UM] * 3
        layers = img.get_layer_data_tuples()
        np.testing.assert_array_equal(_level0(layers[0][0]), stack)
        np.testing.assert_array_equal(_level0(layers[1][0]), other)

    def test_colour_contrast_and_visibility(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path),
            [
                _image(
                    stack,
                    'DAPI',
                    colormap='blue',
                    contrast_limits=(100, 3000),
                ),
                _image(stack, 'GFP', colormap='#ff8000', visible=False),
            ],
        )
        dapi, gfp = (kw for _, kw, _ in nImage(path).get_layer_data_tuples())
        assert dapi['colormap'] == '#0000ff'
        assert dapi['contrast_limits'] == (100.0, 3000.0)
        assert gfp['colormap'] == '#ff8000'
        assert 'contrast_limits' not in gfp  # the full uint16 range
        assert gfp['visible'] is False

    def test_multiscale_keeps_its_levels(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        levels = [stack, stack[:, ::2, ::2], stack[:, ::4, ::4]]
        write_layers_to_ome_zarr(str(path), [_image(levels, 'DAPI')])
        data = nImage(path).get_layer_data_tuples()[0][0]
        assert [tuple(level.shape) for level in data] == [
            (4, 32, 32),
            (4, 16, 16),
            (4, 8, 8),
        ]

    def test_rgb_splits_to_red_green_blue_channels(
        self, tmp_path: Path
    ) -> None:
        path = tmp_path / 'rgb.ome.zarr'
        rgb = np.zeros((10, 12, 3), dtype=np.uint8)
        rgb[..., 0], rgb[..., 1], rgb[..., 2] = 100, 150, 200
        write_layers_to_ome_zarr(
            str(path),
            [
                (
                    rgb,
                    {
                        'name': 'photo',
                        'scale': (0.5, 0.25),
                        'axis_labels': ('Y', 'X'),
                        'rgb': True,
                    },
                    'image',
                )
            ],
        )
        img = nImage(path)
        assert list(img.channel_names) == ['photo_R', 'photo_G', 'photo_B']
        colours = [kw['colormap'] for _, kw, _ in img.get_layer_data_tuples()]
        assert colours == ['#ff0000', '#00ff00', '#0000ff']

    def test_rgb_alpha_is_dropped_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = tmp_path / 'rgba.ome.zarr'
        rgba = np.arange(10 * 12 * 4, dtype=np.uint16).reshape(10, 12, 4)

        write_layers_to_ome_zarr(
            str(path), [(rgba, {'name': 'photo', 'rgb': True}, 'image')]
        )

        saved = nImage(path).get_image_data('YXC')
        np.testing.assert_array_equal(saved, rgba[..., :3])
        assert 'alpha not saved' in caplog.text

    @pytest.mark.parametrize('prefix', ['', 'axis '])
    def test_napari_placeholder_axes_and_pixel_units(
        self, tmp_path: Path, stack: np.ndarray, prefix: str
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path),
            [
                (
                    stack,
                    {
                        'name': 'raw',
                        'axis_labels': tuple(
                            f'{prefix}{i}' for i in (-3, -2, -1)
                        ),
                        'units': ('pixel', 'pixel', 'pixel'),
                    },
                    'image',
                )
            ],
        )
        img = nImage(path)
        assert img.layer_attrs.axis_labels == ('Z', 'Y', 'X')
        assert img.layer_attrs.units == (None, None, None)


class TestLabelsRoundTrip:
    def test_image_and_labels_reopen_as_image_and_labels(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        layers = nImage(path).get_layer_data_tuples()
        assert [kind for _, _, kind in layers] == ['image', 'labels']
        data, kwargs, _ = layers[1]
        assert kwargs['name'].startswith('nuclei')
        assert kwargs['scale'] == (2.0, 0.5, 0.5)
        np.testing.assert_array_equal(np.asarray(data), mask)

    def test_labels_get_the_image_pyramid(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        levels = [stack, stack[:, ::2, ::2]]
        write_layers_to_ome_zarr(
            str(path), [_image(levels, 'DAPI'), _labels(mask, 'nuclei')]
        )
        group: Any = zarr.open_group(str(path), mode='r')['labels/nuclei']
        assert group['0'].shape == (4, 32, 32)
        assert group['1'].shape == (4, 16, 16)
        # Nearest-neighbour: the coarse level holds only real label values.
        assert set(np.unique(group['1'][:])) == {0, 1, 2}

    def test_direct_label_colours(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        colormap = {None: (0.5, 0.5, 0.5, 1), 1: (1, 0, 0, 1), 2: (0, 0, 1, 1)}
        write_layers_to_ome_zarr(
            str(path),
            [
                _image(stack, 'DAPI'),
                _labels(mask, 'nuclei', colormap=colormap),
            ],
        )
        colours = nImage(path).get_layer_data_tuples()[-1][1]['colormap']
        assert colours[1] == pytest.approx((1, 0, 0, 1))
        assert colours[2] == pytest.approx((0, 0, 1, 1))

    @pytest.mark.parametrize(
        ('file', 'name'),
        [
            ('cells_mask', 'DAPI'),
            ('cells', 'label-free'),
            ('cells', 'Region 1'),
        ],
    )
    def test_images_with_a_name_like_labels_stay_images(
        self, tmp_path: Path, stack: np.ndarray, file: str, name: str
    ) -> None:
        path = tmp_path / f'{file}.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_image(stack, name)])
        assert _kinds(path) == ['image']

    def test_labels_alone_reopen_as_labels(
        self, tmp_path: Path, mask: np.ndarray
    ) -> None:
        """Nothing in the names says that these are labels."""
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'manual')])
        assert _kinds(path) == ['labels']

    def test_one_labels_layer_alone_is_an_image_label(
        self, tmp_path: Path, mask: np.ndarray
    ) -> None:
        """The spec's own marker, so that other tools see labels too."""
        path = tmp_path / 'a.ome.zarr'
        red = {None: (0.5, 0.5, 0.5, 1), 1: (1, 0, 0, 1)}
        levels = [mask, mask[:, ::2, ::2]]
        write_layers_to_ome_zarr(
            str(path), [_labels(levels, 'manual', colormap=red)]
        )
        root: Any = zarr.open_group(str(path), mode='r')
        ome = root.attrs['ome']
        assert set(root.attrs) == {'ome'}
        assert ome['image-label']['version'] == '0.5'
        assert 'source' not in ome['image-label']
        assert 'omero' not in ome
        axes = [axis['name'] for axis in ome['multiscales'][0]['axes']]
        assert axes == ['z', 'y', 'x']
        np.testing.assert_array_equal(root['1'][:], levels[1])

        ((data, kwargs, kind),) = nImage(path).get_layer_data_tuples()
        assert kind == 'labels'
        assert isinstance(data, np.ndarray)  # napari can paint on it
        np.testing.assert_array_equal(data, mask)
        assert kwargs['name'] == 'manual :: a.ome'
        assert kwargs['scale'] == (2.0, 0.5, 0.5)
        assert [str(u) for u in kwargs['units']] == [UM] * 3
        assert kwargs['colormap'][1] == pytest.approx((1, 0, 0, 1))

    def test_labels_inside_an_image_open_by_their_own_path(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        alone = tmp_path / 'b.ome.zarr'
        (path / 'labels' / 'nuclei').rename(alone)
        assert _kinds(alone) == ['labels']

    def test_float_label_image_opens_as_an_image(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        """napari refuses float labels."""
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_image(stack / 2, 'DAPI')])
        root: Any = zarr.open_group(str(path), mode='r+')
        ome = {**root.attrs['ome'], 'image-label': {'version': '0.5'}}
        root.attrs.put({'ome': ome})
        assert _kinds(path) == ['image']

    def test_several_labels_layers_alone(
        self, tmp_path: Path, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_labels(mask, 'a'), _labels(mask * 3, 'b')]
        )
        layers = nImage(path).get_layer_data_tuples()
        assert [kind for _, _, kind in layers] == ['labels', 'labels']
        assert [kw['name'][:4] for _, kw, _ in layers] == ['a ::', 'b ::']

    def test_caller_override_beats_the_recorded_type(
        self, tmp_path: Path, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'manual')])
        tuples = nImage(path).get_layer_data_tuples(layer_type='image')
        assert [kind for _, _, kind in tuples] == ['image']

    @pytest.mark.parametrize('with_image', [True, False])
    def test_boolean_labels_are_saved_as_integers(
        self,
        tmp_path: Path,
        stack: np.ndarray,
        mask: np.ndarray,
        with_image: bool,
    ) -> None:
        """OME-Zarr only allows integers, and strict readers check."""
        path = tmp_path / 'a.ome.zarr'
        labels = _labels(mask > 0, 'a')
        layers = [_image(stack, 'DAPI'), labels] if with_image else [labels]
        write_layers_to_ome_zarr(str(path), layers)
        level = path / ('labels/a/0' if with_image else '0')
        saved = zarr.open_array(str(level), mode='r')
        assert saved.dtype == 'uint8'
        np.testing.assert_array_equal(np.squeeze(saved[:]), mask > 0)

    def test_labels_must_be_integers(
        self, tmp_path: Path, mask: np.ndarray
    ) -> None:
        with pytest.raises(SaveNormalizationError, match='must be integers'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'), [_labels(mask / 2, 'a')]
            )

    def test_labels_must_share_the_image_grid(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        with pytest.raises(
            SaveNormalizationError, match='same axes and shape'
        ):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [_image(stack, 'DAPI'), _labels(mask[:, :16], 'nuclei')],
            )


class TestNapariLayers:
    """Layers as napari hands them to a writer: ``as_layer_data_tuple()``."""

    def test_napari_layer_state_round_trips(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        layers_mod = pytest.importorskip('napari.layers')
        image = layers_mod.Image(
            stack,
            name='DAPI',
            colormap='magenta',
            contrast_limits=(10, 2000),
            scale=(2.0, 0.5, 0.5),
            units=UM,
            axis_labels=('Z', 'Y', 'X'),
        )
        labels = layers_mod.Labels(
            mask,
            name='nuclei',
            colormap={None: (0.5, 0.5, 0.5, 1), 1: (0, 1, 0, 1)},
            scale=(2.0, 0.5, 0.5),
            units=UM,
            axis_labels=('Z', 'Y', 'X'),
        )
        path = tmp_path / 'napari.ome.zarr'
        write_layers_to_ome_zarr(
            str(path),
            [image.as_layer_data_tuple(), labels.as_layer_data_tuple()],
        )

        back = [
            layers_mod.Layer.create(*t)
            for t in nImage(path).get_layer_data_tuples()
        ]
        new_image, new_labels = back
        assert isinstance(new_labels, layers_mod.Labels)
        assert new_image.colormap.name == 'magenta'
        assert tuple(new_image.contrast_limits) == (10, 2000)
        assert tuple(new_image.scale) == (2.0, 0.5, 0.5)
        assert [str(u) for u in new_labels.units] == [UM] * 3
        green = new_labels.colormap.map(np.array([1]))[0]
        assert green == pytest.approx((0, 1, 0, 1))
        np.testing.assert_array_equal(np.asarray(new_labels.data), mask)


@pytest.fixture
def ndevio_plugin(npe2pm: TestPluginManager) -> Iterator[None]:
    """Register ndevio, which older napari hides from test viewers."""
    with npe2pm.tmp_plugin(package='ndevio'):
        yield


def test_viewer_save_and_reopen(
    make_napari_viewer: Callable[..., Viewer],
    ndevio_plugin: None,
    tmp_path: Path,
    stack: np.ndarray,
    mask: np.ndarray,
) -> None:
    """Save from a viewer with napari's own save, open it again."""
    viewer = make_napari_viewer()
    viewer.add_image(
        stack, name='DAPI', colormap='cyan', contrast_limits=(50, 1500)
    )
    painted = viewer.add_labels(mask, name='nuclei')

    path = tmp_path / 'session.ome.zarr'
    written = viewer.layers.save(str(path), plugin='ndevio')
    assert written == [str(path)]

    # A second save doesn't replace it, though nothing reads from it.
    with pytest.raises(FileExistsError, match='^Save only the labels'):
        viewer.layers.save(str(path), plugin='ndevio')

    viewer.layers.clear()
    viewer.open(str(path), plugin='ndevio')
    image, labels = viewer.layers
    assert isinstance(image, Image)
    assert isinstance(labels, Labels)
    assert image.colormap.name == 'cyan'
    assert tuple(image.contrast_limits) == (50, 1500)
    assert labels.name.startswith('nuclei')
    np.testing.assert_array_equal(np.asarray(labels.data), painted.data)


def test_viewer_says_why_it_does_not_save(
    make_napari_viewer: Callable[..., Viewer],
    ndevio_plugin: None,
    tmp_path: Path,
    stack: np.ndarray,
    mask: np.ndarray,
) -> None:
    """Open a multiscale image, add labels, save over it."""
    path = tmp_path / 'a.ome.zarr'
    write_layers_to_ome_zarr(
        str(path), [_image([stack, stack[:, ::2, ::2]], 'DAPI')]
    )
    viewer = make_napari_viewer()
    viewer.open(str(path), plugin='ndevio')
    viewer.add_labels(mask, scale=(2.0, 0.5, 0.5), axis_labels=('Z', 'Y', 'X'))

    with pytest.raises(FileExistsError, match='^Save only the labels'):
        viewer.layers.save(str(path), plugin='ndevio')

    np.testing.assert_array_equal(np.asarray(viewer.layers[0].data[0]), stack)


def test_viewer_adds_labels_to_a_saved_image(
    make_napari_viewer: Callable[..., Viewer],
    ndevio_plugin: None,
    tmp_path: Path,
    stack: np.ndarray,
    mask: np.ndarray,
) -> None:
    """Save the image, then save only the labels to the same path."""
    path = tmp_path / 'a.ome.zarr'
    viewer = make_napari_viewer()
    viewer.add_image(stack, name='DAPI')
    viewer.layers.save(str(path), plugin='ndevio')
    image_files = _hashes(path)
    labels = viewer.add_labels(mask, name='nuclei')
    viewer.layers.selection = {labels}
    viewer.layers.save(str(path), selected=True, plugin='ndevio')

    # The labels are in the store now, and napari never replaces those.
    # pyrefly: ignore[bad-argument-type]  # numpy's stubs are too strict
    labels.data = mask * 3
    with pytest.raises(FileExistsError, match='^Rename the layer: nuclei'):
        viewer.layers.save(str(path), selected=True, plugin='ndevio')

    viewer.layers.clear()
    viewer.open(str(path), plugin='ndevio')
    image, labels = viewer.layers
    assert isinstance(image, Image)
    assert isinstance(labels, Labels)
    np.testing.assert_array_equal(_level0(image.data), stack)
    np.testing.assert_array_equal(np.asarray(labels.data), mask)
    assert _hashes(path) == image_files


def test_viewer_says_why_layers_do_not_fit(
    make_napari_viewer: Callable[..., Viewer],
    ndevio_plugin: None,
    tmp_path: Path,
    stack: np.ndarray,
    mask: np.ndarray,
) -> None:
    viewer = make_napari_viewer()
    viewer.add_image(stack)
    viewer.add_labels(mask[:, :16])

    with pytest.raises(SaveNormalizationError, match='same axes and shape'):
        viewer.layers.save(str(tmp_path / 'a.ome.zarr'), plugin='ndevio')


class TestReplacingAStore:
    """Saving over a store must never lose what was asked to be saved."""

    @pytest.mark.parametrize('opened_with', ['ndevio', 'dask', 'zarr'])
    def test_a_store_that_a_layer_reads_from_is_not_replaced(
        self,
        tmp_path: Path,
        stack: np.ndarray,
        mask: np.ndarray,
        opened_with: str,
    ) -> None:
        """The open layer would read zeros, and the next save write them."""
        import dask.array as da

        path = tmp_path / 'a.ome.zarr'
        levels = [stack, stack[:, ::2, ::2]]
        write_layers_to_ome_zarr(
            str(path), [_image(levels, 'DAPI'), _labels(mask, 'nuclei')]
        )
        if opened_with == 'ndevio':
            layers = nImage(path).get_layer_data_tuples()
        elif opened_with == 'dask':
            layers = [_image(da.from_zarr(str(path / '0'))[0] + 1, 'DAPI')]
        else:
            layers = [_image(zarr.open_array(path / 'labels/nuclei/0'), 'a')]

        with pytest.raises(FileExistsError, match='Save under another name'):
            write_layers_to_ome_zarr(str(path), layers, overwrite=True)

        image, labels = nImage(path).get_layer_data_tuples()
        np.testing.assert_array_equal(_level0(image[0]), stack)
        np.testing.assert_array_equal(_level0(labels[0]), mask)

    @pytest.mark.parametrize('overwrite', [True, False])
    @pytest.mark.parametrize('kind', ['image', 'labels'])
    @pytest.mark.parametrize('key', ['bioformats2raw.layout', 'plate', 'well'])
    @pytest.mark.parametrize('zarr_format', [2, 3])
    def test_several_images_are_never_replaced(
        self,
        tmp_path: Path,
        stack: np.ndarray,
        mask: np.ndarray,
        zarr_format: Literal[2, 3],
        key: str,
        kind: str,
        overwrite: bool,
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        attrs: dict[str, Any] = (
            {key: 3} if zarr_format == 2 else {'ome': {key: 3}}
        )
        root: Any = zarr.open_group(
            str(path), mode='w', zarr_format=zarr_format, attributes=attrs
        )
        root.create_array('1/0', data=stack)
        layer = (
            _labels(mask, 'nuclei')
            if kind == 'labels'
            else (stack, {'name': 'DAPI'}, 'image')
        )
        message = {
            'image': '^Save under another name: .* holds several images',
            'labels': '^Save labels in the folder of one image: .*'
            'holds several images, such as a.ome.zarr/0',
        }[kind]
        with pytest.raises(FileExistsError, match=message):
            write_layers_to_ome_zarr(str(path), [layer], overwrite=overwrite)
        root: Any = zarr.open_group(str(path), mode='r')
        assert root.attrs.asdict() == attrs
        np.testing.assert_array_equal(root['1/0'][:], stack)

    def test_labels_alone_replace_labels_alone(
        self, tmp_path: Path, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'nuclei')])
        write_layers_to_ome_zarr(
            str(path), [_labels(mask * 3, 'nuclei')], overwrite=True
        )
        ((data, _, kind),) = nImage(path).get_layer_data_tuples()
        assert kind == 'labels'
        np.testing.assert_array_equal(_level0(data), mask * 3)

    def test_labels_alone_replace_a_plain_array(
        self, tmp_path: Path, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.zarr'
        zarr.create_array(str(path), data=mask)
        write_layers_to_ome_zarr(
            str(path), [_labels(mask, 'nuclei')], overwrite=True
        )
        assert _kinds(path) == ['labels']

    def test_layers_that_read_from_another_store(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        first, second = tmp_path / 'a.ome.zarr', tmp_path / 'b.ome.zarr'
        levels = [stack, stack[:, ::2, ::2]]
        for path in (first, second):
            write_layers_to_ome_zarr(str(path), [_image(levels, 'DAPI')])
        layers = nImage(first).get_layer_data_tuples()

        for _ in range(2):
            write_layers_to_ome_zarr(str(second), layers, overwrite=True)

        np.testing.assert_array_equal(_level0(layers[0][0]), stack)
        np.testing.assert_array_equal(
            _level0(nImage(second).layer_data), stack
        )

    def test_a_failed_save_leaves_the_old_store(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        import dask.array as da

        def fail(block: np.ndarray) -> NoReturn:
            raise RuntimeError('disk on fire')

        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_image(stack, 'DAPI')])
        bad = da.from_array(stack).map_blocks(
            fail, dtype=stack.dtype, meta=np.empty((0, 0, 0), stack.dtype)
        )
        with pytest.raises(RuntimeError, match='disk on fire'):
            write_layers_to_ome_zarr(
                str(path), [_image(bad, 'GFP')], overwrite=True
            )
        img = nImage(path)
        assert list(img.channel_names) == ['DAPI']
        np.testing.assert_array_equal(_level0(img.layer_data), stack)
        assert [p.name for p in tmp_path.iterdir()] == ['a.ome.zarr']

    def test_refuses_without_overwrite(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        with pytest.raises(FileExistsError, match='overwrite=True'):
            write_layers_to_ome_zarr(str(path), [_image(stack, 'GFP')])
        assert _kinds(path) == ['image', 'labels']

    @pytest.mark.parametrize('restores', [True, False])
    def test_a_failed_swap_never_deletes_the_old_store(
        self,
        tmp_path: Path,
        stack: np.ndarray,
        monkeypatch: pytest.MonkeyPatch,
        restores: bool,
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_image(stack, 'DAPI')])
        rename = Path.rename

        def fail(self: Path, target: Path) -> Path:
            if self.name == 'new' or (self.name == 'old' and not restores):
                raise PermissionError('in use')
            return rename(self, target)

        monkeypatch.setattr(Path, 'rename', fail)
        with pytest.raises(PermissionError):
            write_layers_to_ome_zarr(
                str(path), [_image(stack, 'GFP')], overwrite=True
            )
        (kept,) = [path] if restores else tmp_path.glob('.*.tmp/old')
        root: Any = zarr.open_group(str(kept), mode='r')
        assert root.attrs['ome']['omero']['channels'][0]['label'] == 'DAPI'

    def test_a_folder_that_is_not_zarr_is_not_replaced(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        path = tmp_path / 'mine.zarr'
        path.mkdir()
        (path / 'notes.txt').write_text('keep me')
        with pytest.raises(FileExistsError, match='not a Zarr store'):
            write_layers_to_ome_zarr(
                str(path), [_image(stack, 'DAPI')], overwrite=True
            )
        assert (path / 'notes.txt').read_text() == 'keep me'

    def test_remote_destinations_are_refused(self, stack: np.ndarray) -> None:
        with pytest.raises(SaveNormalizationError, match='local'):
            write_layers_to_ome_zarr(
                's3://bucket/a.ome.zarr', [_image(stack, 'DAPI')]
            )


def _hashes(path: Path) -> dict[str, str]:
    """What every file outside ``labels/`` holds."""
    return {
        str(file.relative_to(path)): hashlib.sha256(
            file.read_bytes()
        ).hexdigest()
        for file in path.rglob('*')
        if file.is_file() and file.relative_to(path).parts[0] != 'labels'
    }


def _all_files(path: Path) -> dict[Path, bytes]:
    return {p: p.read_bytes() for p in path.rglob('*') if p.is_file()}


@dataclass
class ImageStore:
    """Make an image store as other tools do, with C and size-1 axes."""

    folder: Path
    stack: np.ndarray
    version: str  # of NGFF

    def __call__(
        self,
        dims: str = 'tczyx',
        data: np.ndarray | None = None,
        levels: int = 2,
        name: str = 'a.ome.zarr',
    ) -> Path:
        from bioio_ome_zarr.writers import OMEZarrWriter

        if data is None:
            data = self.stack
        big = 'zyx' if 'z' in dims else 'tyx'
        sizes: dict[str, int] = dict(
            zip(big[-data.ndim :], data.shape, strict=True)
        )
        shape = tuple(sizes.get(d, 1) for d in dims)
        scale = {'t': 3.0, 'c': 1.0, 'z': 2.0, 'y': 0.5, 'x': 0.5}
        path = self.folder / name
        writer = OMEZarrWriter(
            store=str(path),
            level_shapes=[
                (*shape[:-2], shape[-2] // 2**i, shape[-1] // 2**i)
                for i in range(levels)
            ],
            dtype=data.dtype,
            zarr_format=2 if self.version == '0.4' else 3,
            axes_names=list(dims),
            axes_units=[UM if d in 'zyx' else None for d in dims],
            physical_pixel_size=[scale[d] for d in dims],
        )
        writer.write_region(
            data.reshape(shape), tuple(slice(0, n) for n in shape)
        )
        return path


@pytest.fixture(params=['0.4', '0.5'])
def image_store(
    request: pytest.FixtureRequest, tmp_path: Path, stack: np.ndarray
) -> ImageStore:
    return ImageStore(tmp_path, stack, request.param)


def _ome(group: Any) -> dict[str, Any]:
    attrs: dict[str, Any] = group.attrs.asdict()
    return attrs.get('ome', attrs)


class TestAddingLabels:
    """Labels alone, saved to a store that holds an image, are added to it."""

    @pytest.mark.parametrize(
        ('dims', 'shape', 'axes', 'scale'),
        [
            ('yx', (32, 32), 'YX', (0.5, 0.5)),
            ('tczyx', (32, 32), 'YX', (0.5, 0.5)),
            ('zyx', (4, 32, 32), 'ZYX', (2.0, 0.5, 0.5)),
            ('tczyx', (4, 32, 32), 'ZYX', (2.0, 0.5, 0.5)),
            ('tcyx', (4, 32, 32), 'TYX', (3.0, 0.5, 0.5)),
        ],
    )
    def test_the_image_stays_and_the_labels_come_back(
        self,
        image_store: ImageStore,
        stack: np.ndarray,
        mask: np.ndarray,
        dims: str,
        shape: tuple[int, ...],
        axes: str,
        scale: tuple[float, ...],
    ) -> None:
        data, labels = stack, mask
        if len(shape) == 2:
            data, labels = stack[0], mask[0]
        path = image_store(dims, data)
        before = _hashes(path)
        red = {None: (0.5, 0.5, 0.5, 1), 1: (1, 0, 0, 1)}
        layer = _labels(
            labels,
            'nuclei',
            axis_labels=tuple(axes),
            scale=scale,
            units=None,
            colormap=red,
        )
        write_layers_to_ome_zarr(str(path), [layer])

        yaozarrs.validate_zarr_store(str(path))
        assert _hashes(path) == before
        (image, _, _), (back, kwargs, kind) = nImage(
            path
        ).get_layer_data_tuples()
        np.testing.assert_array_equal(_level0(image), data)
        np.testing.assert_array_equal(np.asarray(back), labels)
        assert kind == 'labels'
        assert kwargs['name'].startswith('nuclei')
        assert kwargs['axis_labels'] == tuple(axes)
        assert kwargs['scale'] == scale
        assert [str(u) for u in kwargs['units'][-2:]] == [UM, UM]
        assert kwargs['colormap'][1] == pytest.approx((1, 0, 0, 1))

        root: Any = zarr.open_group(str(path), mode='r')
        group = root['labels/nuclei']
        assert group.metadata.zarr_format == root.metadata.zarr_format
        assert _ome(group)['image-label']['version'] == image_store.version
        assert 'omero' not in _ome(group)
        no_c = [i for i, d in enumerate(dims) if d != 'c']
        for level in '01':
            assert group[level].shape == tuple(
                root[level].shape[i] for i in no_c
            )
            assert set(np.unique(group[level][:])) == {0, 1, 2}
            np.testing.assert_array_equal(
                np.squeeze(group[level][:]),
                labels if level == '0' else labels[..., 1::2, 1::2],
            )

    @pytest.mark.parametrize('consolidated', [False, True])
    def test_next_to_existing_labels(
        self,
        image_store: ImageStore,
        stack: np.ndarray,
        mask: np.ndarray,
        consolidated: bool,
    ) -> None:
        path = image_store()
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'old')])
        group: Any = zarr.open_group(str(path / 'labels'), mode='r+')
        attrs: dict[str, Any] = group.attrs.asdict()
        attrs.get('ome', attrs)['theirs'] = attrs['mine'] = {'a': 1}
        group.attrs.put(attrs)
        if consolidated:
            zarr.consolidate_metadata(str(path))
        old_files = _all_files(path / 'labels/old')
        root_attrs: Any = zarr.open_group(str(path), mode='r').attrs.asdict()

        # Each gets the image's levels, so theirs and their types may differ.
        pyramid = [mask * 3, (mask * 3)[:, ::2, ::2]]
        write_layers_to_ome_zarr(
            str(path),
            [_labels(pyramid, 'a'), _labels(mask.astype('int64'), 'b')],
        )

        root: Any = zarr.open_group(str(path), mode='r')
        is_consolidated = root.metadata.consolidated_metadata is not None
        assert is_consolidated == consolidated
        assert root.attrs.asdict() == root_attrs
        ome = _ome(root['labels'])
        assert ome['labels'] == ['old', 'a', 'b']
        assert ome['theirs'] == {'a': 1}
        assert root['labels'].attrs['mine'] == {'a': 1}
        assert _all_files(path / 'labels/old') == old_files
        back = [_level0(d) for d, *_ in nImage(path).get_layer_data_tuples()]
        for data, expected in zip(
            back, [stack, mask, mask * 3, mask], strict=True
        ):
            np.testing.assert_array_equal(data, expected)

    def test_a_taken_name(
        self, image_store: ImageStore, mask: np.ndarray
    ) -> None:
        path = image_store()
        write_layers_to_ome_zarr(
            str(path), [_labels(mask, 'keep'), _labels(mask, 'nuclei')]
        )
        before = _all_files(path)
        layers = [_labels(mask * 3, 'nuclei'), _labels(mask, 'new')]
        with pytest.raises(FileExistsError, match='^Rename the layer: nuclei'):
            write_layers_to_ome_zarr(str(path), layers)
        with pytest.raises(FileExistsError, match='^Rename the layer: nuclei'):
            write_layers_to_ome_zarr(
                str(path), [_labels(mask, 'Nuclei')], overwrite=True
            )
        assert _all_files(path) == before

        write_layers_to_ome_zarr(str(path), layers, overwrite=True)
        _, *labels = nImage(path).get_layer_data_tuples()
        names = [kwargs['name'].split(' :: ')[0] for _, kwargs, _ in labels]
        assert names == ['keep', 'nuclei', 'new']
        np.testing.assert_array_equal(np.asarray(labels[0][0]), mask)
        np.testing.assert_array_equal(np.asarray(labels[1][0]), mask * 3)

    def test_labels_read_from_the_store(
        self, image_store: ImageStore, mask: np.ndarray
    ) -> None:
        """Replacing data that is still being read would lose it."""
        import dask.array as da

        path = image_store()
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'nuclei')])
        stored = da.from_zarr(str(path / 'labels/nuclei/0'))[0]
        with pytest.raises(FileExistsError, match='still loads its data'):
            write_layers_to_ome_zarr(
                str(path), [_labels(stored * 3, 'nuclei')], overwrite=True
            )
        write_layers_to_ome_zarr(str(path), [_labels(stored * 3, 'tripled')])
        _, first, second = nImage(path).get_layer_data_tuples()
        np.testing.assert_array_equal(np.asarray(first[0]), mask)
        np.testing.assert_array_equal(np.asarray(second[0]), mask * 3)

    @pytest.mark.parametrize(
        ('change', 'message'),
        [
            ({'data': np.s_[:, :16]}, 'same axes and shape'),
            ({'data': np.s_[0], 'scale': (0.5, 0.5)}, 'same axes and shape'),
            ({'axis_labels': ('T', 'Y', 'X')}, 'same axes and shape'),
            ({'scale': (1.0, 0.5, 0.5)}, 'same scale'),
        ],
        ids=['shape', '2D slice', 'axes', 'scale'],
    )
    def test_labels_that_do_not_fit(
        self,
        image_store: ImageStore,
        mask: np.ndarray,
        change: dict[str, Any],
        message: str,
    ) -> None:
        path = image_store()
        before = _all_files(path)
        attrs: dict[str, Any] = {
            'scale': (2.0, 0.5, 0.5),
            'axis_labels': 'ZYX',
            **change,
        }
        data = mask[attrs.pop('data', ...)]
        attrs['axis_labels'] = tuple(attrs['axis_labels'])[-data.ndim :]
        attrs['units'] = None
        with pytest.raises(
            SaveNormalizationError, match=f"^Labels 'nuclei' .* {message}"
        ):
            write_layers_to_ome_zarr(
                str(path), [_labels(data, 'nuclei', **attrs)], overwrite=True
            )
        assert _all_files(path) == before

    def test_scale_may_be_rounded(
        self, image_store: ImageStore, mask: np.ndarray
    ) -> None:
        path = image_store()
        write_layers_to_ome_zarr(
            str(path), [_labels(mask, 'nuclei', scale=(2.0, 0.50001, 0.5))]
        )
        kwargs = nImage(path).get_layer_data_tuples()[1][1]
        assert kwargs['scale'] == (2.0, 0.5, 0.5)

    @pytest.mark.parametrize('has_labels', [False, True])
    @pytest.mark.parametrize('step', ['write', 'move', 'list', 'consolidate'])
    def test_a_failure_leaves_the_store_as_it_was(
        self,
        image_store: ImageStore,
        mask: np.ndarray,
        monkeypatch: pytest.MonkeyPatch,
        tmp_path: Path,
        has_labels: bool,
        step: str,
    ) -> None:
        import dask.array as da

        def fail(*args: Any, **kwargs: Any) -> NoReturn:
            raise OSError('disk full')

        path = image_store()
        layers = [_labels(mask * 3, 'nuclei'), _labels(mask, 'other')]
        if has_labels:
            write_layers_to_ome_zarr(str(path), layers[:1])
        zarr.consolidate_metadata(str(path))
        before = _all_files(path)

        if step == 'write':
            bad = da.from_array(mask).map_blocks(
                fail, dtype=mask.dtype, meta=np.empty((0, 0, 0), mask.dtype)
            )
            layers[1] = _labels(bad, 'other')
        elif step == 'consolidate':
            monkeypatch.setattr(zarr, 'consolidate_metadata', fail)
        else:
            rename, last = Path.rename, 'other' if step == 'move' else None

            def fail_at(self: Path, target: Path) -> Path:
                if self.parent.name == 'new' and (
                    self.name == last if last else self.is_file()
                ):
                    fail()
                if self.name == 'new' and not has_labels:
                    fail()
                return rename(self, target)

            monkeypatch.setattr(Path, 'rename', fail_at)

        with pytest.raises(OSError, match='disk full'):
            write_layers_to_ome_zarr(str(path), layers, overwrite=True)
        assert _all_files(path) == before
        assert [p.name for p in tmp_path.iterdir()] == ['a.ome.zarr']

    def test_a_store_that_cannot_be_changed(
        self,
        image_store: ImageStore,
        mask: np.ndarray,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def fail(self: Path, target: Path) -> NoReturn:
            raise PermissionError('denied')

        path = image_store()
        monkeypatch.setattr(Path, 'rename', fail)
        with pytest.raises(PermissionError, match='^Read-only or in use'):
            write_layers_to_ome_zarr(str(path), [_labels(mask, 'nuclei')])

    def test_one_image_of_several(
        self, image_store: ImageStore, mask: np.ndarray
    ) -> None:
        from bioio_ome_zarr import Reader

        path = image_store(name='several.zarr/0')
        zarr_format: Any = zarr.open_group(str(path)).metadata.zarr_format
        attrs: dict[str, Any] = {'bioformats2raw.layout': 3}
        zarr.open_group(
            str(path.parent),
            mode='a',
            zarr_format=zarr_format,
            attributes=attrs if zarr_format == 2 else {'ome': attrs},
        )
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'nuclei')])
        # nImage only recognizes a path that ends in .zarr.
        layers = nImage(path, reader=Reader).get_layer_data_tuples()
        assert [kind for _, _, kind in layers] == ['image', 'labels']
        assert not list(path.parent.glob('.*.tmp'))

    @pytest.mark.parametrize('version', [None, '0.1', '0.3', '0.6'])
    def test_other_versions_are_refused(
        self, image_store: ImageStore, mask: np.ndarray, version: str | None
    ) -> None:
        path = image_store()
        root: Any = zarr.open_group(str(path), mode='r+')
        attrs = root.attrs.asdict()
        holder = attrs.get('ome') or attrs['multiscales'][0]
        holder['version'] = version
        root.attrs.put(attrs)
        before = _all_files(path)
        with pytest.raises(
            SaveNormalizationError, match='^Labels can only be added to'
        ):
            write_layers_to_ome_zarr(str(path), [_labels(mask, 'nuclei')])
        assert _all_files(path) == before

    def test_image_and_labels_still_replace_the_store(
        self, image_store: ImageStore, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = image_store()
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'old')])
        write_layers_to_ome_zarr(
            str(path),
            [_image(stack, 'DAPI'), _labels(mask, 'new')],
            overwrite=True,
        )
        root: Any = zarr.open_group(str(path), mode='r')
        assert _ome(root['labels'])['labels'] == ['new']


class TestSavingInsideAStore:
    """A save dialog opens the folder of a store instead of choosing it."""

    @pytest.mark.parametrize(
        'folder', ['.', '0', 'labels', 'labels/old', 'labels/old/0']
    )
    def test_labels_are_added_to_the_image(
        self,
        image_store: ImageStore,
        stack: np.ndarray,
        mask: np.ndarray,
        folder: str,
    ) -> None:
        path = image_store()
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'old')])
        before = _hashes(path)
        typed = path / folder / 'typed.ome.zarr'

        written = napari_write_ome_zarr(
            str(typed), [_labels(mask * 3, 'nuclei')]
        )

        assert written == [str(path)]
        assert not typed.exists()
        assert _hashes(path) == before
        yaozarrs.validate_zarr_store(str(path))
        _, old, new = nImage(path).get_layer_data_tuples()
        np.testing.assert_array_equal(np.asarray(old[0]), mask)
        np.testing.assert_array_equal(np.asarray(new[0]), mask * 3)
        assert new[1]['name'].startswith('nuclei')

    def test_one_image_of_several(
        self,
        image_store: ImageStore,
        mask: np.ndarray,
    ) -> None:
        path = image_store(name='several.zarr/0')
        root = path.parent
        zarr_format = zarr.open_group(str(path)).metadata.zarr_format
        zarr.open_group(
            str(root),
            mode='a',
            zarr_format=zarr_format,
            attributes={'bioformats2raw.layout': 3},
        )
        layer = _labels(mask, 'nuclei')

        with pytest.raises(FileExistsError, match='^Save labels in the fold'):
            napari_write_ome_zarr(str(root / 'x.ome.zarr'), [layer])
        assert not (root / 'x.ome.zarr').exists()

        written = napari_write_ome_zarr(str(path / 'x.ome.zarr'), [layer])
        assert written == [str(path)]
        assert (path / 'labels' / 'nuclei').is_dir()

    def test_images_are_refused(
        self,
        image_store: ImageStore,
        stack: np.ndarray,
        mask: np.ndarray,
    ) -> None:
        path = image_store()
        before = _all_files(path)
        layers = [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        with pytest.raises(FileExistsError, match='^Save only the labels'):
            napari_write_ome_zarr(str(path / 'x.ome.zarr'), layers)
        assert _all_files(path) == before

    def test_labels_are_refused_without_an_image(
        self,
        tmp_path: Path,
        mask: np.ndarray,
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        layer = _labels(mask, 'nuclei')
        write_layers_to_ome_zarr(str(path), [layer])
        before = _all_files(path)
        with pytest.raises(FileExistsError, match='^Save it in another fold'):
            napari_write_ome_zarr(str(path / 'x.ome.zarr'), [layer])
        assert _all_files(path) == before


class TestAxes:
    def test_time_comes_before_channel(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        """NGFF: time first, then channel, then space."""
        path = tmp_path / 't.ome.zarr'
        attrs = {
            'scale': (3.0, 0.5, 0.5),
            'axis_labels': ('T', 'Y', 'X'),
            'units': ('second', UM, UM),
        }
        other = stack[::-1].copy()
        write_layers_to_ome_zarr(
            str(path),
            [_image(stack, 'a', **attrs), _image(other, 'b', **attrs)],
        )
        ome: Any = zarr.open_group(str(path), mode='r').attrs['ome']
        axes = ome['multiscales'][0]['axes']
        assert [ax['name'] for ax in axes] == ['t', 'c', 'y', 'x']
        img = nImage(path)
        assert img.layer_attrs.axis_labels == ('T', 'Y', 'X')
        assert img.layer_attrs.scale == (3.0, 0.5, 0.5)
        layers = img.get_layer_data_tuples()
        np.testing.assert_array_equal(_level0(layers[0][0]), stack)
        np.testing.assert_array_equal(_level0(layers[1][0]), other)

    def test_only_some_axes_named(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'a', axis_labels=('-3', 'y', 'x'))]
        )
        assert nImage(path).layer_attrs.axis_labels == ('Z', 'Y', 'X')

    @pytest.mark.parametrize(
        'names',
        [('C', 'Y', 'X'), ('plane', 'row', 'col'), ('Z', 'T', 'X')],
    )
    def test_axes_ngff_cannot_hold_are_refused(
        self, tmp_path: Path, stack: np.ndarray, names: tuple[str, ...]
    ) -> None:
        with pytest.raises(SaveNormalizationError, match='axes'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [_image(stack, 'a', axis_labels=names)],
            )


class TestStacking:
    def test_images_must_share_a_shape(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        with pytest.raises(SaveNormalizationError, match='share shape'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [_image(stack, 'a'), _image(stack[:, :16], 'b')],
            )

    def test_images_must_share_every_level_shape(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        half, quarter = stack[:, ::2, ::2], stack[:, ::4, ::4]
        with pytest.raises(SaveNormalizationError, match='shape of every'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [_image([stack, half], 'a'), _image([stack, quarter], 'b')],
            )

    def test_dtypes_with_no_exact_common_type_are_refused(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        with pytest.raises(SaveNormalizationError, match='int64'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [
                    _image(stack.astype('int64'), 'a'),
                    _image(stack.astype('uint64'), 'b'),
                ],
            )


class TestLabelNames:
    def test_names_a_folder_cannot_have(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'a'), _labels(mask, 'cells: 1/2?')]
        )
        assert [p.name for p in (path / 'labels').iterdir() if p.is_dir()] == [
            'cells_ 1_2_'
        ]
        assert _kinds(path) == ['image', 'labels']

    def test_names_that_differ_only_by_case(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path),
            [
                _image(stack, 'a'),
                _labels(mask, 'Cells'),
                _labels(mask * 3, 'cells'),
            ],
        )
        labels = nImage(path).get_layer_data_tuples()[1:]
        assert [_level0(data).max() for data, _, _ in labels] == [2, 6]

    def test_saving_reopened_layers_keeps_the_short_names(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        first, second = tmp_path / 'a.ome.zarr', tmp_path / 'b.ome.zarr'
        write_layers_to_ome_zarr(
            str(first), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        write_layers_to_ome_zarr(
            str(second),
            nImage(first).get_layer_data_tuples(),
        )
        assert list(nImage(second).channel_names) == ['DAPI']
        root: Any = zarr.open_group(str(second), mode='r')
        assert root['labels'].attrs['ome']['labels'] == ['nuclei']


class TestDisplay:
    def _back(
        self, path: Path, *layers: FullLayerDataTuple
    ) -> list[dict[str, Any]]:
        write_layers_to_ome_zarr(str(path), list(layers))
        return [kw for _, kw, _ in nImage(path).get_layer_data_tuples()]

    def test_float_contrast_limits(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        data = stack.astype('float32')
        (kw,) = self._back(
            tmp_path / 'a.ome.zarr',
            _image(data, 'a', contrast_limits=(10.0, 500.0)),
        )
        assert kw['contrast_limits'] == (10.0, 500.0)

    def test_float_with_no_contrast_limits_leaves_them_to_napari(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        (kw,) = self._back(
            tmp_path / 'a.ome.zarr', _image(stack.astype('float32'), 'a')
        )
        assert 'contrast_limits' not in kw

    def test_two_channels_of_one_colour(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        kws = self._back(
            tmp_path / 'a.ome.zarr',
            _image(stack, 'a', colormap='red'),
            _image(stack, 'b', colormap='red'),
        )
        assert [kw['colormap'] for kw in kws] == ['#ff0000', '#ff0000']

    def test_an_inverted_colormap_is_not_all_black(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        (kw,) = self._back(
            tmp_path / 'a.ome.zarr', _image(stack, 'a', colormap='gray_r')
        )
        assert kw['colormap'] == 'gray'

    def test_a_moved_layer_warns(
        self,
        tmp_path: Path,
        stack: np.ndarray,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        write_layers_to_ome_zarr(
            str(tmp_path / 'a.ome.zarr'),
            [_image(stack, 'a', translate=(0, 5, 5))],
        )
        assert 'translate' in caplog.text

    def test_a_plain_napari_layer_does_not_warn(
        self,
        tmp_path: Path,
        stack: np.ndarray,
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        layers_mod = pytest.importorskip('napari.layers')
        layer = layers_mod.Image(stack, name='a', scale=(2, 1, 1))
        write_layers_to_ome_zarr(
            str(tmp_path / 'a.ome.zarr'), [layer.as_layer_data_tuple()]
        )
        assert 'not saved' not in caplog.text


class TestNapariReopened:
    def test_multiscale_layer(self, tmp_path: Path, stack: np.ndarray) -> None:
        """napari wraps multiscale data in its own sequence type."""
        layers_mod = pytest.importorskip('napari.layers')
        path = tmp_path / 'a.ome.zarr'
        layer = layers_mod.Image(
            [stack, stack[:, ::2, ::2]], name='a', multiscale=True
        )
        write_layers_to_ome_zarr(str(path), [layer.as_layer_data_tuple()])
        data = nImage(path).get_layer_data_tuples()[0][0]
        assert [tuple(d.shape) for d in data] == [(4, 32, 32), (4, 16, 16)]
        np.testing.assert_array_equal(np.asarray(data[0]), stack)

    def test_a_layer_never_shown_has_no_contrast_to_save(
        self, tmp_path: Path, stack: np.ndarray
    ) -> None:
        layers_mod = pytest.importorskip('napari.layers')
        path = tmp_path / 'a.ome.zarr'
        layer = layers_mod.Image(
            [stack, stack[:, ::2, ::2]],
            name='a',
            multiscale=True,
            visible=False,
        )
        write_layers_to_ome_zarr(str(path), [layer.as_layer_data_tuple()])
        kwargs = nImage(path).get_layer_data_tuples()[0][1]
        assert kwargs.get('contrast_limits') is None

    def test_reopened_labels_can_be_painted(
        self, tmp_path: Path, stack: np.ndarray, mask: np.ndarray
    ) -> None:
        layers_mod = pytest.importorskip('napari.layers')
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'a'), _labels(mask, 'nuclei')]
        )
        labels = layers_mod.Layer.create(
            *nImage(path).get_layer_data_tuples()[1]
        )
        labels.data_setitem((np.array([1]), np.array([0]), np.array([0])), 7)
        assert labels.data[1, 0, 0] == 7


def test_levels_are_kept_and_labels_line_up(tmp_path: Path) -> None:
    """A layer's own levels are saved; labels are sampled at pixel centers.

    With an odd size and several chunks, blocks that are scaled one by one
    drift from where they belong.
    """
    shapes = [(2501, 1303), (1251, 652), (626, 326)]
    levels = [np.full(s, i + 1, dtype='uint8') for i, s in enumerate(shapes)]
    columns = np.broadcast_to(np.arange(1303, dtype='uint16'), shapes[0])
    path = tmp_path / 'a.ome.zarr'

    write_layers_to_ome_zarr(
        str(path),
        [
            (levels, {'name': 'DAPI'}, 'image'),
            (da.from_array(columns, chunks=500), {'name': 'x'}, 'labels'),
        ],
    )

    root: Any = zarr.open_group(str(path), mode='r')
    for i, (_, cols) in enumerate(shapes):
        assert (root[str(i)][0] == i + 1).all()
        saved = root[f'labels/x/{i}'][:]
        centers = (np.arange(cols) + 0.5) * 1303 / cols - 0.5
        assert abs(saved - centers).max() <= 0.5


class TestSmallerLevels:
    """A large image with one level is saved with smaller ones."""

    @staticmethod
    def _shapes(path: Path) -> list[tuple[int, ...]]:
        root: Any = zarr.open_group(str(path), mode='r')
        return [root[key].shape for key in sorted(root.array_keys())]

    @pytest.mark.parametrize(
        ('shape', 'expected'),
        [
            ((2048, 2048), [(2048, 2048)]),
            ((2049, 100), [(2049, 100), (1024, 50)]),
            ((101, 4200), [(101, 4200), (50, 2100), (25, 1050), (12, 525)]),
            ((1, 3000), [(1, 3000)]),
            (
                (3, 2, 30, 2050),
                [(3, 2, 30, 2050), (3, 2, 15, 1025), (3, 2, 7, 512)],
            ),
        ],
    )
    def test_only_y_and_x_of_large_images(
        self,
        tmp_path: Path,
        shape: tuple[int, ...],
        expected: list[tuple[int, ...]],
    ) -> None:
        path = tmp_path / 'a.ome.zarr'
        data = np.zeros(shape, dtype='uint8')
        write_layers_to_ome_zarr(str(path), [(data, {'name': 'a'}, 'image')])

        c = 1 if len(shape) == 4 else 0
        saved = [(*s[:c], *s[c + 1 :]) for s in self._shapes(path)]
        assert saved == expected

    @pytest.mark.parametrize('dtype', ['uint8', 'uint16', 'int32', 'float32'])
    def test_pixels_are_averaged(self, tmp_path: Path, dtype: str) -> None:
        """Also with an odd size and chunks that don't line up."""
        data = np.random.default_rng(0).integers(0, 255, (2051, 65))
        data = data.astype(dtype)
        path = tmp_path / 'a.ome.zarr'
        lazy = da.from_array(data, chunks=(333, 21))
        write_layers_to_ome_zarr(str(path), [(lazy, {'name': 'a'}, 'image')])

        blocks = data[:2050, :64].reshape(1025, 2, 32, 2).mean(axis=(1, 3))
        if dtype != 'float32':
            blocks = np.rint(blocks)
        root: Any = zarr.open_group(str(path), mode='r')
        saved = root['1'][0]
        assert saved.dtype == dtype
        np.testing.assert_array_equal(saved, blocks.astype(dtype))

    def test_levels_say_where_their_pixels_are(self, tmp_path: Path) -> None:
        """Averaging moves the centers, so without it a spot moves too."""
        image = np.zeros((4096, 64), dtype='float32')
        image[2000:2008] = 1  # centered on 2003.5
        labels = (image > 0).astype('uint8')
        path = tmp_path / 'a.ome.zarr'
        scale = {'scale': (0.5, 0.5)}
        write_layers_to_ome_zarr(
            str(path),
            [
                (image, {'name': 'a', **scale}, 'image'),
                (labels, {'name': 'x', **scale}, 'labels'),
            ],
        )

        yaozarrs.validate_zarr_store(str(path))
        root: Any = zarr.open_group(str(path), mode='r')
        for group in (root, root['labels/x']):
            (multiscale,) = group.attrs['ome']['multiscales']
            assert len(multiscale['datasets']) == 3
            for dataset in multiscale['datasets']:
                level = group[dataset['path']][:]
                rows = np.nonzero(level)[-2]
                at = rows.mean()
                for step in dataset['coordinateTransformations']:
                    if step['type'] == 'scale':
                        at = at * step['scale'][-2]
                    else:
                        at = at + step['translation'][-2]
                assert at == 2003.5 * 0.5
        for _, kwargs, _ in nImage(path).get_layer_data_tuples():
            assert kwargs['scale'] == (0.5, 0.5)

    def test_labels_get_no_new_values_and_stay_paintable(
        self, tmp_path: Path
    ) -> None:
        image = np.zeros((2100, 60), dtype='uint16')
        labels = np.zeros((2100, 60), dtype='int32')
        labels[:, 30:] = 70000
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path),
            [
                (image, {'name': 'a'}, 'image'),
                (labels, {'name': 'x'}, 'labels'),
            ],
        )

        group: Any = zarr.open_group(str(path), mode='r')['labels/x']
        assert sorted(group.array_keys()) == ['0', '1', '2']
        for key in ('1', '2'):
            assert set(np.unique(group[key][:])) == {0, 70000}
        opened, reopened = nImage(path).get_layer_data_tuples()
        assert len(opened[0]) == 3
        assert isinstance(reopened[0], np.ndarray)
        np.testing.assert_array_equal(reopened[0], labels)

    def test_labels_alone_keep_one_level(self, tmp_path: Path) -> None:
        """With more, napari couldn't paint on them."""
        path = tmp_path / 'a.ome.zarr'
        labels = np.ones((2100, 60), dtype='int32')
        write_layers_to_ome_zarr(
            str(path), [(labels, {'name': 'x'}, 'labels')]
        )
        assert len(self._shapes(path)) == 1
