"""Writing napari layers to OME-Zarr, and reading them back as the same layers.

Every test that writes also reads the store back with ``nImage``: the
round trip is the contract.
"""

from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest

zarr = pytest.importorskip('zarr')

from ndevio import nImage, write_layers_to_ome_zarr  # noqa: E402
from ndevio._save_normalize import SaveNormalizationError  # noqa: E402

UM = 'micrometer'


def _image(data, name, **attrs):
    base = {
        'name': name,
        'scale': (2.0, 0.5, 0.5),
        'axis_labels': ('Z', 'Y', 'X'),
        'units': (UM, UM, UM),
    }
    return (data, {**base, **attrs}, 'image')


def _labels(data, name, **attrs):
    data_, attrs_, _ = _image(data, name, **attrs)
    return (data_, attrs_, 'labels')


@pytest.fixture
def stack():
    rng = np.random.default_rng(0)
    return rng.integers(0, 4000, (4, 32, 32), dtype=np.uint16)


@pytest.fixture
def mask():
    lab = np.zeros((4, 32, 32), dtype=np.uint32)
    lab[:, 4:10, 4:10] = 1
    lab[:, 20:30, 20:30] = 2
    return lab


def _level0(data):
    """Level 0 of layer data, which nImage gives as a list of levels."""
    return np.asarray(data[0] if isinstance(data, list) else data)


def _kinds(path):
    return [kind for _, _, kind in nImage(path).get_layer_data_tuples()]


class TestStoreLayout:
    def test_is_ngff_05_on_zarr_v3(self, tmp_path, stack):
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_image(stack, 'DAPI')])
        meta = json.loads((path / 'zarr.json').read_text())
        assert meta['zarr_format'] == 3
        assert meta['attributes']['ome']['version'] == '0.5'

    def test_labels_group_follows_the_image_label_spec(
        self, tmp_path, stack, mask
    ):
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        root = zarr.open_group(str(path), mode='r')
        assert root['labels'].attrs['ome'] == {
            'version': '0.5',
            'labels': ['nuclei'],
        }
        ome = root['labels/nuclei'].attrs['ome']
        assert ome['image-label']['source'] == {'image': '../../'}
        assert 'multiscales' in ome
        assert 'omero' not in ome
        assert 'ndevio' not in root.attrs

    def test_overwrites_an_existing_store(self, tmp_path, stack, mask):
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        write_layers_to_ome_zarr(str(path), [_image(stack, 'GFP')])
        assert _kinds(path) == ['image']
        assert not (path / 'labels').exists()


class TestImageRoundTrip:
    def test_names_scale_units_and_data(self, tmp_path, stack):
        path = tmp_path / 'a.ome.zarr'
        other = stack[::-1].copy()
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _image(other, 'GFP')]
        )
        img = nImage(path)
        assert list(img.channel_names) == ['DAPI', 'GFP']
        assert img.layer_scale == (2.0, 0.5, 0.5)
        assert [str(u) for u in img.layer_units] == [UM] * 3
        layers = img.get_layer_data_tuples()
        np.testing.assert_array_equal(_level0(layers[0][0]), stack)
        np.testing.assert_array_equal(_level0(layers[1][0]), other)

    def test_colour_contrast_and_visibility(self, tmp_path, stack):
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

    def test_multiscale_keeps_its_levels(self, tmp_path, stack):
        path = tmp_path / 'a.ome.zarr'
        levels = [stack, stack[:, ::2, ::2], stack[:, ::4, ::4]]
        write_layers_to_ome_zarr(str(path), [_image(levels, 'DAPI')])
        data = nImage(path).get_layer_data_tuples()[0][0]
        assert [tuple(level.shape) for level in data] == [
            (4, 32, 32),
            (4, 16, 16),
            (4, 8, 8),
        ]

    def test_rgb_splits_to_red_green_blue_channels(self, tmp_path):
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

    def test_napari_placeholder_axes_and_pixel_units(self, tmp_path, stack):
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path),
            [
                (
                    stack,
                    {
                        'name': 'raw',
                        'axis_labels': ('-3', '-2', '-1'),
                        'units': ('pixel', 'pixel', 'pixel'),
                    },
                    'image',
                )
            ],
        )
        img = nImage(path)
        assert img.layer_axis_labels == ('Z', 'Y', 'X')
        assert img.layer_units == (None, None, None)


class TestLabelsRoundTrip:
    def test_image_and_labels_reopen_as_image_and_labels(
        self, tmp_path, stack, mask
    ):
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

    def test_labels_get_the_image_pyramid(self, tmp_path, stack, mask):
        path = tmp_path / 'a.ome.zarr'
        levels = [stack, stack[:, ::2, ::2]]
        write_layers_to_ome_zarr(
            str(path), [_image(levels, 'DAPI'), _labels(mask, 'nuclei')]
        )
        data = nImage(path).get_layer_data_tuples()[-1][0]
        assert [tuple(level.shape) for level in data] == [
            (4, 32, 32),
            (4, 16, 16),
        ]
        # Nearest-neighbour: the coarse level holds only real label values.
        assert set(np.unique(np.asarray(data[1]))) <= {0, 1, 2}

    def test_direct_label_colours(self, tmp_path, stack, mask):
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

    def test_labels_alone_reopen_as_labels(self, tmp_path, mask):
        path = tmp_path / 'labels.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'manual')])
        assert _kinds(path) == ['labels']

    def test_caller_override_beats_the_recorded_type(self, tmp_path, mask):
        path = tmp_path / 'labels.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_labels(mask, 'manual')])
        tuples = nImage(path).get_layer_data_tuples(layer_type='image')
        assert [kind for _, _, kind in tuples] == ['image']

    def test_labels_must_share_the_image_grid(self, tmp_path, stack, mask):
        with pytest.raises(
            SaveNormalizationError, match='same axes and shape'
        ):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [_image(stack, 'DAPI'), _labels(mask[:, :16], 'nuclei')],
            )


class TestNapariLayers:
    """Layers as napari hands them to a writer: ``as_layer_data_tuple()``."""

    def test_napari_layer_state_round_trips(self, tmp_path, stack, mask):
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


def test_viewer_save_and_reopen(make_napari_viewer, tmp_path, stack, mask):
    """Save from a viewer with napari's own save, open it again."""
    viewer = make_napari_viewer()
    viewer.add_image(
        stack, name='DAPI', colormap='cyan', contrast_limits=(50, 1500)
    )
    painted = viewer.add_labels(mask, name='nuclei')

    path = tmp_path / 'session.ome.zarr'
    written = viewer.layers.save(str(path), plugin='ndevio')
    assert written == [str(path)]

    viewer.layers.clear()
    viewer.open(str(path), plugin='ndevio')
    assert [type(layer).__name__ for layer in viewer.layers] == [
        'Image',
        'Labels',
    ]
    image, labels = viewer.layers
    assert image.colormap.name == 'cyan'
    assert tuple(image.contrast_limits) == (50, 1500)
    assert labels.name.startswith('nuclei')
    np.testing.assert_array_equal(np.asarray(labels.data), painted.data)


class TestReplacingAStore:
    """Saving over a store must never lose what was asked to be saved."""

    def test_layers_that_read_from_the_store_being_replaced(
        self, tmp_path, stack, mask
    ):
        path = tmp_path / 'a.ome.zarr'
        levels = [stack, stack[:, ::2, ::2]]
        write_layers_to_ome_zarr(
            str(path), [_image(levels, 'DAPI'), _labels(mask, 'nuclei')]
        )
        # Multiscale layers read the store lazily, from the path written to.
        write_layers_to_ome_zarr(
            str(path), nImage(path).get_layer_data_tuples()
        )
        image, labels = nImage(path).get_layer_data_tuples()
        np.testing.assert_array_equal(_level0(image[0]), stack)
        np.testing.assert_array_equal(_level0(labels[0]), mask)

    def test_a_failed_save_leaves_the_old_store(self, tmp_path, stack):
        import dask.array as da

        def fail(block):
            raise RuntimeError('disk on fire')

        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(str(path), [_image(stack, 'DAPI')])
        bad = da.from_array(stack).map_blocks(
            fail, dtype=stack.dtype, meta=np.empty((0, 0, 0), stack.dtype)
        )
        with pytest.raises(RuntimeError, match='disk on fire'):
            write_layers_to_ome_zarr(str(path), [_image(bad, 'GFP')])
        img = nImage(path)
        assert list(img.channel_names) == ['DAPI']
        np.testing.assert_array_equal(_level0(img.layer_data), stack)
        assert [p.name for p in tmp_path.iterdir()] == ['a.ome.zarr']

    def test_a_folder_that_is_not_zarr_is_not_replaced(self, tmp_path, stack):
        path = tmp_path / 'mine.zarr'
        path.mkdir()
        (path / 'notes.txt').write_text('keep me')
        with pytest.raises(FileExistsError, match='not a Zarr store'):
            write_layers_to_ome_zarr(str(path), [_image(stack, 'DAPI')])
        assert (path / 'notes.txt').read_text() == 'keep me'

    def test_remote_destinations_are_refused(self, stack):
        with pytest.raises(ValueError, match='local'):
            write_layers_to_ome_zarr(
                's3://bucket/a.ome.zarr', [_image(stack, 'DAPI')]
            )


class TestAxes:
    def test_time_comes_before_channel(self, tmp_path, stack):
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
        ome = zarr.open_group(str(path), mode='r').attrs['ome']
        axes = ome['multiscales'][0]['axes']
        assert [ax['name'] for ax in axes] == ['t', 'c', 'y', 'x']
        img = nImage(path)
        assert img.layer_axis_labels == ('T', 'Y', 'X')
        assert img.layer_scale == (3.0, 0.5, 0.5)
        layers = img.get_layer_data_tuples()
        np.testing.assert_array_equal(_level0(layers[0][0]), stack)
        np.testing.assert_array_equal(_level0(layers[1][0]), other)

    def test_only_some_axes_named(self, tmp_path, stack):
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'a', axis_labels=('-3', 'y', 'x'))]
        )
        assert nImage(path).layer_axis_labels == ('Z', 'Y', 'X')

    @pytest.mark.parametrize(
        'names',
        [('C', 'Y', 'X'), ('plane', 'row', 'col'), ('Z', 'T', 'X')],
    )
    def test_axes_ngff_cannot_hold_are_refused(self, tmp_path, stack, names):
        with pytest.raises(SaveNormalizationError, match='axes'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [_image(stack, 'a', axis_labels=names)],
            )


class TestStacking:
    def test_images_must_share_a_shape(self, tmp_path, stack):
        with pytest.raises(SaveNormalizationError, match='share shape'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [_image(stack, 'a'), _image(stack[:, :16], 'b')],
            )

    def test_dtypes_with_no_exact_common_type_are_refused(
        self, tmp_path, stack
    ):
        with pytest.raises(SaveNormalizationError, match='int64'):
            write_layers_to_ome_zarr(
                str(tmp_path / 'a.ome.zarr'),
                [
                    _image(stack.astype('int64'), 'a'),
                    _image(stack.astype('uint64'), 'b'),
                ],
            )


class TestLabelNames:
    def test_names_a_folder_cannot_have(self, tmp_path, stack, mask):
        path = tmp_path / 'a.ome.zarr'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'a'), _labels(mask, 'cells: 1/2?')]
        )
        assert [p.name for p in (path / 'labels').iterdir() if p.is_dir()] == [
            'cells_ 1_2_'
        ]
        assert _kinds(path) == ['image', 'labels']

    def test_names_that_differ_only_by_case(self, tmp_path, stack, mask):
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
        self, tmp_path, stack, mask
    ):
        first, second = tmp_path / 'a.ome.zarr', tmp_path / 'b.ome.zarr'
        write_layers_to_ome_zarr(
            str(first), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        write_layers_to_ome_zarr(
            str(second), nImage(first).get_layer_data_tuples()
        )
        assert list(nImage(second).channel_names) == ['DAPI']
        root = zarr.open_group(str(second), mode='r')
        assert root['labels'].attrs['ome']['labels'] == ['nuclei']


class TestDisplay:
    def _back(self, path, *layers):
        write_layers_to_ome_zarr(str(path), list(layers))
        return [kw for _, kw, _ in nImage(path).get_layer_data_tuples()]

    def test_float_contrast_limits(self, tmp_path, stack):
        data = stack.astype('float32')
        (kw,) = self._back(
            tmp_path / 'a.ome.zarr',
            _image(data, 'a', contrast_limits=(10.0, 500.0)),
        )
        assert kw['contrast_limits'] == (10.0, 500.0)

    def test_float_with_no_contrast_limits_leaves_them_to_napari(
        self, tmp_path, stack
    ):
        (kw,) = self._back(
            tmp_path / 'a.ome.zarr', _image(stack.astype('float32'), 'a')
        )
        assert 'contrast_limits' not in kw

    def test_two_channels_of_one_colour(self, tmp_path, stack):
        kws = self._back(
            tmp_path / 'a.ome.zarr',
            _image(stack, 'a', colormap='red'),
            _image(stack, 'b', colormap='red'),
        )
        assert [kw['colormap'] for kw in kws] == ['#ff0000', '#ff0000']

    def test_an_inverted_colormap_is_not_all_black(self, tmp_path, stack):
        (kw,) = self._back(
            tmp_path / 'a.ome.zarr', _image(stack, 'a', colormap='gray_r')
        )
        assert kw['colormap'] == '#ffffff'

    def test_a_moved_layer_warns(self, tmp_path, stack, caplog):
        write_layers_to_ome_zarr(
            str(tmp_path / 'a.ome.zarr'),
            [_image(stack, 'a', translate=(0, 5, 5))],
        )
        assert 'translate' in caplog.text

    def test_a_plain_napari_layer_does_not_warn(self, tmp_path, stack, caplog):
        layers_mod = pytest.importorskip('napari.layers')
        layer = layers_mod.Image(stack, name='a', scale=(2, 1, 1))
        write_layers_to_ome_zarr(
            str(tmp_path / 'a.ome.zarr'), [layer.as_layer_data_tuple()]
        )
        assert 'not saved' not in caplog.text


class TestNapariReopened:
    def test_multiscale_layer(self, tmp_path, stack):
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
        self, tmp_path, stack
    ):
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

    def test_reopened_labels_can_be_painted(self, tmp_path, stack, mask):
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


class TestOzx:
    """``.ozx``: the same store in one zip file (NGFF RFC-9)."""

    def test_image_and_labels_round_trip(self, tmp_path, stack, mask):
        path = tmp_path / 'a.ozx'
        write_layers_to_ome_zarr(
            str(path),
            [
                _image([stack, stack[:, ::2, ::2]], 'DAPI', colormap='blue'),
                _labels(mask, 'nuclei'),
            ],
        )
        assert path.is_file()
        image, labels = nImage(path).get_layer_data_tuples()
        assert image[1]['colormap'] == '#0000ff'
        assert image[1]['scale'] == (2.0, 0.5, 0.5)
        np.testing.assert_array_equal(_level0(image[0]), stack)
        assert labels[2] == 'labels'
        np.testing.assert_array_equal(_level0(labels[0]), mask)

    def test_zip_layout_follows_rfc_9(self, tmp_path, stack, mask):
        path = tmp_path / 'a.ozx'
        write_layers_to_ome_zarr(
            str(path), [_image(stack, 'DAPI'), _labels(mask, 'nuclei')]
        )
        with zipfile.ZipFile(path) as archive:
            infos = archive.infolist()
            comment = json.loads(archive.comment)
        names = [info.filename for info in infos]
        metadata = [n for n in names if n.endswith('zarr.json')]
        assert names[0] == 'zarr.json'
        assert names[: len(metadata)] == metadata
        depths = [n.count('/') for n in metadata]
        assert depths == sorted(depths)
        assert {info.compress_type for info in infos} == {zipfile.ZIP_STORED}
        assert comment['ome']['version'] == '0.5'
        assert comment['ome']['zipFile']['centralDirectory']['jsonFirst']

    def test_replaces_only_a_file(self, tmp_path, stack):
        path = tmp_path / 'a.ozx'
        path.write_bytes(b'old')
        write_layers_to_ome_zarr(str(path), [_image(stack, 'DAPI')])
        assert list(nImage(path).channel_names) == ['DAPI']

        folder = tmp_path / 'b.ozx'
        folder.mkdir()
        with pytest.raises(FileExistsError):
            write_layers_to_ome_zarr(str(folder), [_image(stack, 'DAPI')])

    def test_napari_offers_it(self):
        from npe2 import PluginManifest

        manifest = PluginManifest.from_distribution('ndevio')
        reader = manifest.contributions.readers[0]
        writer = manifest.contributions.writers[0]
        assert '*.ozx' in reader.filename_patterns
        assert '.ozx' in writer.filename_extensions
