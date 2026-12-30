"""Label images inside an OME-Zarr image open as Labels layers."""

from __future__ import annotations

import numpy as np
import pytest
import zarr
from napari.layers import Layer

from ndevio import nImage

LABELS = np.zeros((4, 16, 16), 'uint32')
LABELS[:, 2:6, 2:6] = 1
LABELS[:, 8:14, 8:14] = 70000


def _write(group, data, dims, *, version, levels=1, whole=1.0, **extra):
    """Write *data* as an OME-Zarr multiscale, Z 2 um and YX 0.5 um."""
    scale = {'z': 2.0, 'y': 0.5, 'x': 0.5}
    datasets = []
    for level in range(levels):
        step = 2**level
        group.create_array(str(level), data=data[..., ::step, ::step])
        sizes = [scale.get(d, 1.0) * (step if d in 'yx' else 1) for d in dims]
        datasets.append(
            {
                'path': str(level),
                'coordinateTransformations': [
                    {'type': 'scale', 'scale': sizes}
                ],
            }
        )
    axes = [
        {'name': d, 'type': 'space', 'unit': 'micrometer'}
        if d in 'zyx'
        else {'name': d, 'type': {'c': 'channel', 't': 'time'}[d]}
        for d in dims
    ]
    multiscale = {
        'version': version,
        'axes': axes,
        'datasets': datasets,
        'coordinateTransformations': [
            {'type': 'scale', 'scale': [whole] * len(dims)}
        ],
    }
    _set_attrs(group, version, multiscales=[multiscale], **extra)


def _set_attrs(group, version, **meta):
    if version == '0.4':
        group.attrs.update(meta)
    else:
        group.attrs['ome'] = {'version': version, **meta}


@pytest.fixture
def make_store(tmp_path):
    """Write a two-channel image, with the label images given by name."""

    def _make(labels, *, dims='zyx', version='0.5', listed=None, **kwargs):
        path = tmp_path / 'cells.ome.zarr'
        root = zarr.open_group(
            path, mode='w', zarr_format=2 if version == '0.4' else 3
        )
        image = np.ones((1, 2, 4, 16, 16), 'uint16')
        _write(root, image, 'tczyx', version=version, **kwargs)
        group = root.create_group('labels')
        _set_attrs(group, version, labels=listed or list(labels))
        for name, (data, extra) in labels.items():
            _write(
                group.create_group(name),
                data,
                dims,
                version=version,
                **kwargs,
                **extra,
            )
        return path

    return _make


def _labels(path):
    tuples = nImage(path).get_layer_data_tuples()
    return [(data, kw) for data, kw, kind in tuples if kind == 'labels']


@pytest.mark.parametrize('version', ['0.4', '0.5'])
def test_labels_line_up_with_the_image(make_store, version):
    path = make_store({'nuclei': (LABELS, {})}, version=version, whole=3.0)

    *images, (data, kwargs, kind) = nImage(path).get_layer_data_tuples()

    assert [k for _, _, k in images] == ['image', 'image']
    assert kind == 'labels'
    assert kwargs['name'].startswith('nuclei :: ')
    np.testing.assert_array_equal(data, LABELS)
    assert kwargs['scale'] == (6.0, 1.5, 1.5)
    for key in ('scale', 'axis_labels', 'units'):
        assert kwargs[key] == images[0][1][key]


def test_size_1_axes_are_dropped_as_in_the_image(make_store):
    path = make_store({'nuclei': (LABELS[None, None], {})}, dims='tczyx')

    ((data, kwargs),) = _labels(path)

    assert data.shape == LABELS.shape
    assert kwargs['axis_labels'] == ('Z', 'Y', 'X')


def test_labels_can_be_painted_when_they_fit_in_memory(make_store):
    """napari can't edit multiscale labels, so only the full size opens."""
    ((data, kwargs),) = _labels(make_store({'nuclei': (LABELS, {})}, levels=2))

    layer = Layer.create(data, kwargs, 'labels')
    layer.data_setitem((np.array([0]), np.array([0]), np.array([0])), 5)

    assert not layer.multiscale
    assert layer.data[0, 0, 0] == 5


def test_big_labels_stay_lazy(make_store, monkeypatch):
    path = make_store({'nuclei': (LABELS, {})}, levels=2)
    monkeypatch.setattr(nImage, '_fits_in_memory', lambda *_: False)

    ((data, _),) = _labels(path)

    assert [level.shape for level in data] == [(4, 16, 16), (4, 8, 8)]
    assert all(hasattr(level, 'dask') for level in data)


def test_remote_labels_stay_lazy(make_store, serve_directory):
    path = make_store({'nuclei': (LABELS, {})}, levels=2)

    ((data, _),) = _labels(f'{serve_directory(path.parent)}/{path.name}')

    assert len(data) == 2
    np.testing.assert_array_equal(data[0].compute(), LABELS)


def test_colors_stored_with_the_labels(make_store):
    colors = [
        {'label-value': 1, 'rgba': [255, 0, 0, 255]},
        {'label-value': 70000},  # rgba is optional
    ]
    path = make_store(
        {'nuclei': (LABELS, {'image-label': {'colors': colors}})}
    )

    ((data, kwargs),) = _labels(path)

    layer = Layer.create(data, kwargs, 'labels')
    np.testing.assert_allclose(layer.get_color(1), (1, 0, 0, 1))
    np.testing.assert_allclose(layer.get_color(70000), (0.5, 0.5, 0.5, 1))


def test_labels_stored_in_one_color_use_the_cycle(make_store):
    """Otherwise labels that touch can't be told apart."""
    gray = [128, 128, 128, 128]
    colors = [
        {'label-value': 0, 'rgba': [0, 0, 0, 0]},
        {'label-value': 1, 'rgba': gray},
        {'label-value': 70000, 'rgba': gray},
    ]
    path = make_store(
        {'nuclei': (LABELS, {'image-label': {'colors': colors}})}
    )

    ((data, kwargs),) = _labels(path)

    layer = Layer.create(data, kwargs, 'labels')
    assert not np.allclose(layer.get_color(1), layer.get_color(70000))


def test_a_bad_label_does_not_stop_the_rest(make_store, caplog):
    path = make_store(
        {
            'cells': (LABELS, {}),
            'floats': (LABELS.astype('float32'), {}),
            'nuclei': (LABELS, {}),
        },
        listed=['nuclei', 'gone', 'floats', 'cells'],
    )

    names = [kw['name'].split(' :: ')[0] for _, kw in _labels(path)]

    assert names == ['nuclei', 'cells']
    assert 'gone' in caplog.text
    assert 'must be integers' in caplog.text
