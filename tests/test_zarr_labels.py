"""Label images inside an OME-Zarr image open as Labels layers."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
import zarr
from napari.layers import Layer

from ndevio import nImage
from ndevio._napari_reader import napari_reader_function
from ndevio.widgets._scene_widget import nImageSceneWidget

if TYPE_CHECKING:
    from napari import Viewer

LABELS = np.zeros((4, 16, 16), 'uint32')
LABELS[:, 2:6, 2:6] = 1
LABELS[:, 8:14, 8:14] = 70000


def _write(
    group: zarr.Group,
    data: np.ndarray,
    dims: str,
    *,
    version: str,
    levels: int = 1,
    whole: float = 1.0,
    **extra: Any,
) -> None:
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


def _set_attrs(group: zarr.Group, version: str, **meta: Any) -> None:
    if version == '0.4':
        group.attrs.update(meta)
    else:
        group.attrs['ome'] = {'version': version, **meta}


@pytest.fixture
def make_store(tmp_path: Path) -> Callable[..., Path]:
    """Write a two-channel image, with the label images given by name."""

    def _make(
        labels: dict[str, tuple[np.ndarray, dict[str, Any]]],
        *,
        dims: str = 'zyx',
        version: str = '0.5',
        listed: list[str] | None = None,
        **kwargs: Any,
    ) -> Path:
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


def _labels(path: Path | str) -> list[tuple[Any, dict[str, Any]]]:
    tuples = nImage(path).get_layer_data_tuples()
    return [(data, kw) for data, kw, kind in tuples if kind == 'labels']


@pytest.mark.parametrize('version', ['0.4', '0.5'])
def test_labels_line_up_with_the_image(
    make_store: Callable[..., Path], version: str
) -> None:
    path = make_store({'nuclei': (LABELS, {})}, version=version, whole=3.0)

    *images, (data, kwargs, kind) = nImage(path).get_layer_data_tuples()

    assert [k for _, _, k in images] == ['image', 'image']
    assert kind == 'labels'
    assert kwargs['name'].startswith('nuclei :: ')
    np.testing.assert_array_equal(data, LABELS)
    assert kwargs['scale'] == (6.0, 1.5, 1.5)
    for key in ('scale', 'axis_labels', 'units'):
        assert kwargs[key] == images[0][1][key]


def test_labels_without_units_take_those_of_the_image(
    make_store: Callable[..., Path],
) -> None:
    """Otherwise napari drops the units of the whole viewer."""
    path = make_store({'nuclei': (LABELS, {})})
    group = zarr.open_group(path / 'labels' / 'nuclei', mode='r+')
    ome: Any = group.attrs['ome']
    for axis in ome['multiscales'][0]['axes']:
        del axis['unit']
    group.attrs['ome'] = ome

    ((_, kwargs),) = _labels(path)

    assert kwargs['units'] == ('micrometer',) * 3


def test_size_1_axes_are_dropped_as_in_the_image(
    make_store: Callable[..., Path],
) -> None:
    path = make_store({'nuclei': (LABELS[None, None], {})}, dims='tczyx')

    ((data, kwargs),) = _labels(path)

    assert data.shape == LABELS.shape
    assert kwargs['axis_labels'] == ('Z', 'Y', 'X')


def test_labels_can_be_painted_when_they_fit_in_memory(
    make_store: Callable[..., Path],
) -> None:
    """napari can't edit multiscale labels, so only the full size opens."""
    ((data, kwargs),) = _labels(make_store({'nuclei': (LABELS, {})}, levels=2))

    layer = Layer.create(data, kwargs, 'labels')
    layer.data_setitem((np.array([0]), np.array([0]), np.array([0])), 5)

    assert not layer.multiscale
    assert layer.data[0, 0, 0] == 5


def test_big_labels_stay_lazy(
    make_store: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    path = make_store({'nuclei': (LABELS, {})}, levels=2)
    monkeypatch.setattr(nImage, '_fits_in_memory', lambda *_: False)

    ((data, _),) = _labels(path)

    assert [level.shape for level in data] == [(4, 16, 16), (4, 8, 8)]
    assert all(hasattr(level, 'dask') for level in data)


def test_remote_labels_stay_lazy(
    make_store: Callable[..., Path], serve_directory: Callable[[Path], str]
) -> None:
    path = make_store({'nuclei': (LABELS, {})}, levels=2)

    ((data, _),) = _labels(f'{serve_directory(path.parent)}/{path.name}')

    assert len(data) == 2
    np.testing.assert_array_equal(data[0].compute(), LABELS)


def test_colors_stored_with_the_labels(
    make_store: Callable[..., Path],
) -> None:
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


def test_the_background_stays_transparent(
    make_store: Callable[..., Path],
) -> None:
    """Otherwise it hides the image under the labels."""
    colors = [
        {'label-value': 0, 'rgba': [0, 0, 0, 255]},
        {'label-value': 1, 'rgba': [255, 0, 0, 255]},
    ]
    path = make_store(
        {'nuclei': (LABELS, {'image-label': {'colors': colors}})}
    )

    ((data, kwargs),) = _labels(path)

    layer = Layer.create(data, kwargs, 'labels')
    np.testing.assert_allclose(layer.colormap.map(0), (0, 0, 0, 0))
    np.testing.assert_allclose(layer.get_color(1), (1, 0, 0, 1))


def test_a_color_for_only_the_background_uses_the_cycle(
    make_store: Callable[..., Path],
) -> None:
    colors = [{'label-value': 0, 'rgba': [0, 0, 0, 255]}]
    path = make_store(
        {'nuclei': (LABELS, {'image-label': {'colors': colors}})}
    )

    ((_, kwargs),) = _labels(path)

    assert 'colormap' not in kwargs


def test_colors_out_of_range_are_ignored(
    make_store: Callable[..., Path],
) -> None:
    colors = [
        {'label-value': 1, 'rgba': [255, 0, 0, 255]},
        {'label-value': 2, 'rgba': [-1, 0, 0, 255]},
        {'label-value': 3, 'rgba': [0, 65535, 0, 255]},
    ]
    path = make_store(
        {'nuclei': (LABELS, {'image-label': {'colors': colors}})}
    )

    ((data, kwargs),) = _labels(path)

    layer = Layer.create(data, kwargs, 'labels')
    np.testing.assert_allclose(layer.get_color(1), (1, 0, 0, 1))
    for value in (2, 3):
        np.testing.assert_allclose(layer.get_color(value), (0.5, 0.5, 0.5, 1))


def test_colors_that_need_numba_say_so_without_it(
    make_store: Callable[..., Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """napari can't draw them, and the labels would not open at all."""
    monkeypatch.setattr('ndevio.utils._zarr_labels.find_spec', lambda _: None)
    colors = [
        {'label-value': 1, 'rgba': [255, 0, 0, 255]},
        {'label-value': 70000, 'rgba': [0, 0, 255, 255]},
    ]
    path = make_store(
        {'nuclei': (LABELS, {'image-label': {'colors': colors}})}
    )
    img = nImage(path)

    data, kwargs, kind = img.get_layer_data_tuples()[-1]

    Layer.create(data, kwargs, kind)
    assert img._notes == ['Install numba to see the stored label colors.']


def test_labels_stored_in_one_color_use_the_cycle(
    make_store: Callable[..., Path],
) -> None:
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


@pytest.fixture
def notifications() -> Iterator[Callable[..., list[str]]]:
    """The messages napari was asked to show, of one severity."""
    from napari.utils.notifications import (
        NotificationSeverity,
        notification_manager,
    )

    with notification_manager:
        notification_manager.records.clear()
        # Warnings from other libraries are recorded too.
        yield lambda severity='info': [
            n.message
            for n in notification_manager.records
            if n.severity == NotificationSeverity(severity)
        ]
        notification_manager.records.clear()


def _one_color() -> dict[str, Any]:
    return {
        'image-label': {
            'colors': [
                {'label-value': value, 'rgba': [128, 128, 128, 128]}
                for value in (1, 70000)
            ]
        }
    }


def test_opening_says_when_labels_are_recolored_or_read_only(
    make_store: Callable[..., Path],
    serve_directory: Callable[[Path], str],
    notifications: Callable[..., list[str]],
) -> None:
    labels = (LABELS, _one_color())
    path = make_store({'nuclei': labels, 'cells': labels}, levels=2)

    napari_reader_function(f'{serve_directory(path.parent)}/{path.name}')

    # Once each, however many label images there are.
    assert notifications() == [
        'Remote multiscale labels are read-only.',
        "Labels stored in one color use napari's colors.",
    ]


def test_opening_ordinary_labels_says_nothing(
    make_store: Callable[..., Path], notifications: Callable[..., list[str]]
) -> None:
    path = make_store({'nuclei': (LABELS, {})}, levels=2)

    napari_reader_function(path)

    assert notifications() == []


def test_scene_widget_says_it_too(
    make_store: Callable[..., Path],
    make_napari_viewer: Callable[..., Viewer],
    notifications: Callable[..., list[str]],
) -> None:
    path = make_store({'nuclei': (LABELS, _one_color())})
    widget = nImageSceneWidget(make_napari_viewer(), path, nImage(path))
    notification_count = len(notifications())

    widget._scene_list_widget.value = widget.scenes[:1]

    (message,) = notifications()[notification_count:]
    assert 'one color' in message


def test_a_bad_label_does_not_stop_the_rest(
    make_store: Callable[..., Path], caplog: pytest.LogCaptureFixture
) -> None:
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


def test_a_damaged_label_does_not_stop_the_rest(
    make_store: Callable[..., Path], caplog: pytest.LogCaptureFixture
) -> None:
    path = make_store({'broken': (LABELS, {}), 'nuclei': (LABELS, {})})
    for chunk in (path / 'labels' / 'broken' / '0' / 'c').rglob('*'):
        if chunk.is_file():
            chunk.write_bytes(b'not a chunk')

    kinds = [kind for _, _, kind in nImage(path).get_layer_data_tuples()]

    assert kinds == ['image', 'image', 'labels']
    assert "Skipping label image 'broken'" in caplog.text


@pytest.mark.parametrize('problem', ['missing', 'damaged'])
def test_opening_warns_once_about_skipped_labels(
    make_store: Callable[..., Path],
    notifications: Callable[..., list[str]],
    problem: str,
) -> None:
    names = ['a', 'b']
    stored = {} if problem == 'missing' else dict.fromkeys(names, (LABELS, {}))
    path = make_store(
        {**stored, 'nuclei': (LABELS, {})}, listed=[*names, 'nuclei']
    )
    for chunk in (path / 'labels').glob('[ab]/0/c/**/*'):
        if chunk.is_file():
            chunk.write_bytes(b'not a chunk')

    layers: list[Any] = napari_reader_function(path)

    assert [kind for _, _, kind in layers] == ['image', 'image', 'labels']
    assert notifications('warning') == [
        'Some labels could not be opened (see the log).'
    ]
