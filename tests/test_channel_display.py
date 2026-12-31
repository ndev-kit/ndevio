"""Layers open with the colours, contrast and visibility the file states."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr
from bioio_ome_tiff.writers import OmeTiffWriter
from napari.layers import Image

from ndevio import nImage
from ndevio._napari_reader import napari_reader_function

CYCLE = ['cyan', 'magenta', 'yellow']
RGB = ['FF0000', '00FF00', '0000FF']


def _window(
    start: float, end: float, low: float = 0, high: float = 65535
) -> dict[str, float]:
    return {'min': low, 'max': high, 'start': start, 'end': end}


@pytest.fixture
def make_store(tmp_path: Path) -> Callable[..., Path]:
    """Write a CYX store with these ``omero`` channels."""

    def _make(
        channels: list[dict[str, Any]] | None,
        *,
        version: str = '0.5',
        levels: int = 1,
        n: int = 3,
        dtype: str = 'uint16',
    ) -> Path:
        path = tmp_path / 'image.ome.zarr'
        root = zarr.open_group(
            path, mode='w', zarr_format=2 if version == '0.4' else 3
        )
        datasets = []
        for level in range(levels):
            size = 16 // 2**level
            root.create_array(
                str(level),
                data=np.arange(n * size * size)
                .reshape(n, size, size)
                .astype(dtype),
            )
            scale = [1.0, 2.0**level, 2.0**level]
            datasets.append(
                {
                    'path': str(level),
                    'coordinateTransformations': [
                        {'type': 'scale', 'scale': scale}
                    ],
                }
            )
        axes = [{'name': 'c', 'type': 'channel'}] + [
            {'name': name, 'type': 'space'} for name in 'yx'
        ]
        meta: dict[str, Any] = {
            'multiscales': [
                {'version': version, 'axes': axes, 'datasets': datasets}
            ]
        }
        if channels is not None:
            meta['omero'] = {'channels': channels}
        if version == '0.4':
            root.attrs.update(meta)
        else:
            root.attrs['ome'] = {'version': version, **meta}
        return path

    return _make


def _layers(path: Path, **kwargs: Any) -> list[dict[str, Any]]:
    return [kw for _, kw, _ in nImage(path).get_layer_data_tuples(**kwargs)]


@pytest.mark.parametrize('version', ['0.4', '0.5'])
def test_zarr_layers_take_what_omero_states(
    make_store: Callable[..., Path], version: str
) -> None:
    channels = [
        {'color': '0000FF', 'window': _window(100, 3000), 'active': True},
        {'color': '00ff00', 'window': _window(200, 2500), 'active': False},
        {'color': 'FF8000', 'window': _window(0, 900), 'active': True},
    ]

    layers = _layers(make_store(channels, version=version))

    assert [kw['colormap'] for kw in layers] == [
        '#0000ff',
        '#00ff00',
        '#ff8000',
    ]
    assert [kw['contrast_limits'] for kw in layers] == [
        (100, 3000),
        (200, 2500),
        (0, 900),
    ]
    assert [kw['visible'] for kw in layers] == [True, False, True]


@pytest.mark.parametrize(
    'channels',
    [
        pytest.param(None, id='no omero'),
        pytest.param(
            [{}, {'color': 'blue'}, {'color': 3, 'window': {}}], id='malformed'
        ),
        pytest.param(
            [{'color': 'FFFFFF', 'window': _window(0, 65535)}] * 3,
            id='writer defaults',
        ),
        pytest.param([], id='no channels listed'),
    ],
)
def test_defaults_apply_when_nothing_was_chosen(
    make_store: Callable[..., Path], channels: list[dict[str, Any]] | None
) -> None:
    layers = _layers(make_store(channels))

    assert [kw['colormap'] for kw in layers] == CYCLE
    assert not any('contrast_limits' in kw for kw in layers)


@pytest.mark.parametrize('levels', [1, 2])
@pytest.mark.parametrize(
    'channels',
    [
        pytest.param(None, id='no omero'),
        pytest.param([{'color': 'FFFFFF'}] * 3, id='all white'),
    ],
)
def test_three_uint8_channels_open_as_a_photo(
    make_store: Callable[..., Path],
    channels: list[dict[str, Any]] | None,
    levels: int,
) -> None:
    path = make_store(channels, dtype='uint8', levels=levels)

    layers = [
        Image(d, **kw) for d, kw, _ in nImage(path).get_layer_data_tuples()
    ]

    assert [layer.colormap.name for layer in layers] == [
        'red',
        'green',
        'blue',
    ]
    # Stretching the channels separately would change the photo's colours.
    assert [tuple(layer.contrast_limits) for layer in layers] == [(0, 255)] * 3


@pytest.mark.parametrize(
    ('channels', 'dtype', 'expected'),
    [
        pytest.param([{}] * 3, 'uint16', CYCLE, id='uint16'),
        pytest.param([{}] * 2, 'uint8', ['magenta', 'green'], id='two'),
        pytest.param([{}] * 4, 'uint8', [*CYCLE, 'blue'], id='four'),
        pytest.param(
            [{}, {'color': '00FF00'}, {}],
            'uint8',
            ['cyan', '#00ff00', 'yellow'],
            id='one stored color',
        ),
    ],
)
def test_other_channels_are_not_a_photo(
    make_store: Callable[..., Path],
    channels: list[dict[str, Any]],
    dtype: str,
    expected: list[str],
) -> None:
    layers = _layers(make_store(channels, n=len(channels), dtype=dtype))

    assert [kw.get('colormap') for kw in layers] == expected


def test_a_labels_channel_is_not_part_of_a_photo(
    make_store: Callable[..., Path],
) -> None:
    channels = [{'label': n} for n in 'abc']

    layers = _layers(
        make_store(channels, dtype='uint8'), channel_types={'c': 'labels'}
    )

    assert [kw.get('colormap') for kw in layers] == ['magenta', 'green', None]


def test_channel_kwargs_win_over_photo_colors(
    make_store: Callable[..., Path],
) -> None:
    channels = [{'label': n} for n in 'abc']

    layers = _layers(
        make_store(channels, dtype='uint8'),
        channel_kwargs={'b': {'colormap': 'magma'}},
    )

    assert [kw['colormap'] for kw in layers] == ['red', 'magma', 'blue']


def test_zarr_colors_may_start_with_a_hash(
    make_store: Callable[..., Path],
) -> None:
    layers = _layers(make_store([{'color': f'#{c}'} for c in RGB]))

    assert [kw['colormap'] for kw in layers] == [
        '#ff0000',
        '#00ff00',
        '#0000ff',
    ]


def test_black_counts_as_no_color(make_store: Callable[..., Path]) -> None:
    """Napari draws black as inverted gray, which hides other channels."""
    channels = [{'color': c} for c in ('000000', '00FF00', '0000FF')]

    layers = _layers(make_store(channels))

    assert [kw['colormap'] for kw in layers] == ['cyan', '#00ff00', '#0000ff']


def test_photo_keeps_its_full_range(make_store: Callable[..., Path]) -> None:
    """Stretching red, green and blue separately changes the colours."""
    photo = [{'color': c, 'window': _window(0, 65535)} for c in RGB]

    layers = _layers(make_store(photo))

    assert [kw['contrast_limits'] for kw in layers] == [(0, 65535)] * 3


@pytest.mark.parametrize(
    ('colors', 'window'),
    [
        pytest.param(RGB, _window(0, 255, 0, 255), id='window of uint8'),
        pytest.param(
            ['0000FF', '00FF00', 'FF0000'], _window(0, 65535), id='not RGB'
        ),
    ],
)
def test_unchosen_window_is_left_to_napari(
    make_store: Callable[..., Path],
    colors: list[str],
    window: dict[str, float],
) -> None:
    channels = [{'color': c, 'window': window} for c in colors]

    layers = _layers(make_store(channels))

    assert not any('contrast_limits' in kw for kw in layers)


@pytest.mark.parametrize(
    ('start', 'end'),
    [
        pytest.param(0, float('inf'), id='infinite'),
        pytest.param(900, 100, id='reversed'),
        pytest.param(100, 100, id='empty'),
    ],
)
def test_unusable_window_is_left_to_napari(
    make_store: Callable[..., Path], start: int, end: float
) -> None:
    channels = [{'color': c, 'window': _window(start, end)} for c in RGB]

    layers = _layers(make_store(channels))

    assert not any('contrast_limits' in kw for kw in layers)


def test_channel_kwargs_win_over_the_file(
    make_store: Callable[..., Path],
) -> None:
    channels = [
        {'label': n, 'color': c} for n, c in zip('abc', RGB, strict=True)
    ]

    layers = _layers(
        make_store(channels), channel_kwargs={'b': {'colormap': 'magma'}}
    )

    assert [kw['colormap'] for kw in layers] == ['#ff0000', 'magma', '#0000ff']


@pytest.mark.parametrize('n', [1, 3])
def test_channel_kwargs_can_be_none(
    make_store: Callable[..., Path], n: int
) -> None:
    channels = [
        {'label': name, 'color': c}
        for name, c in zip('abc'[:n], RGB[:n], strict=True)
    ]

    layers = _layers(make_store(channels, n=n), channel_kwargs={'a': None})

    assert layers[0]['colormap'] == '#ff0000'


@pytest.mark.parametrize('n', [1, 3])
def test_labels_layers_ignore_the_display(
    make_store: Callable[..., Path], n: int
) -> None:
    layers = _layers(
        make_store([{'color': c} for c in RGB[:n]], n=n), layer_type='labels'
    )

    assert not any('colormap' in kw for kw in layers)


def test_multiscale_zarr_without_omero_opens(
    make_store: Callable[..., Path],
) -> None:
    layers = _layers(make_store(None, levels=2))

    assert len({kw['name'] for kw in layers}) == 3


@pytest.mark.parametrize(
    ('colors', 'expected'),
    [
        pytest.param(
            [[0, 0, 255], [0, 255, 0]], ['#0000ff', '#00ff00'], id='stated'
        ),
        pytest.param(None, ['magenta', 'green'], id='not stated'),
        pytest.param([[0, 0, 255]], ['#0000ff'], id='one channel'),
        pytest.param([[255, 255, 255]], ['gray'], id='one white channel'),
        pytest.param(
            [[0, 0, 0], [0, 255, 0]], ['magenta', '#00ff00'], id='black'
        ),
    ],
)
def test_ome_tiff_channel_colors(
    tmp_path: Path, colors: list[list[int]] | None, expected: list[str]
) -> None:
    path = tmp_path / 'image.ome.tiff'
    data = np.zeros((len(expected), 8, 8), 'uint16')
    OmeTiffWriter.save(data, path, dim_order='CYX', channel_colors=colors)

    assert [kw['colormap'] for kw in _layers(path)] == expected


def test_ome_tiff_colors_follow_the_scene(tmp_path: Path) -> None:
    path = tmp_path / 'image.ome.tiff'
    OmeTiffWriter.save(
        [np.zeros((1, 8, 8), 'uint16')] * 2,
        path,
        dim_order=['CYX', 'CYX'],
        channel_colors=[[[255, 0, 0]], [[0, 0, 255]]],
    )
    img = nImage(path)
    img.set_scene(1)

    ((_, kwargs, _),) = img.get_layer_data_tuples()
    assert kwargs['colormap'] == '#0000ff'


def test_opening_says_when_black_is_replaced_or_all_is_hidden(
    make_store: Callable[..., Path],
) -> None:
    channels = [
        {'color': c, 'active': False} for c in ('000000', '00FF00', '0000FF')
    ]
    img = nImage(make_store(channels))

    img.get_layer_data_tuples()

    black, hidden = img._notes
    assert 'stored as black' in black
    assert 'stored as hidden' in hidden


def _two_scenes(tmp_path: Path) -> Path:
    """Only the first scene has a black channel."""
    path = tmp_path / 'scenes.ome.tiff'
    OmeTiffWriter.save(
        [np.ones((1, 8, 8), 'uint16')] * 2,
        path,
        dim_order=['CYX', 'CYX'],
        channel_colors=[[[0, 0, 0]], [[0, 0, 255]]],
    )
    return path


def test_notes_are_about_the_layers_made_last(tmp_path: Path) -> None:
    img = nImage(_two_scenes(tmp_path))
    img.get_layer_data_tuples()
    assert len(img._notes) == 1

    img.set_scene(1)
    img.get_layer_data_tuples()

    assert img._notes == []


def test_opening_all_scenes_keeps_the_notes_of_each(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    shown = []
    monkeypatch.setattr('ndevio._napari_reader._show_notes', shown.extend)

    layers = napari_reader_function(
        _two_scenes(tmp_path), open_all_scenes=True
    )

    assert len(layers) == 2
    (note,) = shown
    assert 'stored as black' in note


def test_opening_says_nothing_about_ordinary_channels(
    make_store: Callable[..., Path],
) -> None:
    channels = [{'color': c, 'active': c != '00FF00'} for c in RGB]
    img = nImage(make_store(channels))

    img.get_layer_data_tuples()

    assert img._notes == []
