"""OME-Zarr 0.6 keeps its axes and scale somewhere else than 0.5."""

from __future__ import annotations

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import zarr

from ndevio import nImage

PIXEL = {'z': 2.0, 'y': 0.5, 'x': 0.5}
MASK = np.zeros((4, 16, 16), 'uint8')
MASK[:, 2:6, 2:6] = 1
OMERO = {
    'channels': [
        {'label': 'DAPI', 'color': '0000FF'},
        {'label': 'GFP', 'color': '00FF00'},
    ]
}


def _write(
    group: zarr.Group,
    data: np.ndarray,
    dims: str,
    *,
    name: str = 'image',
    levels: int = 1,
    **extra: Any,
) -> None:
    """Write *data* as an OME-Zarr 0.6 image, with its levels aligned."""
    datasets = []
    for level in range(levels):
        step = 2**level
        path = f's{level}'
        group.create_array(path, data=data[..., ::step, ::step])
        scale = [PIXEL.get(d, 1.0) * (step if d in 'yx' else 1) for d in dims]
        transform = {'type': 'scale', 'scale': scale}
        if level:
            shift = [
                s - PIXEL[d] if d in 'yx' else 0.0
                for d, s in zip(dims, scale, strict=True)
            ]
            transform = {
                'type': 'sequence',
                'transformations': [
                    transform,
                    {'type': 'translation', 'translation': shift},
                ],
            }
        transform |= {'input': {'path': path}, 'output': {'name': 'physical'}}
        datasets.append(
            {'path': path, 'coordinateTransformations': [transform]}
        )
    axes = [
        {
            'name': d,
            'type': 'space',
            'unit': 'micrometer',
            'discrete': False,
        }
        if d in 'zyx'
        else {'name': d, 'type': 'channel', 'discrete': True}
        for d in dims
    ]
    multiscale = {
        'name': name,
        'coordinateSystems': [{'name': 'physical', 'axes': axes}],
        'datasets': datasets,
    }
    _set_ome(group, multiscales=[multiscale], **extra)


def _set_ome(group: zarr.Group, **meta: Any) -> None:
    group.attrs['ome'] = {'version': '0.6', **meta}


def _edit_multiscale(
    path: Path, edit: Callable[[dict[str, Any]], None]
) -> None:
    """Change the metadata of a store that has been written."""
    group = zarr.open_group(path, mode='r+')
    ome: Any = group.attrs['ome']
    edit(ome['multiscales'][0])
    group.attrs['ome'] = ome


def _break(multiscale: dict[str, Any]) -> None:
    """The levels end up in a coordinate system that isn't there."""
    multiscale['coordinateSystems'][0]['name'] = 'other'


def _rotate(multiscale: dict[str, Any]) -> None:
    """Say where the image is on the microscope's stage too."""
    systems = multiscale['coordinateSystems']
    systems.append({**systems[0], 'name': 'stage'})
    multiscale['coordinateTransformations'] = [
        {
            'type': 'rotation',
            'rotation': [
                [1, 0, 0, 0],
                [0, 1, 0, 0],
                [0, 0, 0, -1],
                [0, 0, 1, 0],
            ],
            'input': {'name': 'physical'},
            'output': {'name': 'stage'},
        }
    ]


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A two-channel image with two levels, and labels ``nuclei``."""
    path = tmp_path / 'cells.ome.zarr'
    root = zarr.open_group(path, mode='w', zarr_format=3)
    image = np.arange(2 * 4 * 16 * 16, dtype='uint16').reshape(2, 4, 16, 16)
    _write(root, image, 'czyx', levels=2, omero=OMERO)
    labels = root.create_group('labels')
    _set_ome(labels, labels=['nuclei'])
    colors = [{'label-value': 1, 'rgba': [255, 0, 0, 255]}]
    _write(
        labels.create_group('nuclei'),
        MASK,
        'zyx',
        name='nuclei',
        levels=2,
        **{'image-label': {'colors': colors}},
    )
    return path


def _assert_physical(kwargs: dict[str, Any]) -> None:
    assert kwargs['scale'] == (2.0, 0.5, 0.5)
    assert kwargs['axis_labels'] == ('Z', 'Y', 'X')
    assert [str(u) for u in kwargs['units']] == ['micrometer'] * 3


def _assert_mask(layer: tuple[Any, ...]) -> None:
    data, kwargs, kind = layer
    assert kind == 'labels'
    assert kwargs['name'].startswith('nuclei :: ')
    assert kwargs['colormap'][1] == (1.0, 0.0, 0.0, 1.0)
    np.testing.assert_array_equal(data, MASK)
    _assert_physical(kwargs)


def test_image_and_labels(
    store: Path, caplog: pytest.LogCaptureFixture
) -> None:
    dapi, gfp, nuclei = nImage(store).get_layer_data_tuples()

    for (data, kwargs, kind), name, color in [
        (dapi, 'DAPI', '#0000ff'),
        (gfp, 'GFP', '#00ff00'),
    ]:
        assert kind == 'image'
        assert [level.shape for level in data] == [(4, 16, 16), (4, 8, 8)]
        assert kwargs['name'].startswith(f'{name} :: ')
        assert kwargs['colormap'] == color
        _assert_physical(kwargs)
    _assert_mask(nuclei)
    assert not [r for r in caplog.records if r.levelname == 'WARNING']


def test_labels_by_their_path(store: Path) -> None:
    (nuclei,) = nImage(store / 'labels' / 'nuclei').get_layer_data_tuples()

    _assert_mask(nuclei)


def test_labels_alone(store: Path, tmp_path: Path) -> None:
    alone = tmp_path / 'alone.ome.zarr'
    (store / 'labels' / 'nuclei').rename(alone)

    (nuclei,) = nImage(alone).get_layer_data_tuples()

    _assert_mask(nuclei)


def test_image_without_scale(store: Path) -> None:
    """0.6 can say that a pixel is one unit with ``identity``."""

    def _identity(multiscale: dict[str, Any]) -> None:
        del multiscale['datasets'][1]
        (transform,) = multiscale['datasets'][0]['coordinateTransformations']
        transform['type'] = 'identity'
        del transform['scale']

    _edit_multiscale(store, _identity)

    kwargs = nImage(store).get_layer_data_tuples()[0][1]

    assert kwargs['scale'] == (1.0, 1.0, 1.0)
    assert [str(u) for u in kwargs['units']] == ['micrometer'] * 3


def test_bioformats2raw(tmp_path: Path) -> None:
    path = tmp_path / 'series.zarr'
    root = zarr.open_group(path, mode='w', zarr_format=3)
    _set_ome(root, **{'bioformats2raw.layout': 3})
    _set_ome(root.create_group('OME'), series=['b', 'a'])
    for i, name in enumerate('ab'):
        _write(root.create_group(name), np.full((4, 8, 8), i, 'uint8'), 'zyx')

    img = nImage(path)

    assert img.scenes == ('b', 'a')
    for scene, value in [('b', 1), ('a', 0)]:
        img.set_scene(scene)
        ((data, kwargs, _),) = img.get_layer_data_tuples()
        assert np.all(np.asarray(data) == value)
        _assert_physical(kwargs)


def test_other_coordinate_systems_are_logged(
    store: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The image opens in its own, and the log says what is left out."""
    _edit_multiscale(store, _rotate)

    kwargs = nImage(store).get_layer_data_tuples()[0][1]

    _assert_physical(kwargs)
    assert 'rotation' in caplog.text


def test_invalid_image_opens_without_units(
    store: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _edit_multiscale(store, _break)

    *images, nuclei = nImage(store).get_layer_data_tuples()

    assert [kind for *_, kind in images] == ['image', 'image']
    assert images[0][1]['units'] == (None, None, None)
    assert 'Could not read the OME-Zarr 0.6 metadata' in caplog.text
    _assert_mask(nuclei)


def test_invalid_labels_are_skipped(
    store: Path, caplog: pytest.LogCaptureFixture
) -> None:
    _edit_multiscale(store / 'labels' / 'nuclei', _break)

    img = nImage(store)

    assert [kind for *_, kind in img.get_layer_data_tuples()] == ['image'] * 2
    assert img._notes == ['Some labels could not be opened (see the log).']
    assert 'Could not read the OME-Zarr 0.6 metadata' in caplog.text


def test_invalid_labels_alone_still_open(
    store: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = store / 'labels' / 'nuclei'
    _edit_multiscale(path, _break)

    ((data, _, kind),) = nImage(path).get_layer_data_tuples()

    assert kind == 'labels'
    np.testing.assert_array_equal(data[0], MASK)
    assert 'Could not read the OME-Zarr 0.6 metadata' in caplog.text


def test_yaozarrs_is_only_imported_for_06(
    store: Path,
    make_ome_zarr: Callable[[str], Path],
    resources_dir: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The import takes a while, so other stores don't pay for it."""
    monkeypatch.delitem(sys.modules, 'yaozarrs', raising=False)

    v04 = make_ome_zarr('0.4')
    v05 = resources_dir / 'dimension_handling_zyx_V3.zarr'
    for path in (v04, v05):
        nImage(path).get_layer_data_tuples()
    assert 'yaozarrs' not in sys.modules

    nImage(store).get_layer_data_tuples()
    assert 'yaozarrs' in sys.modules
