"""What ndevio calls the layers it opens."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING
from unittest import mock

import numpy as np
import pytest
import tifffile
import xarray as xr

from ndevio import nImage, write_layers_to_ome_zarr

if TYPE_CHECKING:
    from ndevio.utils._layer_types import FullLayerDataTuple

PIXELS = np.zeros((16, 16), dtype=np.uint16)
LABELS = np.ones((16, 16), dtype=np.uint32)


def _names(path: Path) -> list[str]:
    return [kwargs['name'] for _, kwargs, _ in _tuples(path)]


def _tuples(path: Path) -> list[FullLayerDataTuple]:
    return nImage(path).get_layer_data_tuples()


@pytest.mark.parametrize(
    ('stored', 'names'),
    [
        (['DAPI'], ['DAPI :: cells']),
        (['0'], ['cells']),
        (['cells'], ['cells']),
        (['DAPI', 'GFP'], ['DAPI :: cells', 'GFP :: cells']),
        (['0', '1'], ['ch0 :: cells', 'ch1 :: cells']),
        (['Channel:0:0', '488'], ['ch0 :: cells', '488 :: cells']),
        (['1', '0'], ['1 :: cells', '0 :: cells']),
    ],
)
def test_channels_and_labels(
    tmp_path: Path, stored: list[str], names: list[str]
) -> None:
    path = tmp_path / 'cells.ome.zarr'
    images = [(PIXELS, {'name': name}, 'image') for name in stored]
    labels = (LABELS, {'name': 'nuclei'}, 'labels')
    write_layers_to_ome_zarr(str(path), [*images, labels])
    assert _names(path) == [*names, 'nuclei :: cells']


def test_labels_alone(tmp_path: Path) -> None:
    path = tmp_path / 'cells.ome.zarr'
    write_layers_to_ome_zarr(
        str(path), [(LABELS, {'name': 'nuclei'}, 'labels')]
    )
    assert _names(path) == ['nuclei :: cells']


@pytest.mark.parametrize(
    ('file', 'stem'),
    [
        ('cells.tif', 'cells'),
        ('cells.ome.tif', 'cells'),
        ('cells.OME.TIFF', 'cells'),
        ('my.home.tif', 'my.home'),
    ],
)
def test_one_unnamed_channel_has_the_name_of_the_file(
    tmp_path: Path, file: str, stem: str
) -> None:
    tifffile.imwrite(tmp_path / file, PIXELS, ome=False)
    assert _names(tmp_path / file) == [stem]


def test_saving_again_changes_only_the_file(tmp_path: Path) -> None:
    """Names don't grow each time a file is opened and saved."""
    first, second = tmp_path / 'first.ome.zarr', tmp_path / 'second.ome.zarr'
    layers = [(PIXELS, {'name': n}, 'image') for n in ('DAPI', '1')]
    labels = (LABELS, {'name': 'nuclei'}, 'labels')
    write_layers_to_ome_zarr(str(first), [*layers, labels])
    write_layers_to_ome_zarr(str(second), _tuples(first))
    assert _names(second) == [
        'DAPI :: second',
        'ch1 :: second',
        'nuclei :: second',
    ]


@pytest.mark.parametrize(
    ('scenes', 'middle'),
    [
        (('A1', 'B1'), 'B1'),
        (('Image:0', 'Image:1'), 'scene1'),
        (('0', '1'), 'scene1'),
        (('A1', 'A1'), '1 :: A1'),
    ],
)
def test_scenes(scenes: tuple[str, ...], middle: str) -> None:
    img = nImage(xr.DataArray(PIXELS, dims=('Y', 'X')))
    with (
        mock.patch.object(nImage, 'scenes', scenes),
        mock.patch.object(nImage, 'current_scene', scenes[1]),
        mock.patch.object(nImage, 'current_scene_index', 1),
        mock.patch.object(nImage, 'path_stem', 'cells'),
    ):
        assert img.layer_names == [f'{middle} :: cells']


def test_scenes_have_their_ome_names(tmp_path: Path) -> None:
    """The same names as in the ID, where bioio gives ``Image:0``."""
    path = tmp_path / 'plate.ome.tif'
    with tifffile.TiffWriter(path, ome=True) as tif:
        tif.write(PIXELS, metadata={'axes': 'YX', 'Name': 'A1'})
        tif.write(PIXELS, metadata={'axes': 'YX'})
    img = nImage(path)
    assert img.layer_names == ['A1 :: plate']
    assert img.create_id_string('plate') == 'plate__0__A1'
    img.set_scene(1)
    assert img.layer_names == ['scene1 :: plate']
