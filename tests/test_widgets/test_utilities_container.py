from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, NoReturn

import natsort
import numpy as np
import pytest
import tifffile
from bioio import PhysicalPixelSizes

from ndevio import nImage
from ndevio.widgets._utilities_container import (
    UtilitiesContainer,
    _as_saveable_labels,
    concatenate_and_save_files,
    extract_and_save_scenes_ome_tiff,
)

if TYPE_CHECKING:
    from napari import Viewer
    from pytestqt.qtbot import QtBot

# An image, a shape or shapes, labels, and the dims.
LayerArrays = tuple[np.ndarray, np.ndarray | list[np.ndarray], np.ndarray, str]

image_2d = np.asarray([[0, 0, 1, 1], [0, 0, 1, 1], [2, 2, 1, 1], [2, 2, 1, 1]])
shapes_2d = np.array([[0.25, 0.25], [0.25, 2.75], [2.75, 2.75], [2.75, 0.25]])
labels_2d = np.asarray(
    [[0, 0, 0, 0], [0, 1, 1, 0], [0, 1, 1, 0], [0, 0, 0, 0]]
)

image_4d = np.random.random((1, 1, 10, 10))
shapes_4d = [
    np.array([[0, 0, 1, 1], [0, 0, 1, 3], [0, 0, 5, 3], [0, 0, 5, 1]]),
    np.array([[0, 0, 5, 5], [0, 0, 5, 9], [0, 0, 9, 9], [0, 0, 9, 5]]),
]
labels_4d = np.array(
    [
        [
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 0, 0, 0, 0, 0],
                [0, 1, 1, 1, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
                [0, 0, 0, 0, 0, 2, 2, 2, 2, 2],
            ]
        ]
    ]
)


@pytest.fixture(
    params=[
        (image_2d, shapes_2d, labels_2d, 'YX'),
        (image_4d, shapes_4d, labels_4d, 'TZYX'),
    ]
)
def test_data(request: pytest.FixtureRequest) -> LayerArrays:
    return request.param


def test_save_shapes_as_labels(
    qtbot: QtBot,
    make_napari_viewer: Callable[..., Viewer],
    tmp_path: Path,
    test_data: LayerArrays,
) -> None:
    test_image, test_shape, _, _squeezed_dims = test_data

    viewer = make_napari_viewer()
    viewer.add_image(test_image)
    viewer.add_shapes(test_shape)
    container = UtilitiesContainer(viewer)

    viewer.layers.selection.active = viewer.layers['test_shape']
    container._save_directory.value = tmp_path
    container._save_name.value = 'test'

    expected_save_loc = tmp_path / 'Shapes' / 'test.tiff'
    container.save_layers_as_ome_tiff()

    # Wait for file to exist (avoids race condition with signal timing)
    qtbot.waitUntil(lambda: expected_save_loc.exists(), timeout=60000)

    assert expected_save_loc.exists()
    saved_img = nImage(expected_save_loc)
    assert saved_img.shape[1] == 1  # single channel (C dimension is index 1)
    assert saved_img.channel_names == ['Shapes']


def test_save_labels(
    qtbot: QtBot,
    make_napari_viewer: Callable[..., Viewer],
    tmp_path: Path,
    test_data: LayerArrays,
) -> None:
    _, _, test_labels, squeezed_dims = test_data

    viewer = make_napari_viewer()
    viewer.add_labels(
        test_labels
    )  # <- should add a way to specify this is the selected layer in the viewer
    viewer.layers.selection.active = viewer.layers['test_labels']
    container = UtilitiesContainer(viewer)

    container._save_directory.value = tmp_path
    container._save_name.value = 'test'

    expected_save_loc = tmp_path / 'Labels' / 'test.tiff'
    container.save_layers_as_ome_tiff()

    # Wait for file to exist (avoids race condition with signal timing)
    qtbot.waitUntil(lambda: expected_save_loc.exists(), timeout=60000)

    assert expected_save_loc.exists()
    saved_img = nImage(expected_save_loc)
    assert saved_img.shape[1] == 1  # single channel (C dimension is index 1)
    assert saved_img.channel_names == ['Labels']


def test_save_image_layer(
    qtbot: QtBot,
    make_napari_viewer: Callable[..., Viewer],
    test_data: LayerArrays,
    tmp_path: Path,
) -> None:
    test_image, _, _, squeezed_dims = test_data
    viewer = make_napari_viewer()
    viewer.add_image(test_image)
    container = UtilitiesContainer(viewer)

    viewer.layers.selection.active = viewer.layers['test_image']
    container._channel_names.value = "['0']"
    container._save_directory.value = tmp_path
    container._save_name.value = 'test'

    expected_save_loc = tmp_path / 'Image' / 'test.tiff'
    container.save_layers_as_ome_tiff()

    # Wait for file to exist (avoids race condition with signal timing)
    qtbot.waitUntil(lambda: expected_save_loc.exists(), timeout=60000)

    assert expected_save_loc.exists()
    saved_img = nImage(expected_save_loc)
    assert saved_img.shape[1] == 1  # single channel (C dimension is index 1)
    assert saved_img.channel_names == ['0']


def test_save_multi_layer(
    qtbot: QtBot,
    make_napari_viewer: Callable[..., Viewer],
    test_data: LayerArrays,
    tmp_path: Path,
) -> None:
    test_image, _, test_labels, squeezed_dims = test_data
    viewer = make_napari_viewer()
    viewer.add_image(test_image)
    viewer.add_labels(test_labels)
    container = UtilitiesContainer(viewer)

    viewer.layers.selection = [
        viewer.layers['test_labels'],
        viewer.layers['test_image'],
    ]
    container._save_directory.value = tmp_path
    container._save_name.value = 'test'

    expected_save_loc = tmp_path / 'Layers' / 'test.tiff'
    container.save_layers_as_ome_tiff()

    # Wait for file to exist (avoids race condition with signal timing)
    qtbot.waitUntil(lambda: expected_save_loc.exists(), timeout=60000)

    assert expected_save_loc.exists()
    saved_img = nImage(expected_save_loc)
    assert saved_img.shape[1] == 2  # two channels (C dimension is index 1)


def _save_only_layer(
    viewer: Viewer, save_directory: Path
) -> UtilitiesContainer:
    """Start saving the viewer's only layer from the widget."""
    viewer.layers.selection.active = viewer.layers[0]
    container = UtilitiesContainer(viewer)
    container._save_directory.value = save_directory
    container._save_name.value = 'test'
    container.save_layers_as_ome_tiff()
    return container


def test_save_labels_keeps_large_ids(
    qtbot: QtBot, make_napari_viewer: Callable[..., Viewer], tmp_path: Path
) -> None:
    labels = np.array([[0, 1], [32768, 65535]])
    viewer = make_napari_viewer()
    viewer.add_labels(labels)

    container = _save_only_layer(viewer, tmp_path)
    qtbot.waitUntil(lambda: 'Saved' in container._results.value, timeout=60000)

    saved = nImage(tmp_path / 'Labels' / 'test.tiff')
    np.testing.assert_array_equal(saved.data.squeeze(), labels)


@pytest.mark.parametrize(
    ('image', 'highest'),
    [
        (None, 5),
        (np.eye(4, dtype=np.uint16), 2**31),
        (np.eye(4, dtype=np.float32) / 3, 2**24 + 1),
    ],
)
def test_saved_labels_reopen_as_labels(
    qtbot: QtBot,
    make_napari_viewer: Callable[..., Viewer],
    tmp_path: Path,
    image: np.ndarray | None,
    highest: int,
) -> None:
    """Also after the file is concatenated, or its scene is extracted."""
    labels = labels_2d * highest
    viewer = make_napari_viewer()
    if image is not None:
        viewer.add_image(image)
    viewer.add_labels(labels)
    container = UtilitiesContainer(viewer)
    container._save_directory.value = tmp_path
    container._save_name.value = 'test'
    viewer.layers.select_all()
    container.save_layers_as_ome_tiff()
    qtbot.waitUntil(lambda: 'Saved' in container._results.value, timeout=60000)

    (saved,) = tmp_path.glob('*/test.tiff')
    again = concatenate_and_save_files(
        ([saved], 'again'), tmp_path, None, container.p_sizes
    )
    list(extract_and_save_scenes_ome_tiff(saved, tmp_path / 'scenes'))
    (scene,) = (tmp_path / 'scenes').iterdir()
    for path in (saved, again, scene):
        layers = nImage(path).get_layer_data_tuples()
        # The selection has no order, so neither do the channels.
        back = {kind: data[0] for data, _, kind in layers}
        assert len(layers) == len(viewer.layers)
        np.testing.assert_array_equal(back['labels'], labels)
        if image is not None:
            np.testing.assert_array_equal(back['image'], image)


@pytest.mark.parametrize(
    ('max_id', 'expected'),
    [
        (2**16 - 1, np.uint16),
        (2**16, np.int32),
        (2**31 - 1, np.int32),
        (2**31, np.uint32),
        (2**32 - 1, np.uint32),
    ],
)
def test_as_saveable_labels_picks_a_dtype_that_fits(
    max_id: int, expected: type[np.unsignedinteger] | type[np.signedinteger]
) -> None:
    labels = np.array([0, max_id], dtype=np.uint64)

    saveable = _as_saveable_labels(labels)

    assert saveable.dtype == expected
    np.testing.assert_array_equal(saveable, labels)


def test_as_saveable_labels_refuses_ids_that_do_not_fit() -> None:
    with pytest.raises(ValueError, match='too large'):
        _as_saveable_labels(np.array([0, 2**32], dtype=np.uint64))


def test_save_multiscale_layer_at_full_resolution(
    qtbot: QtBot, make_napari_viewer: Callable[..., Viewer], tmp_path: Path
) -> None:
    full = np.arange(64 * 64, dtype=np.uint16).reshape(64, 64)
    viewer = make_napari_viewer()
    viewer.add_image([full, full[::2, ::2]], multiscale=True)

    container = _save_only_layer(viewer, tmp_path)
    qtbot.waitUntil(lambda: 'Saved' in container._results.value, timeout=60000)

    saved = nImage(tmp_path / 'Image' / 'test.tiff')
    np.testing.assert_array_equal(saved.data.squeeze(), full)


@pytest.mark.parametrize('shape', [(8, 9, 3), (8, 9, 4), (5, 8, 9, 3)])
def test_save_rgb_layer_reopens_as_rgb(
    qtbot: QtBot,
    make_napari_viewer: Callable[..., Viewer],
    tmp_path: Path,
    shape: tuple[int, ...],
) -> None:
    rgb = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
    viewer = make_napari_viewer()
    viewer.add_image(rgb, rgb=True)

    container = _save_only_layer(viewer, tmp_path)
    qtbot.waitUntil(lambda: 'Saved' in container._results.value, timeout=60000)

    saved = nImage(tmp_path / 'Image' / 'test.tiff')
    ((data, kwargs, _),) = saved.get_layer_data_tuples()
    assert kwargs['rgb']
    np.testing.assert_array_equal(data[0], rgb)

    # Concatenated, the colors become channels.
    again = concatenate_and_save_files(
        ([tmp_path / 'Image' / 'test.tiff'], 'again'),
        tmp_path,
        None,
        container.p_sizes,
    )
    n_channels = nImage(again).dims.C
    assert n_channels == shape[-1]


def test_save_rgb_layer_with_others_is_refused(
    make_napari_viewer: Callable[..., Viewer], tmp_path: Path
) -> None:
    viewer = make_napari_viewer()
    viewer.add_image(np.zeros((8, 8, 3), dtype=np.uint8), rgb=True)
    viewer.add_image(np.zeros((8, 8)))
    container = UtilitiesContainer(viewer)
    container._save_directory.value = tmp_path
    viewer.layers.select_all()

    container.save_layers_as_ome_tiff()

    assert 'Not saved' in container._results.value
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('kind', ['layers', 'scenes'])
def test_failed_save_is_not_reported_as_saved(
    qtbot: QtBot,
    make_napari_viewer: Callable[..., Viewer],
    monkeypatch: pytest.MonkeyPatch,
    resources_dir: Path,
    tmp_path: Path,
    kind: str,
) -> None:
    def fail(*args: Any, **kwargs: Any) -> NoReturn:
        raise OSError('disk full')

    monkeypatch.setattr('bioio.writers.OmeTiffWriter.save', fail)

    # napari re-raises the worker's error so that it shows a notification
    with qtbot.capture_exceptions() as exceptions:
        if kind == 'layers':
            viewer = make_napari_viewer()
            viewer.add_image(np.zeros((8, 8)))
            container = _save_only_layer(viewer, tmp_path)
            worker = container._layer_save_worker
        else:
            container = UtilitiesContainer()
            container._files.value = resources_dir / 'cells3d2ch_legacy.tiff'
            container._save_directory.value = tmp_path
            container.save_scenes_ome_tiff()
            worker = container._scene_worker
        qtbot.waitUntil(
            lambda: bool(exceptions) and not worker.is_running, timeout=60000
        )
        qtbot.wait(50)  # let every queued signal reach the widget

    assert 'disk full' in container._results.value
    assert 'Saved' not in container._results.value


@pytest.fixture
def test_rgb_image(resources_dir: Path) -> tuple[Path, nImage]:
    path = resources_dir / 'RGB_bad_metadata.tiff'
    img = nImage(path)
    return path, img


def test_update_metadata_from_file(
    make_napari_viewer: Callable[..., Viewer],
    test_rgb_image: tuple[Path, nImage],
) -> None:
    viewer = make_napari_viewer()
    container = UtilitiesContainer(viewer)

    path, _ = test_rgb_image
    container._files.value = path
    container.update_metadata_on_file_select()

    assert container._save_name.value == 'RGB_bad_metadata'
    assert (
        container._dim_shape.value
        == 'T: 1, C: 1, Z: 1, Y: 1440, X: 1920, S: 3'
    )
    assert container._squeezed_dims_order == 'YX'
    assert container._channel_names.value == "['red', 'green', 'blue']"


def test_update_metadata_from_layer(
    make_napari_viewer: Callable[..., Viewer], test_data: LayerArrays
) -> None:
    test_image, _, _, _ = test_data
    viewer = make_napari_viewer()
    viewer.add_image(test_image, scale=(2, 3))
    container = UtilitiesContainer(viewer)

    viewer.layers.selection.active = viewer.layers['test_image']
    container.update_metadata_from_layer()

    assert (
        'Tried to update metadata, but could only update scale'
    ) in container._results.value
    assert container._scale_tuple.value == (1, 2, 3)


@pytest.fixture
def test_czi_image(resources_dir: Path) -> tuple[Path, nImage]:
    path = resources_dir / '0T-4C-0Z-7pos.czi'
    img = nImage(path)
    return path, img


def test_save_files_as_ome_tiff(
    test_czi_image: tuple[Path, nImage], tmp_path: Path, qtbot: QtBot
) -> None:
    path, _ = test_czi_image
    container = UtilitiesContainer()
    container._files.value = path
    container._save_directory.value = tmp_path
    save_dir = tmp_path / 'ConcatenatedImages'
    expected_file = save_dir / '0T-4C-0Z-7pos.tiff'

    container.save_files_as_ome_tiff()

    # Wait for file to exist (avoids race condition with signal timing)
    qtbot.waitUntil(lambda: expected_file.exists(), timeout=60000)

    # check that there is 1 file
    assert len(list(save_dir.glob('*.tiff'))) == 1
    # check the name of the file is 0T-4C-0Z-7pos.tiff
    assert expected_file.exists()


@pytest.mark.parametrize('num_files', [1, 2])
def test_select_next_images(resources_dir: Path, num_files: int) -> None:
    container = UtilitiesContainer()

    image_dir = resources_dir / 'test_czis'
    # get all the files in the directory
    all_image_files = list(image_dir.iterdir())
    # sort the files
    all_image_files = natsort.os_sorted(all_image_files)

    container._files.value = tuple(all_image_files[:num_files])

    container.select_next_images()

    selected_files = container._files.value
    assert isinstance(selected_files, tuple)

    assert len(selected_files) == num_files

    for i in range(num_files):
        assert selected_files[i] == all_image_files[i + num_files]


def test_batch_concatenate_files(
    tmp_path: Path, resources_dir: Path, qtbot: QtBot
) -> None:
    container = UtilitiesContainer()
    image_dir = resources_dir / 'test_czis'
    all_image_files = list(image_dir.iterdir())

    all_image_files = natsort.os_sorted(all_image_files)

    container._files.value = tuple(all_image_files[:1])

    container._save_directory.value = tmp_path
    container._save_directory_prefix.value = 'test'
    container.batch_concatenate_files()

    # Wait for threaded batch to complete
    expected_output_dir = tmp_path / 'test_ConcatenatedImages'

    log_file = expected_output_dir / 'batch_concatenate.log.txt'
    qtbot.waitUntil(
        lambda: len(list(expected_output_dir.glob('*.tiff'))) == 4
        and log_file.exists(),
        timeout=60000,
    )


def test_batch_cancel_button(
    tmp_path: Path, resources_dir: Path, qtbot: QtBot
) -> None:
    """Test that cancel button stops the batch runner."""
    container = UtilitiesContainer()
    image_dir = resources_dir / 'test_czis'
    all_image_files = list(image_dir.iterdir())
    all_image_files = natsort.os_sorted(all_image_files)

    container._files.value = tuple(all_image_files[:1])
    container._save_directory.value = tmp_path
    container._save_directory_prefix.value = 'test'

    # Start the batch operation
    container.batch_concatenate_files()

    # Verify the batch is running
    assert container._batch_runner.is_running

    # Click cancel (the button text changes to 'Cancel' when running)
    container._concatenate_batch_button.clicked()

    # Wait for cancellation to complete
    qtbot.waitUntil(
        lambda: not container._batch_runner.is_running, timeout=10000
    )

    # Verify it stopped
    assert not container._batch_runner.is_running


def test_batch_error_callback(qtbot: QtBot) -> None:
    """Test that error callback updates progress bar label."""
    from unittest.mock import MagicMock

    from nbatch import BatchContext

    container = UtilitiesContainer()

    # Create a mock context with a file_set item (files, save_name)
    mock_files = [Path('file1.tiff'), Path('file2.tiff')]
    ctx = MagicMock(spec=BatchContext)
    ctx.item = (mock_files, 'bad_file')

    test_exception = ValueError('Test error message')

    container._on_batch_error(ctx, test_exception)

    # Verify progress bar label was updated with error info
    assert 'Error on bad_file' in container._progress_bar.label
    assert 'Test error message' in container._progress_bar.label


def test_batch_button_state_toggle(qtbot: QtBot) -> None:
    """Test that batch button toggles between run and cancel states."""
    container = UtilitiesContainer()

    # Initial state should be 'Batch Concat.'
    assert container._concatenate_batch_button.text == 'Batch Concat.'

    # Set to running state
    container._set_batch_button_state(running=True)
    assert container._concatenate_batch_button.text == 'Cancel'

    # Set back to not running
    container._set_batch_button_state(running=False)
    assert container._concatenate_batch_button.text == 'Batch Concat.'


def test_save_scenes_ome_tiff(
    test_czi_image: tuple[Path, nImage], tmp_path: Path, qtbot: QtBot
) -> None:
    path, _ = test_czi_image
    container = UtilitiesContainer()
    container._files.value = path
    container._save_directory.value = tmp_path
    save_dir = tmp_path / 'ExtractedScenes'

    container.save_scenes_ome_tiff()

    # Wait for all 7 scene files to exist (avoids race condition with signal timing)
    qtbot.waitUntil(
        lambda: save_dir.exists() and len(list(save_dir.glob('*.tiff'))) == 7,
        timeout=60000,
    )

    # check that there are 7 files in the save dir
    assert len(list(save_dir.glob('*.tiff'))) == 7


def test_extract_and_save_scenes_ome_tiff(
    test_czi_image: tuple[Path, nImage], tmp_path: Path
) -> None:
    """Test the pure function for extracting scenes directly."""
    from ndevio.widgets._utilities_container import (
        extract_and_save_scenes_ome_tiff,
    )

    path, _ = test_czi_image
    save_dir = tmp_path / 'ExtractedScenes'

    # Collect all yielded results
    results = list(extract_and_save_scenes_ome_tiff(path, save_dir))

    # Should have 7 scenes
    assert len(results) == 7
    # Each result should be (scene_idx, scene_name)
    assert all(isinstance(r, tuple) and len(r) == 2 for r in results)
    # Check files were created
    assert len(list(save_dir.glob('*.tiff'))) == 7


def test_saving_names_that_windows_refuses(tmp_path: Path) -> None:
    """The ID of a scene without a name has a colon."""
    path = tmp_path / 'a.tif'
    tifffile.imwrite(path, np.ones((8, 8), np.uint8))
    list(extract_and_save_scenes_ome_tiff(path, tmp_path / 'scenes'))
    (scene,) = (tmp_path / 'scenes').iterdir()
    assert scene.name == 'a__0__Image-0.tiff'
    # the ID in the file is still whole
    assert nImage(scene).ome_metadata.images[0].name == 'a__0__Image:0'

    sizes = PhysicalPixelSizes(1, 1, 1)
    saved = concatenate_and_save_files(
        ([path], 'a__0__Image:0'), tmp_path / 'joined', None, sizes
    )
    assert saved.name == 'a__0__Image-0.tiff'
    assert saved.exists()


def test_extract_and_save_scenes_ome_tiff_specific_scenes(
    test_czi_image: tuple[Path, nImage], tmp_path: Path
) -> None:
    """Test extracting specific scenes only."""
    from ndevio.widgets._utilities_container import (
        extract_and_save_scenes_ome_tiff,
    )

    path, _ = test_czi_image
    save_dir = tmp_path / 'ExtractedScenes'

    # Extract only scenes 0 and 2
    results = list(
        extract_and_save_scenes_ome_tiff(path, save_dir, scenes=[0, 2])
    )

    assert len(results) == 2
    assert len(list(save_dir.glob('*.tiff'))) == 2


def test_open_images(
    make_napari_viewer: Callable[..., Viewer],
    test_rgb_image: tuple[Path, nImage],
) -> None:
    viewer = make_napari_viewer()
    container = UtilitiesContainer(viewer)

    path, _ = test_rgb_image
    container._files.value = path
    container.open_images()

    assert (
        container._dim_shape.value
        == 'T: 1, C: 1, Z: 1, Y: 1440, X: 1920, S: 3'
    )
    assert container._squeezed_dims_order == 'YX'
    assert container._channel_names.value == "['red', 'green', 'blue']"


def test_canvas_export_figure(
    make_napari_viewer: Callable[..., Viewer], tmp_path: Path
) -> None:
    viewer = make_napari_viewer()
    viewer.add_image(image_4d)
    container = UtilitiesContainer(viewer)

    container._save_directory.value = tmp_path
    container._save_name.value = 'test'

    container.canvas_export_figure()

    expected_save_loc = tmp_path / 'Figures' / 'test_figure.png'

    assert 'Exported canvas' in container._results.value
    assert expected_save_loc.exists()
    assert expected_save_loc.stat().st_size > 0

    # make sure properly detects 3D mode doesn't work
    viewer.dims.ndisplay = 3
    container.canvas_export_figure()
    assert 'Exporting Figure only works in 2D mode' in container._results.value


def test_canvas_screenshot(
    make_napari_viewer: Callable[..., Viewer], tmp_path: Path
) -> None:
    viewer = make_napari_viewer()
    viewer.add_image(image_4d)
    container = UtilitiesContainer(viewer)

    container._save_directory.value = tmp_path
    container._save_name.value = 'test'

    container.canvas_screenshot()

    expected_save_loc = tmp_path / 'Figures' / 'test_canvas.png'

    assert 'Exported screenshot of canvas' in container._results.value
    assert expected_save_loc.exists()
    assert expected_save_loc.stat().st_size > 0


def test_rescale_by(make_napari_viewer: Callable[..., Viewer]) -> None:
    viewer = make_napari_viewer()
    image_2d = np.random.random((10, 10))
    image_3d = np.random.random((10, 10, 10))

    layer_2d: Any = viewer.add_image(image_2d)
    layer_3d: Any = viewer.add_image(image_3d)

    container = UtilitiesContainer(viewer)
    container._scale_tuple.value = (5, 2, 3)

    viewer.layers.selection = [layer_2d, layer_3d]

    container.rescale_by()

    assert layer_2d.scale[0] == 2
    assert layer_2d.scale[1] == 3
    assert layer_3d.scale[0] == 5
    assert layer_3d.scale[1] == 2
    assert layer_3d.scale[2] == 3


def test_get_dims_for_shape_layer() -> None:
    container = UtilitiesContainer()
    container._squeezed_dims_order = 'YX'
    container._squeezed_dims = (20, 30)

    dims = container._get_dims_for_shape_layer()

    assert dims == (20, 30)


def test_append_scene_from_a_layer_without_one(
    make_napari_viewer: Callable[..., Viewer],
) -> None:
    viewer = make_napari_viewer()
    layer: Any = viewer.add_image(image_2d)
    viewer.layers.selection.active = layer
    container = UtilitiesContainer(viewer)

    container.append_scene_to_name()

    assert 'not opened with ndevio' in container._results.value
    assert container._save_name.value == ''


@pytest.mark.parametrize(
    'method',
    ['select_next_images', 'save_scenes_ome_tiff', 'save_files_as_ome_tiff'],
)
def test_no_file_selected(method: str) -> None:
    container = UtilitiesContainer()
    with pytest.raises(ValueError, match='Select a file first'):
        getattr(container, method)()


def test_files_can_be_cleared(resources_dir: Path) -> None:
    container = UtilitiesContainer()
    container._files.value = resources_dir / 'cells3d2ch_legacy.tiff'
    container._files.value = ()
    assert container._files.value == ()


def test_concatenate_a_single_layer(
    make_napari_viewer: Callable[..., Viewer],
) -> None:
    viewer = make_napari_viewer()
    layer: Any = viewer.add_image(image_2d)
    data = UtilitiesContainer(viewer).concatenate_layers(layer)
    np.testing.assert_array_equal(data, image_2d[np.newaxis])
