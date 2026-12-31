"""Tests for ndevio.nImage class."""

from __future__ import annotations

import gc
import tracemalloc
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any
from unittest import mock

import numpy as np
import pytest
import tifffile
import xarray as xr
from bioio_base.exceptions import UnsupportedFileFormatError
from bioio_ome_tiff.writers import OmeTiffWriter

from ndevio import nImage

if TYPE_CHECKING:
    from npe2.types import LayerName

RGB_TIFF = (
    'RGB_bad_metadata.tiff'  # has two scenes, with really difficult metadata
)
CELLS3D2CH_OME_TIFF = 'cells3d2ch_legacy.tiff'  # 2 channel, 3D OME-TIFF, from old napari-ndev saving
LOGO_PNG = 'nDev-logo-small.png'  # small PNG file (fix typo)
CZI_FILE = '0T-4C-0Z-7pos.czi'  # multi-scene CZI file
ND2_FILE = 'ND2_dims_rgb.nd2'  # ND2 file requiring bioio-nd2
ZARR = 'dimension_handling_zyx_V3.zarr'


def test_nImage_init(resources_dir: Path) -> None:
    """Test nImage initialization with a file that should work."""
    img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
    assert img.path == str(resources_dir / CELLS3D2CH_OME_TIFF)
    assert img.reader is not None
    # Shape is (T, C, Z, Y, X) = (1, 2, 60, 66, 85)
    assert img.data.shape == (1, 2, 60, 66, 85)
    # layer_data should not be loaded until accessed
    assert img._reference_xarray is None
    # Accessing the property triggers lazy loading
    assert img.reference_xarray is not None


def test_nImage_zarr(resources_dir: Path) -> None:
    """Test that nImage can read a Zarr file."""
    img = nImage(resources_dir / ZARR)
    assert img.data is not None
    assert img.path == str(resources_dir / ZARR)
    assert img.data.shape == (1, 1, 2, 4, 4)


def test_nImage_zarr_trailing_slash(resources_dir: Path) -> None:
    """Test that a string path with a trailing slash is handled correctly.

    Regression test: bioio's extension-based reader detection fails when the
    path ends with '/', e.g. 'store.zarr/'. nImage strips the slash on init.
    See https://github.com/ndev-kit/ndevio/issues/XX
    """
    path_with_slash = str(resources_dir / ZARR) + '/'
    img = nImage(path_with_slash)
    assert img.data is not None
    # path stored without the trailing slash
    assert img.path is not None
    assert not img.path.endswith('/')
    assert img.path == str(resources_dir / ZARR)
    assert img.data.shape == (1, 1, 2, 4, 4)


def test_nImage_remote_zarr_trailing_slash(
    resources_dir: Path, serve_directory: Callable[[Path], str]
) -> None:
    """Test that a remote Zarr URL with a trailing slash is read correctly.

    Regression test: 'https://...9846152.zarr/' crashed with
    'Reader ndevio returned no data' because the trailing slash prevented
    bioio from matching the '*.zarr' extension pattern.
    """
    remote_zarr = f'{serve_directory(resources_dir)}/{ZARR}/'
    img = nImage(remote_zarr)
    assert img._is_remote
    assert img.path == remote_zarr.rstrip('/')
    assert img.xarray_dask_data.shape == (1, 1, 2, 4, 4)


def test_nImage_remote_zarr(
    make_ome_zarr: Callable[[str], Path],
    serve_directory: Callable[[Path], str],
) -> None:
    """Test that nImage can read a remote Zarr file."""
    store = make_ome_zarr('0.4')
    remote_zarr = f'{serve_directory(store.parent)}/{store.name}'
    img = nImage(remote_zarr)
    assert img.path == remote_zarr
    assert img._is_remote
    # original shape is (1, 2, 1, 16, 16) but layer_data is squeezed
    assert img.reference_xarray.shape == (2, 16, 16)
    assert img.layer_attrs.scale == (0.5, 0.5)


def test_nImage_remote_zarr_v01v02_format(
    make_ome_zarr: Callable[[str], Path],
    serve_directory: Callable[[Path], str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test that nImage emits a warning for old OME-Zarr formats when reading remotely."""
    store = make_ome_zarr(
        '0.1'
    )  # like https://github.com/ndev-kit/ndevio/issues/50
    remote_zarr = f'{serve_directory(store.parent)}/{store.name}'
    with caplog.at_level(
        'WARNING', logger='ndevio.bioio_plugins._compatibility'
    ):
        img = nImage(remote_zarr)
    assert img.path == remote_zarr
    assert 'OME-Zarr compatibility warning' in caplog.text
    # should catch a key error due to old format
    # but still quietly create a scale with no units
    assert img.layer_attrs.scale == (1.0, 1.0)
    assert img.layer_attrs.units == (None, None)


def test_nimage_remote_v03_zarr(
    make_ome_zarr: Callable[[str], Path],
    serve_directory: Callable[[Path], str],
) -> None:
    """Test that nImage can read a remote OME-Zarr v0.3 store."""
    store = make_ome_zarr('0.3')
    remote_zarr = f'{serve_directory(store.parent)}/{store.name}'
    img = nImage(remote_zarr)
    assert img.path == remote_zarr
    assert img._is_remote
    assert img.layer_attrs.axis_labels == ('Y', 'X')
    assert len(img.get_layer_data_tuples()) == 2


def test_nImage_ome_reader(resources_dir: Path) -> None:
    """
    Test that the OME-TIFF reader is used for OME-TIFF files.

    This test is in response to https://github.com/bioio-devs/bioio/issues/79
    whereby images saved with bioio.writers.OmeTiffWriter are not being read with
    bioio_ome_tiff.Reader, but instead with bioio_tifffile.Reader.

    The example here was saved with aicsimageio.writers.OmeTiffWriter. nImage
    has an __init__ function that should override the reader determined by
    bioio.BioImage.determine_plugin() with bioio_ome_tiff if the image is an
    OME-TIFF.
    """

    img_path = resources_dir / CELLS3D2CH_OME_TIFF

    nimg = nImage(img_path)
    assert nimg.reader.name == 'bioio_ome_tiff'
    # the below only exists if 'bioio-ome-tiff' is used
    assert hasattr(nimg, 'ome_metadata')
    assert nimg.channel_names == ['membrane', 'nuclei']


def test_nImage_save_read(resources_dir: Path, tmp_path: Path) -> None:
    """
    Test saving and reading an image with OmeTiffWriter and nImage.

    Confirm that the image is saved with the correct physical pixel sizes and
    channel names, and that it is read back with the same physical pixel sizes
    and channel names because it is an OME-TIFF. See the above test for
    the need of this and to ensure not being read by bioio_tifffile.Reader.
    """
    from bioio_base.types import PhysicalPixelSizes
    from bioio_ome_tiff.writers import OmeTiffWriter

    img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
    assert img.physical_pixel_sizes.X == 1

    img_data = img.get_image_data('CZYX')
    OmeTiffWriter.save(
        img_data,
        tmp_path / 'test_save_read.tiff',
        dim_order='CZYX',
        physical_pixel_sizes=PhysicalPixelSizes(1, 2, 3),  # ZYX
        channel_names=['test1', 'test2'],
    )
    assert (tmp_path / 'test_save_read.tiff').exists()

    new_img = nImage(tmp_path / 'test_save_read.tiff')

    # having the below features means it is properly read as OME-TIFF
    assert new_img.physical_pixel_sizes.Z == 1
    assert new_img.physical_pixel_sizes.Y == 2
    assert new_img.physical_pixel_sizes.X == 3
    assert new_img.channel_names == ['test1', 'test2']


def test_get_layer_data(resources_dir: Path) -> None:
    """Test loading napari layer data in memory."""
    img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
    # Access layer_data property to trigger loading
    data = img.reference_xarray
    # layer_data will be squeezed
    # Original shape (1, 2, 60, 66, 85) -> (2, 60, 66, 85)
    assert data.shape == (2, 60, 66, 85)
    assert data.dims == ('C', 'Z', 'Y', 'X')


def test_get_layer_data_tuples_basic(resources_dir: Path) -> None:
    """Test layer data tuple generation."""
    img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
    layer_tuples = img.get_layer_data_tuples()
    # With 2 channels, should get 2 tuples (one per channel)
    assert len(layer_tuples) == 2
    for _data, meta, layer_type in layer_tuples:
        assert 'cells3d2ch_legacy' in meta['name']
        assert meta['scale'] is not None
        assert layer_type == 'image'  # default layer type


def test_get_layer_data_tuples_ome_validation_error_logged(
    resources_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test that OME metadata validation errors are logged but don't crash.

    Some files (e.g., CZI files with LatticeLightsheet acquisition mode) have
    metadata that doesn't conform to the OME schema, causing ValidationError
    when accessing ome_metadata. This should be logged as a warning but not
    prevent the image from loading.
    """
    img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)

    # Mock ome_metadata to raise a ValidationError (which inherits from ValueError)
    with mock.patch.object(
        type(img),
        'ome_metadata',
        new_callable=mock.PropertyMock,
        side_effect=ValueError('Invalid acquisition_mode: LatticeLightsheet'),
    ):
        caplog.clear()
        layer_tuples = img.get_layer_data_tuples()

        # Should still return valid layer tuples
        assert layer_tuples is not None
        assert len(layer_tuples) > 0

        # Check that metadata dict exists in each tuple
        for _, meta, _ in layer_tuples:
            assert 'name' in meta
            assert 'metadata' in meta
            # ome_metadata should NOT be in the nested metadata dict
            assert 'ome_metadata' not in meta['metadata']
            # raw_image_metadata should still be available
            assert 'raw_image_metadata' in meta['metadata']

        # Warning should be logged
        assert len(caplog.records) == 1
        assert caplog.records[0].levelname == 'WARNING'
        assert 'Could not parse OME metadata' in caplog.records[0].message
        assert 'LatticeLightsheet' in caplog.records[0].message


def test_get_layer_data_tuples_ome_not_implemented_silent(
    resources_dir: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Test that NotImplementedError for ome_metadata is silently ignored.

    Some readers don't support OME metadata at all. This should be silently
    ignored without logging.
    """
    img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)

    # Mock ome_metadata to raise NotImplementedError
    with mock.patch.object(
        type(img),
        'ome_metadata',
        new_callable=mock.PropertyMock,
        side_effect=NotImplementedError(
            'Reader does not support OME metadata'
        ),
    ):
        caplog.clear()
        layer_tuples = img.get_layer_data_tuples()

        # Should still return valid layer tuples
        assert layer_tuples is not None
        assert len(layer_tuples) > 0

        for _, meta, _ in layer_tuples:
            assert 'ome_metadata' not in meta['metadata']

        # No warning should be logged for NotImplementedError
        assert len(caplog.records) == 0


@pytest.mark.parametrize(
    ('filename', 'should_work', 'expected_error_contains'),
    [
        (LOGO_PNG, True, None),
        (CELLS3D2CH_OME_TIFF, True, None),
        (CZI_FILE, True, None),
        (ND2_FILE, False, ['bioio-nd2', 'pip install']),
        (RGB_TIFF, True, None),
    ],
)
def test_nimage_init_with_various_formats(
    resources_dir: Path,
    filename: str,
    should_work: bool | str,
    expected_error_contains: list[str] | None,
) -> None:
    """Test nImage initialization with various file formats.

    This tests the complete workflow: file → get_reader_priority → nImage init
    """
    if should_work is True:
        # Must successfully initialize
        img = nImage(resources_dir / filename)
        assert img.data is not None
        assert img.path == str(resources_dir / filename)
    elif should_work is False:
        # Must fail with helpful error
        with pytest.raises(UnsupportedFileFormatError) as exc_info:
            nImage(resources_dir / filename)

        error_msg = str(exc_info.value)
        if expected_error_contains:
            for expected_text in expected_error_contains:
                assert expected_text in error_msg
    else:  # "maybe"
        # Can succeed or fail
        try:
            img = nImage(resources_dir / filename)
            assert img.data is not None
        except UnsupportedFileFormatError as e:
            error_msg = str(e)
            # Should contain at least one of the expected error texts
            if expected_error_contains:
                assert any(
                    text in error_msg for text in expected_error_contains
                )


# =============================================================================
# Tests for the layer_* metadata properties
# =============================================================================


class TestLayerMetadataProperties:
    """Direct tests of the nImage.layer_* metadata property accessors."""

    def test_layer_axis_labels_exclude_channel_and_singleton(
        self, resources_dir: Path
    ) -> None:
        # cells3d2ch is (T=1, C=2, Z=60, Y=66, X=85): squeeze drops T,
        # C is excluded from the exposed axis labels.
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        assert img.layer_attrs.axis_labels == ('Z', 'Y', 'X')

    def test_layer_scale_and_units_aligned_with_axis_labels(
        self, resources_dir: Path
    ) -> None:
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        labels = img.layer_attrs.axis_labels
        assert len(img.layer_attrs.scale) == len(labels)
        assert len(img.layer_attrs.units) == len(labels)

    def test_layer_metadata_contains_bioimage_and_raw(
        self, resources_dir: Path
    ) -> None:
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        meta = img.layer_attrs.metadata
        assert meta['nimage'] is img
        assert meta['bioimage'] is img  # the old key
        assert 'raw_image_metadata' in meta
        assert 'ome_metadata' in meta

    def test_properties_match_layer_data_tuple_metadata(
        self, resources_dir: Path
    ) -> None:
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        _, meta, _ = img.get_layer_data_tuples()[0]
        assert meta['scale'] == img.layer_attrs.scale
        assert meta['axis_labels'] == img.layer_attrs.axis_labels
        assert meta['units'] == img.layer_attrs.units
        assert meta['metadata'] is img.layer_attrs.metadata


# =============================================================================
# Tests for get_layer_data_tuples
# =============================================================================


class TestGetLayerDataTuples:
    """Tests for nImage.get_layer_data_tuples method."""

    def test_multichannel_returns_tuple_per_channel(
        self, resources_dir: Path
    ) -> None:
        """Test that multichannel images return one tuple per channel.

        The new API always splits channels, returning separate tuples for each.
        """
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        layer_tuples = img.get_layer_data_tuples()

        # Should return one tuple per channel (2 channels)
        assert len(layer_tuples) == 2

        for data, meta, layer_type in layer_tuples:
            # channel_axis should NOT be in metadata (we split ourselves)
            assert 'channel_axis' not in meta

            # name should be a string (not a list)
            assert isinstance(meta['name'], str)

            # Data should be a list of arrays (multiscale-ready)
            assert isinstance(data, list)
            assert len(data) == 1  # single resolution level
            # Shape should NOT include channel dimension
            assert data[0].shape == (60, 66, 85)  # ZYX only

            # Default layer type is "image"
            assert layer_type == 'image'

    def test_layer_names_include_channel_names(
        self, resources_dir: Path
    ) -> None:
        """Test that layer names include channel names from the file."""
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        layer_tuples = img.get_layer_data_tuples()

        # Extract names from the tuples
        names = [meta['name'] for _, meta, _ in layer_tuples]

        # Channel names from the file are "membrane" and "nuclei"
        assert 'membrane' in names[0]
        assert 'nuclei' in names[1]

    def test_layer_names_matches_tuple_names(
        self, resources_dir: Path
    ) -> None:
        """Test that layer_names property matches names in get_layer_data_tuples."""
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        layer_tuples = img.get_layer_data_tuples()

        # layer_names should match names baked into the tuples
        assert img.layer_names == [meta['name'] for _, meta, _ in layer_tuples]
        assert len(img.layer_names) == 2
        assert 'membrane' in img.layer_names[0]
        assert 'nuclei' in img.layer_names[1]

    def test_layer_names_single_channel(self, resources_dir: Path) -> None:
        """Test layer_names for a single-channel image."""
        img = nImage(resources_dir / LOGO_PNG)
        assert len(img.layer_names) == 1
        assert img.layer_names[0].endswith(img.path_stem)

    def test_single_channel_image_returns_single_tuple(
        self, resources_dir: Path
    ) -> None:
        """Test that single channel images return single tuple."""
        # PNG is single channel (or RGB treated as single layer)
        img = nImage(resources_dir / LOGO_PNG)
        layer_tuples = img.get_layer_data_tuples()

        # Single channel should return single tuple
        assert len(layer_tuples) == 1

        data, meta, layer_type = layer_tuples[0]
        assert 'channel_axis' not in meta
        assert layer_type == 'image'

    def test_scale_preserved_in_tuples(self, resources_dir: Path) -> None:
        """Test that scale metadata is preserved in each tuple."""
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        layer_tuples = img.get_layer_data_tuples()

        for _, meta, _ in layer_tuples:
            # Scale should be preserved in each layer
            assert 'scale' in meta
            # Original has physical pixel sizes, so scale should have values
            assert len(meta['scale']) > 0

    def test_colormap_cycling_for_images(self, resources_dir: Path) -> None:
        """Test that image layers get colormaps based on napari's defaults.

        - 1 channel → gray
        - 2 channels → magenta, green (MAGENTA_GREEN)
        - 3+ channels → cycles through CYMRGB
        """
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        layer_tuples = img.get_layer_data_tuples()

        # Extract colormaps from the tuples
        colormaps = [meta.get('colormap') for _, meta, _ in layer_tuples]

        # 2 channels should use MAGENTA_GREEN
        assert colormaps[0] == 'magenta'
        assert colormaps[1] == 'green'

    def test_colormap_single_channel_is_gray(
        self, resources_dir: Path
    ) -> None:
        """Test that single channel images get gray colormap."""
        import numpy as np
        import xarray as xr

        # Create nImage directly with single channel data (no Channel dimension)
        mock_data = xr.DataArray(
            np.zeros((10, 10)),
            dims=['Y', 'X'],
        )
        img = nImage(mock_data)

        layer_tuples = img.get_layer_data_tuples()
        assert len(layer_tuples) == 1
        assert layer_tuples[0][1]['colormap'] == 'gray'

    def test_colormap_three_plus_channels_uses_multi_channel_cycle(
        self, resources_dir: Path
    ) -> None:
        """Test that 3+ channel images cycle through MULTI_CHANNEL_CYCLE."""
        import numpy as np
        import xarray as xr
        from bioio_base.dimensions import DimensionNames

        from ndevio.utils._colormap_utils import MULTI_CHANNEL_CYCLE

        # Create nImage directly with 4 channel data
        mock_data = xr.DataArray(
            np.zeros((4, 10, 10)),
            dims=[DimensionNames.Channel, 'Y', 'X'],
            coords={DimensionNames.Channel: ['ch0', 'ch1', 'ch2', 'ch3']},
        )
        img = nImage(mock_data)

        layer_tuples = img.get_layer_data_tuples()
        colormaps = [meta.get('colormap') for _, meta, _ in layer_tuples]

        # Should cycle through MULTI_CHANNEL_CYCLE (CMYBGR)
        assert colormaps[0] == MULTI_CHANNEL_CYCLE[0]  # cyan
        assert colormaps[1] == MULTI_CHANNEL_CYCLE[1]  # magenta
        assert colormaps[2] == MULTI_CHANNEL_CYCLE[2]  # yellow
        assert colormaps[3] == MULTI_CHANNEL_CYCLE[3]  # blue

    @pytest.mark.parametrize(
        ('images', 'expected'),
        [('b', ['gray']), ('ac', ['magenta', 'green'])],
    )
    def test_labels_channels_take_no_color(
        self, images: str, expected: list[str]
    ) -> None:
        data = xr.DataArray(
            np.zeros((3, 10, 10), dtype='uint8'),
            dims=['C', 'Y', 'X'],
            coords={'C': ['a', 'b', 'c']},
        )
        types: dict[str, LayerName] = {
            c: 'image' if c in images else 'labels' for c in 'abc'
        }
        layers = nImage(data).get_layer_data_tuples(channel_types=types)
        colormaps = [kw['colormap'] for _, kw, t in layers if t == 'image']
        assert colormaps == expected

    def test_a_channel_name_does_not_make_labels(self) -> None:
        data = xr.DataArray(
            np.zeros((2, 10, 10)),
            dims=['C', 'Y', 'X'],
            coords={'C': ['label-free', 'mask']},
        )
        layers = nImage(data).get_layer_data_tuples()
        assert [kind for *_, kind in layers] == ['image', 'image']

    def test_channel_types(self, resources_dir: Path) -> None:
        """Test that channel_types parameter sets the type of a channel."""
        import numpy as np
        import xarray as xr
        from bioio_base.dimensions import DimensionNames

        # Create nImage directly with mock data
        mock_data = xr.DataArray(
            np.zeros((2, 10, 10)),
            dims=[DimensionNames.Channel, 'Y', 'X'],
            coords={DimensionNames.Channel: ['intensity', 'mask']},
        )
        img = nImage(mock_data)

        # Override: set both channels to labels
        layer_tuples = img.get_layer_data_tuples(
            channel_types={'intensity': 'labels', 'mask': 'labels'}
        )

        # Both should be labels due to override
        assert layer_tuples[0][2] == 'labels'
        assert layer_tuples[1][2] == 'labels'

    def test_labels_do_not_get_colormap(self, resources_dir: Path) -> None:
        """Test that labels layers don't get colormap metadata."""
        import numpy as np
        import xarray as xr
        from bioio_base.dimensions import DimensionNames

        # Create nImage directly with a labels channel
        mock_data = xr.DataArray(
            np.zeros((1, 10, 10)),
            dims=[DimensionNames.Channel, 'Y', 'X'],
            coords={DimensionNames.Channel: ['segmentation']},
        )
        img = nImage(mock_data)

        layer_tuples = img.get_layer_data_tuples(layer_type='labels')

        assert layer_tuples[0][2] == 'labels'
        # Labels should not have colormap
        assert 'colormap' not in layer_tuples[0][1]

    def test_layer_type_override_all_channels(
        self, resources_dir: Path
    ) -> None:
        """Test that layer_type parameter overrides all channels."""
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        layer_tuples = img.get_layer_data_tuples(layer_type='labels')

        # All channels should be labels due to override
        assert len(layer_tuples) == 2
        for _, meta, layer_type in layer_tuples:
            assert layer_type == 'labels'
            # Labels should not have colormap
            assert 'colormap' not in meta

    def test_layer_type_overrides_channel_types(
        self, resources_dir: Path
    ) -> None:
        """Test that layer_type takes precedence over channel_types."""
        import numpy as np
        import xarray as xr
        from bioio_base.dimensions import DimensionNames

        # Create nImage directly with mock data
        mock_data = xr.DataArray(
            np.zeros((2, 10, 10)),
            dims=[DimensionNames.Channel, 'Y', 'X'],
            coords={DimensionNames.Channel: ['intensity', 'mask']},
        )
        img = nImage(mock_data)

        # Even though channel_types says "intensity" should be image,
        # layer_type="labels" should override everything
        layer_tuples = img.get_layer_data_tuples(
            layer_type='labels',
            channel_types={'intensity': 'image', 'mask': 'image'},
        )

        # Both should be labels due to layer_type override
        assert layer_tuples[0][2] == 'labels'

    def test_channel_kwargs_override_metadata(
        self, resources_dir: Path
    ) -> None:
        """Test that channel_kwargs overrides default metadata."""
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        layer_tuples = img.get_layer_data_tuples(
            channel_kwargs={
                img.channel_names[0]: {
                    'colormap': 'blue',
                    'contrast_limits': (0, 1000),
                },
                img.channel_names[1]: {
                    'opacity': 0.5,
                },
            }
        )

        assert len(layer_tuples) == 2
        # First channel should have overridden colormap and contrast_limits
        assert layer_tuples[0][1]['colormap'] == 'blue'
        assert layer_tuples[0][1]['contrast_limits'] == (0, 1000)
        # Second channel should have opacity override but default colormap
        assert layer_tuples[1][1]['opacity'] == 0.5
        assert (
            layer_tuples[1][1]['colormap'] == 'green'
        )  # default for 2-channel


def test_set_scene_invalidates_cached_layer_data(resources_dir: Path) -> None:
    """Switching scenes clears the lazy reference_xarray / layer_data caches.

    Regression test: the scene widget previously had to clear these privates
    by hand, and the reader's open-all-scenes path never did — returning
    stale scene-0 data for every scene. ``set_scene`` now owns the
    invalidation so every caller reloads the new scene.
    """
    img = nImage(resources_dir / CZI_FILE)
    assert len(img.scenes) > 1

    # Prime the caches on the current scene
    img.get_layer_data_tuples()
    assert img._reference_xarray is not None
    assert img._layer_data is not None
    assert img._layer_attrs is not None

    img.set_scene(1)

    # Caches must be invalidated so the next access reloads the new scene
    assert img._reference_xarray is None
    assert img._layer_data is None
    assert img._layer_attrs is None

    # And data reloads lazily for the new scene
    assert img.reference_xarray is not None
    assert img.layer_attrs.scale is not None
    assert img._layer_attrs is not None


class TestNonPathImageHandling:
    """Tests for handling non-path inputs (arrays)."""

    def test_array_input(self) -> None:
        """Arrays open without a path or a file reader."""
        arr = np.arange(100, dtype=np.uint8).reshape(10, 10)

        img = nImage(arr)

        assert img.path is None
        np.testing.assert_array_equal(img.data.squeeze(), arr)

    def test_unsupported_array_raises_without_suggestions(self) -> None:
        """Test that unsupported arrays raise error without plugin suggestions."""
        # Create something that will fail
        with pytest.raises(UnsupportedFileFormatError) as exc_info:
            # Pass an invalid object
            nImage('this_is_not_a_valid_input.fake')

        # Error should be raised but without custom suggestions since it's not a path
        error_msg = str(exc_info.value)
        assert (
            'fake' in error_msg.lower() or 'unsupported' in error_msg.lower()
        )


class TestReaderParameter:
    """Tests for which bioio reader opens the image."""

    def test_bioio_picks_the_reader_by_default(
        self, resources_dir: Path
    ) -> None:
        """Without ``reader``, bioio's own priority applies."""
        img = nImage(resources_dir / CELLS3D2CH_OME_TIFF)
        assert img.reader.name == 'bioio_ome_tiff'

    def test_explicit_reader_is_used(self, resources_dir: Path) -> None:
        """An explicit reader wins over the one bioio would pick."""
        from bioio_tifffile import Reader as TifffileReader

        img = nImage(
            resources_dir / CELLS3D2CH_OME_TIFF, reader=TifffileReader
        )
        assert img.reader.name == 'bioio_tifffile'

    def test_explicit_reader_that_fails_raises(
        self, resources_dir: Path
    ) -> None:
        """No other reader is tried, and the error is about this reader."""
        from bioio_czi import Reader as CziReader

        with pytest.raises(UnsupportedFileFormatError) as exc_info:
            nImage(resources_dir / CELLS3D2CH_OME_TIFF, reader=CziReader)

        assert 'specified readers' in str(exc_info.value)

    def test_own_chunk_dims_are_kept(self, resources_dir: Path) -> None:
        """Loading plane by plane is only the default."""
        img = nImage(
            resources_dir / CELLS3D2CH_OME_TIFF, chunk_dims=['Z', 'Y', 'X']
        )
        assert img.dask_data.chunks[2][0] == img.dims.Z > 1

    @pytest.mark.parametrize('as_list', [False, True])
    def test_explicit_reader_without_chunk_dims(
        self,
        make_ome_zarr: Callable[[str], Path],
        serve_directory: Callable[[Path], str],
        as_list: bool,
    ) -> None:
        """A reader that doesn't take ``chunk_dims`` still opens the image.

        The URL has no extension, so bioio can't pick the reader itself and
        hide a failure of the explicit one.
        """
        from bioio_ome_zarr import Reader as ZarrReader

        store = make_ome_zarr('0.4')
        store.rename(store.with_name('0'))
        url = f'{serve_directory(store.parent)}/0'

        img = nImage(url, reader=[ZarrReader] if as_list else ZarrReader)

        assert isinstance(img.reader, ZarrReader)
        assert img.shape == (1, 2, 1, 16, 16)

    def test_mixed_reader_list_keeps_plane_chunks(
        self, resources_dir: Path
    ) -> None:
        """One reader without ``chunk_dims`` doesn't drop it for the others."""
        from bioio_ome_zarr import Reader as ZarrReader
        from bioio_tifffile import Reader as TifffileReader

        img = nImage(
            resources_dir / 'cells3d2ch_legacy.tiff',
            reader=[ZarrReader, TifffileReader],
        )

        assert isinstance(img.reader, TifffileReader)
        assert img.dims.Z > 1
        assert img.dask_data.chunks[2][0] == 1

    def test_empty_reader_list_raises(self, resources_dir: Path) -> None:
        """An empty list is an error, not a request for the default reader."""
        with pytest.raises(TypeError, match='non-empty sequence'):
            nImage(resources_dir / 'cells3d2ch_legacy.tiff', reader=[])


class TestFitsInMemory:
    """Tests for nImage._fits_in_memory memory-loading policy."""

    def test_array_backed_always_fits(self) -> None:
        """Array-backed nImage (path=None) should always fit in memory."""
        import numpy as np

        img = nImage(np.zeros((10, 10), dtype=np.uint8))
        assert img._fits_in_memory() is True

    def test_small_image_fits(self, tmp_path: Path) -> None:
        """A small image whose uncompressed size is within limits fits eagerly."""
        import numpy as np
        import tifffile

        path = tmp_path / 'small.tif'
        tifffile.imwrite(str(path), np.zeros((5, 5), dtype=np.uint8))

        with mock.patch(
            'psutil.virtual_memory',
            return_value=mock.Mock(available=int(1e10)),
        ):
            img = nImage(path)
            assert img._fits_in_memory() is True

    def test_exceeds_memory_percentage_returns_false(
        self, tmp_path: Path
    ) -> None:
        """Image whose uncompressed size exceeds 30% of available RAM → dask."""
        import numpy as np
        import tifffile

        # 50×50×50×uint32 = 500 KB uncompressed
        path = tmp_path / 'medium.tif'
        tifffile.imwrite(str(path), np.zeros((50, 50, 50), dtype=np.uint32))

        # 30% of 1 MB = 300 KB < 500 KB → should not fit
        with mock.patch(
            'psutil.virtual_memory', return_value=mock.Mock(available=int(1e6))
        ):
            img = nImage(path)
            assert img._fits_in_memory() is False

    def test_missing_max_in_mem_setting_falls_back_to_default(
        self, tmp_path: Path
    ) -> None:
        """Missing napari settings should fall back to the 8 GB default."""
        from types import SimpleNamespace

        import numpy as np
        import tifffile

        path = tmp_path / 'small.tif'
        tifffile.imwrite(str(path), np.zeros((5, 5), dtype=np.uint8))

        with (
            mock.patch(
                'ndevio._settings.get_ndevio_settings',
                return_value=SimpleNamespace(
                    reader=SimpleNamespace(max_in_mem_gb=8.0),
                ),
            ),
            mock.patch(
                'psutil.virtual_memory',
                return_value=mock.Mock(available=int(1e10)),
            ),
        ):
            img = nImage(path)
            assert img._fits_in_memory() is True


# =============================================================================
# Regression tests: compressed files
# =============================================================================


def test_compressed_int32_tiff_uses_dask(tmp_path: Path) -> None:
    """Regression: a compressed int32 TIFF must be loaded as dask even when
    its on-disk size is well below the in-memory threshold.

    An 18.9 MB LZW-compressed int32 file expands to ~288 MB in RAM.
    The old code compared the compressed *filesystem* size against the
    threshold; a 19 MB file would always pass and be loaded eagerly.
    The fix uses ``xarray_dask_data.nbytes`` (= shape × dtype.itemsize)
    so the uncompressed footprint is used for the decision.
    """
    import math

    import numpy as np
    import tifffile

    # All-zeros data compresses to near-nothing with LZW: small, quick write.
    # Shape gives ~288 MB uncompressed. We mock available RAM to 500 MB so
    # that 30% = 150 MB < 288 MB, which forces dask regardless of threshold.
    # Without the uncompressed_bytes fix, disk_size (~KB) would be used and
    # the tiny file would be loaded eagerly.
    shape = (200, 600, 600)

    path = tmp_path / 'big_uncompressed.tif'
    tifffile.imwrite(
        str(path), np.zeros(shape, dtype=np.int32), compression='lzw'
    )

    disk_size = path.stat().st_size
    uncompressed = math.prod(shape) * np.dtype(np.int32).itemsize
    assert disk_size < uncompressed // 100, (
        'test precondition: compressed file must be tiny vs uncompressed'
    )

    import dask.array as da

    # Mock RAM so the memory-fraction check forces dask (288 MB > 30% of 500 MB).
    # This isolates the test from machine memory and makes it deterministic.
    with mock.patch(
        'psutil.virtual_memory', return_value=mock.Mock(available=int(500e6))
    ):
        img = nImage(path)

        assert isinstance(img.reference_xarray.data, da.Array), (
            f'Expected dask array, got {type(img.reference_xarray.data)}'
        )

        tuples = img.get_layer_data_tuples()
        assert len(tuples) == 1
        data_out, _, _ = tuples[0]
        assert isinstance(data_out, list)
        assert isinstance(data_out[0], da.Array), (
            f'Expected dask array in layer tuple, got {type(data_out[0])}'
        )


def test_names_do_not_make_labels(tmp_path: Path) -> None:
    """Other software doesn't say which channels are labels, so ask for it."""
    data = np.eye(10, dtype=np.int32)
    path = tmp_path / 'cells_mask.tif'
    tifffile.imwrite(path, data)
    img = nImage(path)
    ((_, _, kind),) = img.get_layer_data_tuples()
    assert kind == 'image'
    ((_, _, kind),) = img.get_layer_data_tuples(layer_type='labels')
    assert kind == 'labels'


def test_dask_chunks_are_per_plane(tmp_path: Path) -> None:
    """Verify that dask-loaded TIFFs have per-Z-plane chunks (not the whole volume).

    bioio-base's DEFAULT_CHUNK_DIMS = ["Z","Y","X"] creates one dask task per
    (T,C) pair — every Z-slice decompresses the full ZYX volume.  nImage
    overrides this with chunk_dims=["Y","X"] so each task is a single page.

    For a (Z=8, Y=64, X=64) file the resulting dask array should have chunks
    (1, 64, 64), not (8, 64, 64).
    """
    import dask.array as da
    import numpy as np
    import tifffile

    # 100 planes × 64 × 64 × uint16 = 800 KB uncompressed.
    # With 1 MB available, 30 % = 300 KB < 800 KB → forced to dask.
    shape = (100, 64, 64)  # Z, Y, X
    path = tmp_path / 'zyx_chunk_test.tiff'
    tifffile.imwrite(str(path), np.zeros(shape, dtype=np.uint16))

    # Force dask: mock available RAM so the memory-fraction check triggers.
    with mock.patch(
        'psutil.virtual_memory', return_value=mock.Mock(available=int(1e6))
    ):
        img = nImage(path)
        tuples = img.get_layer_data_tuples()

    data_out, _, _ = tuples[0]
    # layer_data is always a list (multiscale-compatible); [0] is level 0.
    arr = data_out[0]
    assert isinstance(arr, da.Array), f'Expected dask array, got {type(arr)}'

    z_chunk, y_chunk, x_chunk = (sizes[0] for sizes in arr.chunks)
    assert z_chunk == 1, (
        f'Expected Z-chunk=1 (per-plane), got {z_chunk}. '
        'chunk_dims override to ["Y","X"] may not be working.'
    )
    assert y_chunk == 64
    assert x_chunk == 64


class TestSamplesDim:
    """TIFFs whose Samples dim is not a plain (Y, X, 3) image (ndevio#73)."""

    @staticmethod
    def _layers(path: Path) -> list[Any]:
        from napari.layers import Layer

        # Creating the layers is the check: napari refuses axis labels,
        # scale or units that do not match the data, and rgb data it
        # cannot draw.
        return [
            Layer.create(*ldt) for ldt in nImage(path).get_layer_data_tuples()
        ]

    def test_stack_of_rgb_pages_is_one_rgb_layer(self, tmp_path: Path) -> None:
        import tifffile

        path = tmp_path / 'rgb_stack.tif'
        tifffile.imwrite(
            path, np.zeros((4, 16, 16, 3), 'uint8'), photometric='rgb'
        )

        img = nImage(path)
        assert img.is_rgb
        assert img.layer_attrs.axis_labels == ('-3', 'Y', 'X')

        (layer,) = self._layers(path)
        assert layer.rgb
        assert layer.ndim == 3
        assert layer.data.shape == (4, 16, 16, 3)

    def test_planar_rgb_is_one_rgb_layer(self, tmp_path: Path) -> None:
        import tifffile

        # The colours come first in the file: (S, Y, X).
        path = tmp_path / 'planar.tif'
        data = np.arange(3 * 16 * 16, dtype='uint16').reshape(3, 16, 16)
        tifffile.imwrite(
            path, data, photometric='rgb', planarconfig='separate'
        )

        assert nImage(path).reader.dims.order == 'SYX'
        (layer,) = self._layers(path)
        assert layer.rgb
        np.testing.assert_array_equal(layer.data, np.moveaxis(data, 0, -1))

    def test_layer_names_do_not_load_the_data(self, tmp_path: Path) -> None:
        import tifffile

        path = tmp_path / 'rgb.tif'
        tifffile.imwrite(
            path, np.zeros((16, 16, 3), 'uint8'), photometric='rgb'
        )

        img = nImage(path)
        assert img.layer_names == ['rgb']
        assert img._reference_xarray is None

    def test_samples_that_are_not_rgb_open_as_a_stack(
        self, tmp_path: Path
    ) -> None:
        import tifffile

        # Tagged as RGB with 5 samples per pixel, like a (C, Z, Y, X) stack
        # saved with the wrong photometric tag.
        path = tmp_path / 'not_rgb.tif'
        tifffile.imwrite(
            path,
            np.zeros((3, 5, 16, 16), 'uint8'),
            photometric='rgb',
            planarconfig='separate',
        )

        img = nImage(path)
        assert 'S' in img.dims.order
        assert not img.is_rgb
        assert img.layer_attrs.axis_labels == ('-3', 'Y', 'X')
        assert len(img.layer_names) == 3

        layers = self._layers(path)
        assert len(layers) == 3
        for layer in layers:
            assert not layer.rgb
            assert layer.data.shape == (5, 16, 16)


class TestImageHelpers:
    """What replaces the functions in ndevio.helpers."""

    def test_channel_names(self) -> None:
        img = nImage(np.zeros((1, 2, 1, 4, 4)), channel_names=['a', 'b'])
        assert img.channel_names == ['a', 'b']
        assert all(type(name) is str for name in img.channel_names)

    def test_channel_names_rgb(self, resources_dir: Path) -> None:
        """Every name is a channel that can be read."""
        img = nImage(resources_dir / RGB_TIFF)
        assert len(img.channel_names) == img.dims.C == 1

    @pytest.mark.parametrize(
        ('shape', 'dims'),
        [((1, 2, 5, 10, 10), 'ZYX'), ((3, 2, 1, 10, 10), 'TYX')],
    )
    def test_squeezed_dims(self, shape: tuple[int, ...], dims: str) -> None:
        assert nImage(np.zeros(shape)).squeezed_dims == dims

    def test_squeezed_dims_rgb(self, resources_dir: Path) -> None:
        assert nImage(resources_dir / RGB_TIFF).squeezed_dims == 'YX'

    def test_id_string_without_ome_metadata(self) -> None:
        img = nImage(np.zeros((2, 2)))
        assert img.create_id_string('test_id') == 'test_id__0__Image:0'

    def test_id_string_uses_the_ome_name(self, tmp_path: Path) -> None:
        path = tmp_path / 'test.tiff'
        OmeTiffWriter.save(np.zeros((2, 2)), path, image_name='test_image')
        img = nImage(path)
        assert img.create_id_string('test_id') == 'test_id__0__test_image'


@pytest.mark.parametrize('name', ['scale', 'units', 'axis_labels', 'metadata'])
def test_old_layer_properties_warn(name: str) -> None:
    img = nImage(np.zeros((4, 4)))
    with pytest.warns(
        FutureWarning,
        match=rf'as early as 2027-Q2. Please use nImage\.layer_attrs\.{name} ',
    ) as record:
        old = getattr(img, f'layer_{name}')
    assert old is getattr(img.layer_attrs, name)
    assert record[0].filename == __file__


def test_making_layers_uses_no_deprecated_properties() -> None:
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='nImage.layer_')
        assert nImage(np.zeros((2, 4, 4))).get_layer_data_tuples()


def test_pixels_are_in_memory_once(tmp_path: Path) -> None:
    """bioio's dask arrays would hold copies of the pixels it has read."""
    pixels = np.random.default_rng(0).integers(0, 99, (2, 5, 256, 256), 'u2')
    path = tmp_path / 'image.ome.tif'
    OmeTiffWriter.save(pixels, path, dim_order='CZYX')
    nImage(path).get_layer_data_tuples()  # imports take memory too
    tracemalloc.start()
    try:
        img = nImage(path)
        names = img.channel_names
        layers = img.get_layer_data_tuples()
        gc.collect()
        held, _ = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert pixels.nbytes <= held < 1.5 * pixels.nbytes
    assert np.shares_memory(layers[0][0][0], img.data)
    assert img.channel_names == names
    np.testing.assert_array_equal(img.dask_data.compute()[0], pixels)
