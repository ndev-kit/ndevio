"""Tests for the ndevio layer metadata translator.

The translator is exercised through a lightweight stand-in for ``BioImage``,
so the whole OME-Zarr / array-input quirk matrix is covered without real
files.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from ome_types.model import OME, Image, Pixels

from ndevio.utils._layer_metadata import LayerMetadata, build_layer_metadata

# Squeezed dims may still include C (multichannel) and S (samples).  The
# translator excludes C, because channels are split into layers, unless the
# layer is RGB(A): then S is the colour and C stays an axis.
DIMS = ('T', 'C', 'Z', 'Y', 'X')
DIMS_WITH_SAMPLES = ('T', 'C', 'Z', 'Y', 'X', 'S')


class FakeBioImage:
    """Lightweight stand-in for BioImage's metadata accessors.

    ``scale``, ``dimension_properties`` and ``ome_metadata`` behave like the
    real BioImage properties: passing an exception *class* makes the property
    raise it, mirroring the OME-Zarr / array-input quirks.
    """

    def __init__(
        self,
        *,
        scale: Any,
        dimension_properties: Any,
        metadata: Any = None,
        ome_metadata: Any = None,
    ) -> None:
        self._scale = scale
        self._dimension_properties = dimension_properties
        self._metadata = metadata if metadata is not None else {'raw': True}
        self._ome_metadata = ome_metadata

    current_scene_index = 0

    @property
    def scale(self) -> Any:
        return self._raise_if_needed(self._scale)

    @property
    def dimension_properties(self) -> Any:
        return self._raise_if_needed(self._dimension_properties)

    @property
    def metadata(self) -> Any:
        return self._metadata

    @property
    def ome_metadata(self) -> Any:
        return self._raise_if_needed(self._ome_metadata)

    @staticmethod
    def _raise_if_needed(value: Any) -> Any:
        if isinstance(value, type) and issubclass(value, Exception):
            raise value()
        return value


def make_fake_image(
    *,
    scale: Any = None,
    dimension_properties: Any = None,
    metadata: Any = None,
    ome_metadata: Any = None,
) -> FakeBioImage:
    """Build a FakeBioImage, defaulting absent accessors to empty objects."""
    return FakeBioImage(
        scale=scale if scale is not None else SimpleNamespace(),
        dimension_properties=(
            dimension_properties
            if dimension_properties is not None
            else SimpleNamespace()
        ),
        metadata=metadata,
        ome_metadata=ome_metadata,
    )


@pytest.fixture
def image() -> FakeBioImage:
    """An image with full physical metadata for the DIMS dimensions."""
    scale = SimpleNamespace(T=2.0, Z=0.5, Y=0.2, X=0.2)
    dim_props = SimpleNamespace(
        T=SimpleNamespace(unit='s'),
        Z=SimpleNamespace(unit='µm'),
        Y=SimpleNamespace(unit='µm'),
        X=SimpleNamespace(unit='µm'),
    )
    return make_fake_image(
        scale=scale,
        dimension_properties=dim_props,
        metadata={'source': 'fake'},
        ome_metadata={'version': '0.4'},
    )


class TestAxisLabels:
    def test_returns_typed_result(self, image: FakeBioImage) -> None:
        meta = build_layer_metadata(image, DIMS)
        assert isinstance(meta, LayerMetadata)

    def test_excludes_channel(self, image: FakeBioImage) -> None:
        meta = build_layer_metadata(image, DIMS)
        assert meta.axis_labels == ('T', 'Z', 'Y', 'X')

    def test_rgb_excludes_samples_and_keeps_channel(
        self, image: FakeBioImage
    ) -> None:
        meta = build_layer_metadata(image, DIMS_WITH_SAMPLES, rgb=True)
        assert meta.axis_labels == ('T', '-4', 'Z', 'Y', 'X')
        assert len(meta.scale) == len(meta.units) == 5

    def test_samples_that_are_not_rgb_stay_an_axis(
        self, image: FakeBioImage
    ) -> None:
        meta = build_layer_metadata(image, ('C', 'S', 'Y', 'X'))
        assert meta.axis_labels == ('-3', 'Y', 'X')
        assert meta.scale == (1.0, 0.2, 0.2)

    def test_preserves_dims_order(self, image: FakeBioImage) -> None:
        meta = build_layer_metadata(image, ('Y', 'X'))
        assert meta.axis_labels == ('Y', 'X')


class TestScale:
    def test_resolved_per_axis(self, image: FakeBioImage) -> None:
        meta = build_layer_metadata(image, DIMS)
        assert meta.scale == (2.0, 0.5, 0.2, 0.2)

    def test_defaults_to_one_for_missing_axis(
        self, image: FakeBioImage
    ) -> None:
        image._scale = SimpleNamespace(T=2.0)  # only T is known
        meta = build_layer_metadata(image, DIMS)
        assert meta.scale == (2.0, 1.0, 1.0, 1.0)

    @pytest.mark.parametrize('exc', [AttributeError, KeyError, TypeError])
    def test_falls_back_to_ones_when_scale_unavailable(
        self, image: FakeBioImage, exc: type[Exception]
    ) -> None:
        image._scale = exc
        meta = build_layer_metadata(image, DIMS)
        assert meta.scale == (1.0, 1.0, 1.0, 1.0)


class TestUnits:
    def test_resolved_per_axis(self, image: FakeBioImage) -> None:
        meta = build_layer_metadata(image, DIMS)
        assert meta.units == ('s', 'µm', 'µm', 'µm')

    def test_none_for_axis_without_prop(self, image: FakeBioImage) -> None:
        image._dimension_properties = SimpleNamespace(
            T=SimpleNamespace(unit='s')
        )
        meta = build_layer_metadata(image, DIMS)
        assert meta.units == ('s', None, None, None)

    @pytest.mark.parametrize('exc', [AttributeError, KeyError, TypeError])
    def test_falls_back_to_nones_when_properties_unavailable(
        self, image: FakeBioImage, exc: type[Exception]
    ) -> None:
        image._dimension_properties = exc
        meta = build_layer_metadata(image, DIMS)
        assert meta.units == (None, None, None, None)

    @pytest.mark.parametrize(
        ('time_unit', 'x_unit', 'expected'),
        [
            ('ms', 'nm', ('millisecond', 'nanometer')),
            ('s', 'pixel', ('second', None)),
            ('s', 'li', ('second', None)),  # napari refuses lines
        ],
    )
    def test_from_the_metadata_of_an_ome_tiff(
        self,
        time_unit: str,
        x_unit: str,
        expected: tuple[str, ...] | tuple[str, None],
    ) -> None:
        """bioio-ome-tiff gives no units, and no time step."""
        pixels = Pixels(
            dimension_order='XYCZT',
            type='uint8',
            size_x=4,
            size_y=4,
            size_z=1,
            size_c=1,
            size_t=2,
            time_increment=40,
            time_increment_unit=time_unit,
            physical_size_x=0.5,
            physical_size_x_unit=x_unit,
        )
        image = make_fake_image(
            scale=SimpleNamespace(X=0.5),
            metadata=OME(images=[Image(pixels=pixels)]),
        )
        meta = build_layer_metadata(image, ('T', 'Y', 'X'))
        assert meta.units == (expected[0], None, expected[1])
        assert meta.scale == (40, 1.0, 0.5)


class TestMetadata:
    def test_contains_image_and_raw_metadata(
        self, image: FakeBioImage
    ) -> None:
        meta = build_layer_metadata(image, DIMS)
        assert meta.metadata['bioimage'] is image
        assert meta.metadata['raw_image_metadata'] == {'source': 'fake'}

    def test_includes_ome_metadata_when_available(
        self, image: FakeBioImage
    ) -> None:
        meta = build_layer_metadata(image, DIMS)
        assert meta.metadata['ome_metadata'] == {'version': '0.4'}

    def test_omits_ome_metadata_on_notimplemented(
        self, image: FakeBioImage
    ) -> None:
        image._ome_metadata = NotImplementedError
        meta = build_layer_metadata(image, DIMS)
        assert 'ome_metadata' not in meta.metadata
        assert 'raw_image_metadata' in meta.metadata

    @pytest.mark.parametrize('exc', [ValueError, TypeError, KeyError])
    def test_warns_but_keeps_raw_on_unparseable_ome(
        self,
        image: FakeBioImage,
        exc: type[Exception],
        caplog: pytest.LogCaptureFixture,
    ) -> None:
        image._ome_metadata = exc
        with caplog.at_level(
            logging.WARNING, logger='ndevio.utils._layer_metadata'
        ):
            meta = build_layer_metadata(image, DIMS)
        assert 'raw_image_metadata' in meta.metadata
        assert 'ome_metadata' not in meta.metadata
        assert any(
            'Could not parse OME metadata' in r.message for r in caplog.records
        )


class TestAlignment:
    def test_scale_units_aligned_with_axis_labels(
        self, image: FakeBioImage
    ) -> None:
        meta = build_layer_metadata(image, DIMS)
        assert len(meta.scale) == len(meta.axis_labels)
        assert len(meta.units) == len(meta.axis_labels)
