"""Tests for _layer_utils module."""

from __future__ import annotations


class TestBuildLayerTuple:
    """Tests for build_layer_tuple function."""

    def test_basic_structure(self) -> None:
        """Test basic layer tuple structure."""
        import numpy as np

        from ndevio.utils._layer_utils import build_layer_tuple

        data = np.zeros((10, 10))
        result = build_layer_tuple(
            data,
            layer_type='image',
            name='test_layer',
            metadata={'key': 'value'},
            scale=(1.0, 1.0),
            axis_labels=('Y', 'X'),
            units=(None, None),
        )

        assert len(result) == 3
        assert result[2] == 'image'
        assert result[1]['name'] == 'test_layer'
        assert result[1]['scale'] == (1.0, 1.0)
        assert result[1]['axis_labels'] == ('Y', 'X')
        assert result[1]['units'] == (None, None)
        assert result[1]['metadata'] == {'key': 'value'}

    def test_includes_units_when_provided(self) -> None:
        """Test that units are included in metadata."""
        import numpy as np

        from ndevio.utils._layer_utils import build_layer_tuple

        data = np.zeros((10, 10))
        result = build_layer_tuple(
            data,
            layer_type='image',
            name='test',
            metadata={},
            scale=(1.0, 1.0),
            axis_labels=('Y', 'X'),
            units=('µm', 'µm'),
        )

        assert result[1]['units'] == ('µm', 'µm')

    def test_rgb_flag_set(self) -> None:
        """Test that RGB flag is set correctly."""
        import numpy as np

        from ndevio.utils._layer_utils import build_layer_tuple

        data = np.zeros((10, 10, 3))
        result = build_layer_tuple(
            data,
            layer_type='image',
            name='rgb_image',
            metadata={},
            scale=(1.0, 1.0),
            axis_labels=('Y', 'X'),
            units=(None, None),
            rgb=True,
        )

        assert result[1]['rgb'] is True
        assert (
            'colormap' not in result[1]
        )  # RGB images shouldn't have colormap

    def test_image_gets_colormap(self) -> None:
        """Test that non-RGB images get colormap."""
        import numpy as np

        from ndevio.utils._layer_utils import build_layer_tuple

        data = np.zeros((10, 10))
        result = build_layer_tuple(
            data,
            layer_type='image',
            name='test',
            metadata={},
            scale=(1.0, 1.0),
            axis_labels=('Y', 'X'),
            units=(None, None),
        )

        assert 'colormap' in result[1]
        assert 'blending' in result[1]

    def test_labels_no_colormap(self) -> None:
        """Test that labels don't get colormap."""
        import numpy as np

        from ndevio.utils._layer_utils import build_layer_tuple

        data = np.zeros((10, 10), dtype=np.int32)
        result = build_layer_tuple(
            data,
            layer_type='labels',
            name='test',
            metadata={},
            scale=(1.0, 1.0),
            axis_labels=('Y', 'X'),
            units=(None, None),
        )

        assert 'colormap' not in result[1]

    def test_extra_kwargs_override(self) -> None:
        """Test that extra_kwargs override defaults."""
        import numpy as np

        from ndevio.utils._layer_utils import build_layer_tuple

        data = np.zeros((10, 10))
        result = build_layer_tuple(
            data,
            layer_type='image',
            name='test',
            metadata={},
            scale=(1.0, 1.0),
            axis_labels=('Y', 'X'),
            units=(None, None),
            extra_kwargs={'colormap': 'custom', 'visible': False},
        )

        assert result[1]['colormap'] == 'custom'
        assert result[1]['visible'] is False
