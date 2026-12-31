"""Tests for _bioio_plugin_utils module.

This module tests:
- suggest_plugins_for_path: maps file extensions to bioio plugin names
- format_plugin_installation_message: formats installation instructions
- BIOIO_PLUGINS: the plugin metadata registry
"""

from __future__ import annotations

import pytest


class TestSuggestPluginsForPath:
    """Test suggest_plugins_for_path function."""

    @pytest.mark.parametrize(
        ('filename', 'expected_plugins'),
        [
            ('test.czi', ['bioio-czi', 'bioio-bioformats']),
            ('test.lif', ['bioio-lif', 'bioio-bioformats']),
            ('test.nd2', ['bioio-nd2', 'bioio-bioformats']),
            ('test.dv', ['bioio-dv', 'bioio-bioformats']),
            ('test.xyz', []),  # Unsupported returns empty
        ],
    )
    def test_extension_to_plugin_mapping(
        self, filename: str, expected_plugins: list[str]
    ) -> None:
        """Test that file extensions map to correct plugin suggestions."""
        from ndevio.bioio_plugins._utils import suggest_plugins_for_path

        plugins = suggest_plugins_for_path(filename)
        assert plugins == expected_plugins

    def test_tiff_suggests_multiple_plugins(self) -> None:
        """Test that TIFF files suggest all TIFF-compatible plugins."""
        from ndevio.bioio_plugins._utils import suggest_plugins_for_path

        plugins = suggest_plugins_for_path('test.tiff')

        # TIFF has multiple compatible readers
        assert 'bioio-ome-tiff' in plugins
        assert 'bioio-tifffile' in plugins
        assert 'bioio-tiff-glob' in plugins


class TestFormatPluginInstallationMessage:
    """Test format_plugin_installation_message function."""

    def test_message_with_installable_plugins(self) -> None:
        """Test message includes plugin name and install command."""
        from ndevio.bioio_plugins._utils import (
            format_plugin_installation_message,
        )

        message = format_plugin_installation_message(
            filename='test.nd2',
            suggested_plugins=['bioio-nd2'],
            installed_plugins=set(),  # Not installed
            installable_plugins=['bioio-nd2'],
        )

        assert 'bioio-nd2' in message
        assert 'pip install' in message or 'conda install' in message

    def test_message_for_unsupported_extension(self) -> None:
        """Test message for extension with no known plugins."""
        from ndevio.bioio_plugins._utils import (
            format_plugin_installation_message,
        )

        message = format_plugin_installation_message(
            filename='test.xyz',
            suggested_plugins=[],
            installed_plugins=set(),
            installable_plugins=[],
        )

        assert 'No bioio plugins found' in message or '.xyz' in message
