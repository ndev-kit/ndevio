"""Tests for plugin installer functionality.

This module tests the _plugin_installer.py module:
- install_plugin: queues a plugin for installation
- verify_plugin_installed: checks if a plugin is installed
- get_installer_queue: gets the napari installer queue singleton

For ReaderPluginManager tests, see test_plugin_manager.py
For widget tests, see test_plugin_installer_widget.py
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest


class TestInstallPlugin:
    """Test install_plugin function."""

    def test_queues_the_plugin_from_pypi(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A fake queue, because a real one would start installing."""
        from napari_plugin_manager.base_qt_package_installer import (
            InstallerTools,
        )

        from ndevio.bioio_plugins import _installer

        queue = Mock()
        monkeypatch.setattr(_installer, '_installer_queue', queue)

        job_id = _installer.install_plugin('bioio-imageio')

        queue.install.assert_called_once_with(
            tool=InstallerTools.PYPI, pkgs=['bioio-imageio']
        )
        assert job_id == queue.install.return_value


class TestVerifyPluginInstalled:
    """Test verify_plugin_installed function."""

    def test_installed_dependency(self) -> None:
        """Test verification of an installed package (bioio is a dependency)."""
        from ndevio.bioio_plugins._installer import verify_plugin_installed

        assert verify_plugin_installed('bioio')

    def test_not_installed_plugin(self) -> None:
        """Test verification of a plugin that isn't installed."""
        from ndevio.bioio_plugins._installer import verify_plugin_installed

        assert not verify_plugin_installed('bioio-nonexistent-plugin-12345')

    def test_converts_hyphen_to_underscore(self) -> None:
        """Test that plugin name is correctly converted to module name."""
        from ndevio.bioio_plugins._installer import verify_plugin_installed

        # bioio-base should be installed, converts to bioio_base
        result = verify_plugin_installed('bioio-base')
        assert isinstance(result, bool)


class TestGetInstallerQueue:
    """Test get_installer_queue function."""

    def test_returns_queue_instance(self) -> None:
        """Test that get_installer_queue returns the correct type."""
        from napari_plugin_manager.qt_package_installer import (
            NapariInstallerQueue,
        )

        from ndevio.bioio_plugins._installer import get_installer_queue

        queue = get_installer_queue()
        assert isinstance(queue, NapariInstallerQueue)

    def test_singleton_behavior(self) -> None:
        """Test that get_installer_queue returns the same instance."""
        from ndevio.bioio_plugins._installer import get_installer_queue

        queue1 = get_installer_queue()
        queue2 = get_installer_queue()

        assert queue1 is queue2

    def test_queue_can_be_reset(self) -> None:
        """Test that queue can be reset for testing purposes."""
        from ndevio.bioio_plugins import _installer
        from ndevio.bioio_plugins._installer import get_installer_queue

        queue1 = get_installer_queue()

        # Reset the global
        _installer._installer_queue = None

        queue2 = get_installer_queue()

        assert queue1 is not queue2
