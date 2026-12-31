"""Pytest configuration for ndevio tests."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from typing import Any

import numpy as np
import pytest
import zarr


@pytest.fixture
def resources_dir() -> Path:
    """Return path to test resources directory."""
    return Path(__file__).parent / 'resources'


class _QuietHandler(SimpleHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass


@pytest.fixture
def serve_directory() -> Iterator[Callable[[Path], str]]:
    """Serve a directory over HTTP on localhost and return its base URL.

    Exercises the remote code path without depending on a public server.
    """
    servers = []

    def _serve(directory: Path) -> str:
        handler = partial(_QuietHandler, directory=str(directory))
        server = ThreadingHTTPServer(('127.0.0.1', 0), handler)
        # Shutting down waits for one poll, 0.5 s by default.
        Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
        servers.append(server)
        return f'http://127.0.0.1:{server.server_port}'

    yield _serve

    for server in servers:
        server.shutdown()
        server.server_close()


@pytest.fixture
def make_ome_zarr(tmp_path: Path) -> Callable[[str], Path]:
    """Write a small 2-channel TCZYX store laid out as an old OME-Zarr version."""

    def _make(version: str) -> Path:
        path = tmp_path / f'v{version}.zarr'
        group = zarr.open_group(path, mode='w', zarr_format=2)
        group.create_array('0', data=np.zeros((1, 2, 1, 16, 16), 'uint16'))

        multiscale: dict[str, Any] = {
            'version': version,
            'datasets': [{'path': '0'}],
        }
        if version == '0.3':  # axes are plain strings
            multiscale['axes'] = list('tczyx')
        elif version == '0.4':  # axes are dicts, and datasets have a scale
            types = ['time', 'channel', 'space', 'space', 'space']
            multiscale['axes'] = [
                {'name': name, 'type': kind}
                for name, kind in zip('tczyx', types, strict=True)
            ]
            multiscale['datasets'][0]['coordinateTransformations'] = [
                {'type': 'scale', 'scale': [1.0, 1.0, 1.0, 0.5, 0.5]}
            ]
        group.attrs['multiscales'] = [multiscale]
        return path

    return _make
