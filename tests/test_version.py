from __future__ import annotations

import ndevio


def test_version() -> None:
    assert ndevio.__version__ != 'unknown'
