from typing import TYPE_CHECKING

try:  # noqa: D104
    from ._version import version as __version__
except ImportError:
    __version__ = 'unknown'

if TYPE_CHECKING:
    from .nimage import nImage as nImage
    from .utils import helpers as helpers
    from .utils._layer_types import LayerData as LayerData
    from .writers._ome_tiff import (
        write_layers_to_ome_tiff as write_layers_to_ome_tiff,
    )
    from .writers._ome_zarr import (
        write_layers_to_ome_zarr as write_layers_to_ome_zarr,
    )


def __getattr__(name: str) -> object:
    """Lazily import heavy submodules to speed up package import."""
    if name == 'nImage':
        from .nimage import nImage

        return nImage
    if name == 'LayerData':
        from .utils._layer_types import LayerData

        return LayerData
    if name == 'helpers':
        from .utils import helpers

        return helpers
    if name == 'write_layers_to_ome_tiff':
        from .writers._ome_tiff import write_layers_to_ome_tiff

        return write_layers_to_ome_tiff
    if name == 'write_layers_to_ome_zarr':
        from .writers._ome_zarr import write_layers_to_ome_zarr

        return write_layers_to_ome_zarr
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')


__all__ = [
    'LayerData',
    '__version__',
    'helpers',
    'nImage',
    'write_layers_to_ome_tiff',
    'write_layers_to_ome_zarr',
]
