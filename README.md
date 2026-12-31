# ndevio

[![License BSD-3](https://img.shields.io/pypi/l/ndevio.svg?color=green)](https://github.com/ndev-kit/ndevio/raw/main/LICENSE)
[![PyPI](https://img.shields.io/pypi/v/ndevio.svg?color=green)](https://pypi.org/project/ndevio)
[![Python Version](https://img.shields.io/pypi/pyversions/ndevio.svg?color=green)](https://python.org)
[![ci](https://github.com/ndev-kit/ndevio/actions/workflows/ci.yml/badge.svg)](https://github.com/ndev-kit/ndevio/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/ndev-kit/ndevio/branch/main/graph/badge.svg)](https://codecov.io/gh/ndev-kit/ndevio)
[![napari hub](https://img.shields.io/endpoint?url=https://api.napari-hub.org/shields/ndevio)](https://napari-hub.org/plugins/ndevio)
[![npe2](https://img.shields.io/badge/plugin-npe2-blue?link=https://napari.org/stable/plugins/index.html)](https://napari.org/stable/plugins/index.html)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-inverted-border-purple.json)](https://github.com/copier-org/copier)

**A generalized image format reader for napari built on top of [bioio]**

`ndevio` provides flexible, metadata-aware image I/O for images in napari.
Originally developed as part of napari-ndev (as a spiritual successor to [napari-aicsimageio]), `ndevio` has since been separated into its own plugin as part of the [ndev-kit] and is intended to be a feature-rich, metadata-aware image reader for a variety of formats in napari, with a focus on microscopy images.

----------------------------------

## Features

- **Extensive format support** via [bioio] and its plugin system — read OME-TIFF, OME-Zarr, common image and movie formats, proprietary formats (CZI, LIF, ND2), and many more (with bioformats)!
- **Multi-scene handling** — interactive widget for selecting between scenes/positions in multi-scene files
- **Thorough metadata extraction** — extract and apply scale, units, axis labels, metadata (inc. OME) to napari layers
- **Remote file support** — compatible Bioio readers,such as [bioio-ome-zarr], can read from remote filesystems (HTTP, S3, etc.) with dask-backed loading
- **Native multiscale support** — automatically read and display multiscale images when supported by the reader. For best experience, turn on the asynchronous rendering experimental setting in napari.
- **Configurable behavior** via napari Preferences — customize multi-scene handling, memory policy, plugin suggestions, and more
- **Smart plugin installation** — automatic suggestions to install missing bioio reader plugins
- **Programmatic API** — `nImage` class for napari-ready metadata extraction
- **Batch utilities** — legacy widget for batch concatenation (with [nbatch]) and metadata management, with features being superseded by [napari-metadata]
- **Sample data** — demonstrates ndevio metadata handling and capabilities

![napari viewer showing scene selection widget and napari-metadata widget displaying the metadata provided by ndevio a .czi file](https://github.com/ndev-kit/ndevio/blob/main/resources/ndevio-scene-and-metadata.png?raw=true)

## Installation

You can install `ndevio` from [PyPI] or via the napari plugin manager:

```bash
pip install ndevio
```

If you would like to try out ndevio, you can run napari in a temporary environment with [uv]:

```bash
uvx --with ndevio -p 3.13 "napari[all]"
```

You can even try an example remote zarr image, like from the [OME-NGFF samples](https://idr.github.io/ome-ngff-samples/):

```bash
uvx --with ndevio --with pyqt6 -p 3.13 "napari>=0.7.0" --plugin ndevio "https://uk1s3.embassy.ebi.ac.uk/idr/zarr/v0.4/idr0048A/9846152.zarr/"
```

To contibute to ndevio or experiment with the latest features, see [Contributing.md](CONTRIBUTING.md) for development setup instructions. Conda-forge availability is coming soon!

### Additional Image Format Support

**ndevio** uses [bioio](https://github.com/bioio-devs/bioio) for flexible image reading. Basic formats (TIFF, OME-TIFF, OME-Zarr, PNG, etc.) are supported out of the box via:

- `bioio-ome-tiff` - OME-TIFF files
- `bioio-ome-zarr` - OME-Zarr files
- `bioio-tifffile` - General TIFF files
- `bioio-imageio` - PNG, JPEG, and other common formats

If your image format is not supported by the default readers, then you will get a warning and (by default in napari) a widget to install the suggested reader.
If you know of your additional proprietary formats, install the appropriate bioio reader.
See the [bioio documentation](https://bioio-devs.github.io/bioio/) for the full list of available readers.
**Note**: The use of `bioio-bioformats` requires an automatic, initial download of required Java files, this takes some time. Most native format readers do a better job reading metadata compared to `bioio-bioformats`.

Please [file an issue] if you encounter problems with image reading!

## Usage

### In napari

Simply drag and drop image files into napari. `ndevio` handles the rest! To learn more about the decisions that ndevio (and its settings) makes when loading images, see [How ndevio Handles Images](#how-ndevio-handles-images) below.

#### Multi-scene Images

When opening multi-scene files (e.g., multi-position acquisitions, mosaics), a **Scene Widget** appears in the viewer, allowing you to select which scene to display. Configure default behavior via the Settings widget.

OME-Zarr stores written by bioformats2raw, such as many in the [IDR](https://idr.github.io/ome-ngff-samples/), hold several images in one folder (`0/`, `1/`, ...). Each image is a scene. You can also open one image by its path, like `cells.zarr/0`. Plates (HCS) are not supported, but their images can be opened by path, like `plate.zarr/A/1/0`.

#### Bioio Reader Plugin Installation Widget

If you open a file that requires a bioio reader not currently installed, ndevio will display a **BioIO Plugin Installation widget** in napari suggesting the appropriate plugin to install.

![bioio plugin installation suggestion widget](https://github.com/ndev-kit/ndevio/blob/main/resources/bioio-plugin-install-widget.png?raw=true)

This widget taps into the `napari-plugin-manager` to install the bioio reader plugin from PyPI via a GUI. You may invoke this widget manually at any time via `Plugins > ndevio > Install BioIO Reader Plugins` to install any additional bioio reader plugin *and* update any currently installed plugins.

#### Settings

Configure **ndevio settings** in napari's **Preferences** dialog (under the
Plugins section, select `ndevio`) to customize:

- **Multi-scene handling**: Choose whether to show the scene widget, view all scenes as layers, or view only the first scene
- **Plugin suggestions**: Enable/disable automatic plugin installation prompts for unsupported formats
- **Memory policy**: Set the maximum uncompressed image size (GB) to load eagerly; larger images use dask
- **Export**: Set the canvas scale and (optionally) override the screenshot canvas size

These settings are declared in ndevio's plugin manifest (`contributions.configurations`),
managed by napari, and persist across napari sessions.

#### Utilities Widget

Access via `Plugins > ndevio > Utilities` for:

- **Batch concatenation** of images
- **Metadata management**
- **Export** as OME-TIFF or figure (PNG)

**Note**: Elements of this widget are being superseded by [napari-metadata] for more comprehensive metadata handling.
**Note 2:** This widget was built during napari-ndev mono-repo development and does not fully reflect the design goals of ndevio. It will remain functional, but expect future versions to look different.

### Programmatic Usage with `nImage`

The `nImage` class extends [bioio]'s `BioImage` with napari-specific functionality:

```python
from ndevio import nImage
from napari import Viewer
from napari.layers import Layer

# Load image with automatic metadata extraction
img = nImage("path/to/image.czi")

# Because nImage subclasses BioImage, all BioImage methods are available
print(img.dims)               # e.g., <Dimensions [T: 15, C: 4, Z: 1, Y: 256, X: 256]>

# Access napari-ready properties, note that channel and singleton dimensions are dropped
print(img.reference_xarray)   # e.g., xarray.DataArray with dims (T, Y, X) and shape (15, 256, 256)
print(img.layer_data[0])      # e.g. the highest resolution array; a list is returned for multiscale image support
print(img.layer_attrs.scale)        # e.g., (1.0, 0.2, 0.2) - time interval + physical scale per dimension, napari ready
print(img.layer_attrs.axis_labels)  # e.g., ('T', 'Y', 'X')
print(img.layer_attrs.units)        # e.g., ('s', 'µm', 'µm')
print(img.layer_attrs.metadata)     # e.g., a dictionary containing the 1) nImage itself, 2) raw_image metadata and 3) OME metadata (if parsed) - accessible via `viewer.layers[n].metadata`

# A convenience method to get napari LayerDataTuples with nImage metadata for napari
viewer = Viewer()
for ldt in img.get_layer_data_tuples():
    viewer.add_layer(Layer.create(*ldt))
```

### Sample Data

ndevio includes sample datasets accessible via `File > Open Sample > ndevio`.
These samples use the `nImage` API to demonstrate the metadata handling.

![4 Channel 2D neural cells with segmentation labels](https://github.com/ndev-kit/ndevio/blob/main/resources/neuron-sampledata.png?raw=true)

- 2D neural cells in a dish imaged with 4 channels, with corresponding segmentation labels
- 2D brain slice with 3 different transcription factor antibody stains
- A single 2D+Time sample from a scratched retinal epithelial cell culture, including labels in the same file.
- the napari-ndev logo as a .png

## How ndevio Handles Images

### Metadata

Image metadata is extracted from bioio and converted to napari layer metadata based on the current napari convention to squeeze out singleton dimensions (i.e. drop dimensions of size 1):

- **Full metadata** available at `viewer.layers[n].metadata`
- **Time and physical scale** automatically applied to layers from OME metadata or file headers, with their units for OME-TIFF and OME-Zarr
- **Dimension labels** (T, C, Z, Y, X) preserved in `axis_labels`
- **Physical units** (µm, nm, etc.) stored in layer metadata

### Memory Management

Images are loaded **in-memory** or **lazily** (via dask) automatically based on:

- Uncompressed file size below the configured in-memory limit (default 8 GB) **AND**
- File size < 30% of available RAM
- Remote files (e.g., S3, HTTP) and multiscale are always loaded lazily

The in-memory limit is configurable via the `ndevio` plugin settings in napari's
Preferences dialog.

### Multi-channel Images

Multi-channel images are **always split** into individual layers (one per channel), using channel names from metadata when available. A layer is named `channel :: file`, like `DAPI :: cells`, or `channel :: scene :: file` when the file has several scenes. A channel without a name is `ch0`, or left out when it is the only one. Images take the channel colors stored in OME-Zarr and OME-TIFF files, and otherwise colorblind-friendly colormaps. Exactly three 8-bit channels without stored colors open as red, green and blue, because they are often a photo, such as a brightfield slide scan.

### Mosaic/Tiled Images

Images with tiles (e.g., stitched acquisitions) are **automatically stitched together** if the reader supports this behavior.

### RGB Images

RGB(A) images are currently added to the viewer as a single RGB(A) layer, according to napari conventions.
RGB(A) images are identified by containing the Samples ('S') dimension by bioio, which nominally exists for images with the last (`-1`) dimension being of size 3 or 4.

### Labels

Files saved by ndevio (0.11 or newer) record which channels are labels, and those open as labels layers. So does an OME-Zarr label image (`image-label`), whoever saved it. Every other channel opens as an image: ndevio doesn't guess from the name of the file or channel. That includes other label images from other software, and labels saved by an older ndevio, which didn't record it. To get labels from those:

- in napari, right-click the layer and choose `Convert to Labels`, or
- in Python, say which they are:

```python
nImage("cells_mask.tif").get_layer_data_tuples(layer_type="labels")
nImage("cells.ome.tiff").get_layer_data_tuples(channel_types={"nuclei": "labels"})
```

Label images stored inside an OME-Zarr image (its `labels` group) are also added as labels layers, on top of the channels.

### Saving to OME-Zarr

Save image and labels layers together from napari (choose `OME-Zarr (image and labels)`) or from Python, and `ndevio` opens them as the same layers again: names, scale, units, colors and contrast limits included. The store is OME-Zarr 0.5, with the labels inside the image. One labels layer saved alone is marked as labels in the standard way (`image-label`), so other software can tell.

```python
from ndevio import write_layers_to_ome_zarr

write_layers_to_ome_zarr("cells.ome.zarr", [layer.as_layer_data_tuple() for layer in viewer.layers])
```

Saving from napari never replaces an existing store: save under another name. From Python, `overwrite=True` replaces the whole store, so a layer that you don't save again is gone. A store with several images (bioformats2raw or a plate) is never replaced. A store that a layer still loads its data from, such as a multiscale image you opened, is never replaced: save under another name. An image over 2048 pixels wide or high that has a single resolution also gets smaller ones, so that it shows quickly when zoomed out. RGB layers are saved as red, green and blue channels, and only `scale` is saved, not `translate`, `rotate`, `shear` or `affine`.

To add labels to an image that is already saved, save only the labels layers to its path (OME-Zarr 0.4 or 0.5). In napari's save dialog, choosing an existing store opens its folder: save from in there, under any name, and the labels are added to the store under their layer names. For a store with several images, do that in the folder of one image, such as `0`. The image and the other labels stay as they are. The new labels must have the image's axes, shape and scale. If the store already has labels of that name, rename the layer, or pass `overwrite=True` from Python to replace them.

### Saving to OME-TIFF

Save image and labels layers to one file from napari (choose `OME-TIFF (image and labels)` and a name ending in `.ome.tiff`) or from Python. `ndevio` opens them as the same layers again: names, types, scale, units and image colors included. Other software opens the file too, with each layer as a channel.

```python
from ndevio import write_layers_to_ome_tiff

write_layers_to_ome_tiff("cells.ome.tiff", [layer.as_layer_data_tuple() for layer in viewer.layers])
```

- All layers must have the same axes, shape, scale and units.
- A TIFF has one data type for all channels. The images keep theirs if it holds every label id. Otherwise all channels get a larger one (for example `int32` for a `uint16` image with label ids above 65535), and no value changes.
- Contrast limits and label colors are not saved, and of a multiscale layer only the full resolution is. OME-Zarr keeps those.
- An RGB layer is saved on its own, and opens as RGB again.
- An existing file is only replaced with `overwrite=True`; napari's own save always replaces it. A file that a layer still loads its data from is never replaced.

### Customization

If you need different behavior for any of these automated handling rules, please [file an issue] — we may be able to add settings to configure them!

## Contributing

Contributions are very welcome! Please see [Contributing.md](CONTRIBUTING.md) for development setup and guidelines.

## License

Distributed under the terms of the [BSD-3] license,
"ndevio" is free and open source software

## Issues

If you encounter any problems, please [file an issue] along with a detailed description.

[file an issue]: https://github.com/ndev-kit/ndevio/issues
[napari]: https://github.com/napari/napari
[copier]: https://copier.readthedocs.io/en/stable/
[BSD-3]: http://opensource.org/licenses/BSD-3-Clause
[napari-plugin-template]: https://github.com/napari/napari-plugin-template
[PyPI]: https://pypi.org/project/ndevio/
[tox]: https://tox.readthedocs.io/en/latest/
[bioio]: https://github.com/bioio-devs/bioio
[napari-aicsimageio]: https://github.com/AllenCellModeling/napari-aicsimageio
[nbatch]: https://github.com/ndev-kit/nbatch
[napari-metadata]: https://github.com/napari/napari-metadata
[uv]: https://docs.astral.sh/uv/
[ndev-kit]: https://github.com/ndev-kit
[bioio-ome-zarr]: https://github.com/bioio-devs/bioio-ome-zarr
