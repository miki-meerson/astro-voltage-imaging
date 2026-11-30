import base64
from functools import lru_cache
import os
import numpy as np
import tifffile
import xml.etree.ElementTree as ET

from utils import globals_utils as g
from utils.paths_utils import PathKind, path_for


def _reorder_tiff_to_thw(movie, axes):
    if movie.ndim != 3:
        return movie

    if not axes:
        return movie

    axes = axes.upper()

    t_axis = next((axes.find(a) for a in ("T", "I", "Q", "Z") if a in axes), -1)
    y_axis = axes.find("Y")
    x_axis = axes.find("X")

    if min(t_axis, y_axis, x_axis) >= 0:
        return np.transpose(movie, (t_axis, y_axis, x_axis))

    return movie


def _xml_int(value: str) -> int:
    return int(float(value.replace(',', '')))


def read_experiment_xml(source_dir) -> dict:
    """{'width', 'height', 'fps'} from the Experiment.xml in an experiment folder.
    width/height come from the Camera element and are always there (a ValueError names the file when they are missing);
    fps comes from the LSM frameRate (truncated to an integer) and is None when the LSM element has none."""
    xml_path = path_for(PathKind.EXPERIMENT_XML, source_dir)
    root = ET.parse(xml_path).getroot()
    camera = root.find("Camera")
    if camera is None or "width" not in camera.attrib or "height" not in camera.attrib:
        raise ValueError(f"{xml_path} has no Camera element with width and height.")
    lsm = root.find("LSM")
    fps = None if lsm is None or "frameRate" not in lsm.attrib else _xml_int(lsm.attrib["frameRate"])
    return {'fps': fps, 'width': _xml_int(camera.attrib["width"]), 'height': _xml_int(camera.attrib["height"])}


@lru_cache(maxsize=None)
def read_frame_rate(source_dir) -> float:
    """Frame rate (fps) of an experiment from its Experiment.xml, read once per experiment (per process) and reused by everything that needs it.
    There is no default: when it cannot be read this raises a ValueError that names the file (a failure is not cached)."""
    xml_path = path_for(PathKind.EXPERIMENT_XML, source_dir)
    try:
        fps = read_experiment_xml(source_dir)['fps']
        if fps is None:
            raise ValueError("there is no LSM frameRate")
        fps = float(fps)
        if not fps > 0:
            raise ValueError(f"frameRate is {fps}")
        return fps
    except (OSError, ET.ParseError, AttributeError, KeyError, ValueError) as exc:
        raise ValueError(f"The frame rate (fps) could not be read from {xml_path} ({type(exc).__name__}: {exc}). Check that {g.EXPERIMENT_XML} is there and has the LSM frameRate.") from exc


@lru_cache(maxsize=None)
def read_pixel_size_um(source_dir) -> float:
    """Size of one pixel of the recorded images, in micrometres, from the LSM element of the experiment's Experiment.xml: pixelWidthUM (the field width widthUM over pixelX).
    Not the LSM's pixelSizeUM, which is the same for every field size. The pixels must be square (pixelHeightUM equal). Read once per experiment (per process) and reused by everything
    that shows a distance or a scale bar. There is no default: when it cannot be read this raises a ValueError that names the file (a failure is not cached)."""
    xml_path = path_for(PathKind.EXPERIMENT_XML, source_dir)
    try:
        lsm = ET.parse(xml_path).getroot().find("LSM")
        width, height = float(lsm.attrib["pixelWidthUM"].replace(",", "")), float(lsm.attrib["pixelHeightUM"].replace(",", ""))
        if not width > 0 or abs(height - width) > 0.01 * width:
            raise ValueError(f"pixelWidthUM is {width} and pixelHeightUM is {height}: the pixels must be square and larger than zero")
        return width
    except (OSError, ET.ParseError, AttributeError, KeyError, ValueError) as exc:
        raise ValueError(f"The pixel size (um) could not be read from {xml_path} ({type(exc).__name__}: {exc}). Check that {g.EXPERIMENT_XML} is there and has the LSM pixelWidthUM and pixelHeightUM.") from exc


@lru_cache(maxsize=None)
def read_onep_parameters(source_dir) -> dict:
    """{fps, width, height, pixel_um} of a 1P experiment from its Experiment.xml: the frame rate is the LSM frameRate (a float: at ~500 fps the integer of `read_frame_rate` would drift a
    frame every few seconds), the frame size and the size of a pixel those of the Camera (a pixel of the binned camera image). A ValueError names the file and what is missing."""
    xml_path = path_for(PathKind.EXPERIMENT_XML, source_dir)
    try:
        root = ET.parse(xml_path).getroot()
        lsm, camera = root.find("LSM"), root.find("Camera")
        fps, pixel_um = float(lsm.attrib["frameRate"].replace(",", "")), float(camera.attrib["pixelSizeUM"].replace(",", ""))
        width, height = _xml_int(camera.attrib["width"]), _xml_int(camera.attrib["height"])
        if not fps > 0 or not pixel_um > 0 or width < 1 or height < 1:
            raise ValueError(f"frameRate {fps}, pixelSizeUM {pixel_um}, width {width}, height {height} must all be positive")
        return {"fps": fps, "width": width, "height": height, "pixel_um": pixel_um}
    except (OSError, ET.ParseError, AttributeError, KeyError, ValueError) as exc:
        raise ValueError(f"The frame rate and pixel size of the camera could not be read from {xml_path} ({type(exc).__name__}: {exc}). A 1P experiment needs the LSM frameRate and the Camera pixelSizeUM, width and height in {g.EXPERIMENT_XML}.") from exc


def read_onep_crop(source_dir) -> dict:
    """The rectangle of the whole-FOV widefield images (binned camera pixels, the pixels of the tifs of the FOV folder) the movie of a 1P experiment is taken from, from the Camera of its
    Experiment.xml: {x, y, width, height}. A ValueError names the file and what is missing."""
    xml_path = path_for(PathKind.EXPERIMENT_XML, source_dir)
    try:
        camera = ET.parse(xml_path).getroot().find("Camera").attrib
        binning = _xml_int(camera["binning"])
        left, top, width, height = _xml_int(camera["left"]) // binning, _xml_int(camera["top"]) // binning, _xml_int(camera["width"]), _xml_int(camera["height"])
        if binning < 1 or width < 1 or height < 1 or left < 0 or top < 0:
            raise ValueError(f"binning {binning}, left {left}, top {top}, width {width}, height {height} are not a rectangle")
        return {"x": left, "y": top, "width": width, "height": height}
    except (OSError, ET.ParseError, AttributeError, KeyError, ValueError) as exc:
        raise ValueError(f"The rectangle of the movie in the FOV could not be read from {xml_path} ({type(exc).__name__}: {exc}). It needs the Camera binning, left, top, width and height in {g.EXPERIMENT_XML}.") from exc


def get_raw_movie_dtype(movie_path) -> np.dtype:
    """The dtype of a movie as it was recorded: uint16 for a .raw file, the stored dtype for a tif. Any other format is a ValueError."""
    ext = os.path.splitext(movie_path)[1].lower()
    if ext == ".raw":
        return np.dtype(np.uint16)
    if ext in (".tif", ".tiff"):
        with tifffile.TiffFile(movie_path) as tif:
            return np.dtype(tif.series[0].dtype)
    raise ValueError(f"Unsupported movie format for dtype extraction: {movie_path}")


def get_signed_movie_dtype(movie_path) -> np.dtype:
    """A signed dtype that holds the values of the recorded movie (get_raw_movie_dtype) and can also hold the negative values a correction creates:
    unsigned integers go to the next wider signed type (uint64 to float64); signed and float types stay."""
    dtype = get_raw_movie_dtype(movie_path)
    if np.issubdtype(dtype, np.floating) or np.issubdtype(dtype, np.signedinteger):
        return dtype
    wider = {np.dtype(np.uint8): np.int16, np.dtype(np.uint16): np.int32, np.dtype(np.uint32): np.int64, np.dtype(np.uint64): np.float64}
    return np.dtype(wider.get(dtype, np.float32))


def open_movie_memmap(path) -> np.ndarray:
    """A tif movie as a (time, y, x) array that is read from the file only where it is indexed."""
    try:
        movie = np.asarray(tifffile.memmap(path))
    except ValueError:  # tifffile cannot memory-map this file (compressed or not contiguous): read it through its series
        with tifffile.TiffFile(path) as tif:
            movie = np.asarray(tif.series[0].asarray(out="memmap"))
    if movie.ndim == 2:
        movie = movie[np.newaxis]
    while movie.ndim > 3:
        movie = movie[:, 0]
    return movie


def raw_movie_to_tif(raw_path, tif_path, width, height, target_dtype, log=print) -> int:
    """Write the frames of a camera .raw movie (uint16, frames of `height` x `width` one after the other) to a bigtiff, frame by frame, as `target_dtype` (CaImAn cannot read .raw). Returns the
    number of frames. A ValueError names the file when its size is not a whole number of frames."""
    raw = np.memmap(raw_path, dtype=np.uint16, mode="r")
    frame_pixels = int(height) * int(width)
    if raw.size % frame_pixels:
        raise ValueError(f"Raw movie size is not divisible by the frame size ({width} x {height}): {raw_path}")
    movie = raw.reshape((int(raw.size // frame_pixels), int(height), int(width)))
    with tifffile.TiffWriter(tif_path, bigtiff=True) as writer:
        for index in range(movie.shape[0]):
            writer.write(cast_movie_for_tiff_save(movie[index], target_dtype), contiguous=True)
            if index and index % 5000 == 0:
                log(f"Wrote {index}/{movie.shape[0]} frames of the raw movie as a tif")
    return int(movie.shape[0])


def cast_movie_for_tiff_save(movie, target_dtype) -> np.ndarray:
    """`movie` as `target_dtype` for saving: an integer target gets rounded and clipped to its range (no wrap-around), a float target a plain cast."""
    arr = np.asarray(movie)
    target_dtype = np.dtype(target_dtype)
    if np.issubdtype(target_dtype, np.integer):
        info = np.iinfo(target_dtype)
        return np.clip(np.rint(arr), info.min, info.max).astype(target_dtype)
    return arr.astype(target_dtype)


def read_movie(path, as_memmap=False, is_negative_gevi=False):
    """ Read a movie from path
        Each file type requires different handling
        If the GEVI used is negatively-going, flip the movie
    """

    print("Loading data...")
    movie_type = path.split('.')[-1]
    if movie_type == 'tif':
        with tifffile.TiffFile(path) as tif:
            series = tif.series[0]
            axes = getattr(series, "axes", "")
            if as_memmap:
                movie = series.asarray(out="memmap")
            else:
                movie = series.asarray()
        movie = _reorder_tiff_to_thw(movie, axes)
    elif movie_type == 'raw':
        # a .raw movie has no header: its size comes from the Experiment.xml in the same folder
        raw_movie_1d = np.fromfile(path, np.uint16)
        size = read_experiment_xml(os.path.split(path)[0])
        movie = np.reshape(raw_movie_1d, (-1, size['height'], size['width']))
        print(f"Movie shape: {movie.shape}")
    else:
        raise ValueError('Unknown movie type: {}'.format(movie_type))

    # numpy.linalg (SVD/eig) does not support float16 inputs.
    if movie.dtype == np.float16:
        movie = movie.astype(np.float32, copy=False)

    if is_negative_gevi:
        # Avoid uint wraparound when negating.
        movie = -movie.astype(np.float32, copy=False)
    print(f"Movie shape: {movie.shape}, dtype: {movie.dtype}")

    return movie


def read_astro_movie(path, as_memmap=False):
    """Read the astro GEVI movie in app-standard polarity.

    Astro movies use a negatively-going GEVI, so this is the single ingestion
    point that flips them once. Neuron movies and Suite2p traces should not use
    this helper.
    """
    return read_movie(path, as_memmap=as_memmap, is_negative_gevi=True)


def image_to_uint8(image: np.ndarray, low_percentile: float = 1.0, high_percentile: float = 99.0) -> np.ndarray:
    """The image on a grey scale as unsigned bytes: its `low_percentile` is 0, its `high_percentile` 255, clipped in between."""
    low, high = np.percentile(image, [low_percentile, high_percentile])
    return (np.clip((image - low) / max(float(high - low), 1e-9), 0, 1) * 255).astype(np.uint8)


def to_base64(array: np.ndarray) -> str:
    """The bytes of the array (as it is laid out in memory, row by row) as base64 text, for a page that draws it."""
    return base64.b64encode(np.ascontiguousarray(array).tobytes()).decode("ascii")


def spatial_bin_movie(movie: np.ndarray, bin_factor: int) -> np.ndarray:
    movie = np.asarray(movie, dtype=np.float32)
    if bin_factor <= 1:
        return movie
    n_frames, n_rows, n_cols = movie.shape
    n_row_crop = (n_rows // bin_factor) * bin_factor
    n_col_crop = (n_cols // bin_factor) * bin_factor
    movie = movie[:, :n_row_crop, :n_col_crop]

    n_row_binned = n_row_crop // bin_factor
    n_col_binned = n_col_crop // bin_factor

    return movie.reshape(
        n_frames,
        n_row_binned, bin_factor,
        n_col_binned, bin_factor,
    ).mean(axis=(2, 4))


def _load_mean_image(path, spatial_bin: int) -> np.ndarray:
    """The saved mean image at `path`, binned by `spatial_bin`."""
    return spatial_bin_movie(np.load(path)[None, :, :], int(spatial_bin))[0]


def get_astro_mean_image(mc_dir, spatial_bin=1) -> np.ndarray:
    return _load_mean_image(path_for(PathKind.MC_ASTRO_MEAN_IMAGE, mc_dir), spatial_bin)


def get_mean_images(mc_dir, spatial_bin=1):
    return get_astro_mean_image(mc_dir, spatial_bin), _load_mean_image(path_for(PathKind.MC_NEURON_MEAN_IMAGE, mc_dir), spatial_bin)
