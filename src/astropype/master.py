"""Master calibration frames, as in autoreduce.py (qhyreduce_test):

* MasterBias  -> ``<prefix>_masterbias.fits``
* MasterDark  -> ``<prefix>_masterdark_<exptime>s.fits``
* MasterFlat  -> ``<prefix>_masterflat_<filter>_<flatnight>.fits``

``<prefix>`` names the camera (e.g. ``qhy``), so masters of different
cameras can share one master directory.

Masters live in a shared master directory and are reused by later runs. A
master is only reused when it was made with the same preparation and
combination settings (stored as ``ARSIG`` in its header) - change the
overscan/crop region or the combination method and it is rebuilt.

Combination: mean, median, or kappa-sigma clipping (``kappa``, repeated
``iterations`` times) followed by a mean. The frames are combined in row
blocks, so even 20 full QHY600 frames never have to fit in memory at once.
Afterwards the master is 3x3 median filtered, as in autoreduce.py; in the
master flat, zeros (and NaNs) are set to 1 so the division stays finite.

Flats are first brought to a common level the autoreduce way: a 2D sky
model is fitted to every flat, each flat is scaled by (reference model /
own model), and all are normalised by the maximum of the reference model
(the reference being the middle flat).
"""

from __future__ import annotations

from pathlib import Path

import warnings

import numpy as np
from astropy.io import fits
from scipy import ndimage

from .fitsio import open_raw, scaled_section
from .fitstools import modelfits, normfits, scalefits
from .logger import logger
from .pixelmath import kappa_sigma_clipping

__all__ = ["combine_frames", "MasterBias", "MasterDark", "MasterFlat", "COMBINE_METHODS", "DEFAULT_FILE_PREFIX"]

# start of the master file names; one per camera, so masters of several
# cameras can share one master directory
DEFAULT_FILE_PREFIX = "qhy"

COMBINE_METHODS = ("mean", "median", "kappa")
CHUNK_ROWS = 256


def combine_frames(
    files: list, method: str = "kappa", kappa: float = 3.0, iterations: int = 5, chunk_rows: int = CHUNK_ROWS
) -> np.ndarray:
    """
    Pixel-wise combination of frames of equal shape.

    Parameters
    ----------
    files : list
        FITS files to combine.
    method : str
        'mean', 'median' or 'kappa' (kappa-sigma clipping, then mean).
    kappa, iterations : float, int
        Clipping factor and number of clipping passes for 'kappa'.

    Returns
    -------
    combined : np.ndarray
        float32 image.
    """
    if method not in COMBINE_METHODS:
        raise ValueError(f"unknown combination method {method!r}")
    if not files:
        raise ValueError("no files to combine")
    hduls = [open_raw(f) for f in files]  # also works for BZERO-scaled raw frames
    try:
        shapes = {h[0].data.shape for h in hduls}
        if len(shapes) != 1:
            raise ValueError(f"frames differ in shape: {sorted(shapes)}")
        ny, nx = shapes.pop()
        combined = np.empty((ny, nx), dtype=np.float32)
        for r0 in range(0, ny, chunk_rows):
            r1 = min(r0 + chunk_rows, ny)
            stack = np.stack([scaled_section(h[0], (slice(r0, r1),), dtype=np.float32) for h in hduls])
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns
                if method == "median":
                    combined[r0:r1] = np.nanmedian(stack, axis=0)
                elif method == "mean":
                    combined[r0:r1] = np.nanmean(stack, axis=0)
                else:
                    combined[r0:r1] = np.nanmean(kappa_sigma_clipping(stack, kappa, iterations=iterations), axis=0)
    finally:
        for h in hduls:
            h.close()
    return combined


class _Master:
    master_type = ""

    def __init__(self, master_dir: Path, filename: str, signature: str = "", prefix: str = DEFAULT_FILE_PREFIX):
        self.master_dir = Path(master_dir)
        self.path = self.master_dir / f"{prefix}_{filename}"
        self.signature = signature
        self.header = fits.Header()
        self.header["OBJECT"] = (f"master{self.master_type}", "type of image")

    @property
    def exists(self) -> bool:
        """A usable master from an earlier run (same settings) is on disk."""
        if not self.path.exists():
            return False
        try:
            return str(fits.getval(self.path, "ARSIG")) == self.signature
        except (KeyError, OSError):
            return False

    def _prepare(self, files: list, nproc: int, remove: bool) -> list:
        return files

    def _finish(self, data: np.ndarray) -> np.ndarray:
        return data

    def create(
        self, files: list, method: str = "kappa", kappa: float = 3.0, iterations: int = 5,
        nproc: int = 1, remove: bool = True,
    ) -> Path:
        """Combine `files` into this master and write it. Returns the path."""
        files = self._prepare(list(files), nproc, remove)
        logger.info(f"computing master{self.master_type} from {len(files)} frames ({method}) ...")
        data = combine_frames(files, method, kappa, iterations)
        # 3x3 median filter as in autoreduce.py; mode='nearest' instead of
        # medfilt2d's zero padding, which pulled the border pixels down
        data = ndimage.median_filter(data, size=3, mode="nearest")
        data = self._finish(data)
        self.header["NFRAMES"] = (len(files), "number of combined frames")
        self.header["COMBINE"] = (method if method != "kappa" else f"kappa {kappa} x{iterations}", "combination")
        self.header["ARSIG"] = (self.signature, "preparation/combination signature")
        self.master_dir.mkdir(parents=True, exist_ok=True)
        fits.writeto(self.path, data.astype(np.float32), self.header, overwrite=True)
        logger.info(f"master{self.master_type} saved as '{self.path}'")
        return self.path


class MasterBias(_Master):
    master_type = "bias"

    def __init__(self, master_dir: Path, signature: str = "", prefix: str = DEFAULT_FILE_PREFIX):
        super().__init__(master_dir, "masterbias.fits", signature, prefix)
        self.header["EXPTIME"] = (0, "exposure time in seconds")
        self.header["FILTER"] = ("D", "observed filter band")


class MasterDark(_Master):
    master_type = "dark"

    def __init__(self, master_dir: Path, exptime: float, signature: str = "", prefix: str = DEFAULT_FILE_PREFIX):
        super().__init__(master_dir, f"masterdark_{exptime:g}s.fits", signature, prefix)
        self.header["EXPTIME"] = (float(exptime), "exposure time in seconds")
        self.header["FILTER"] = ("D", "observed filter band")


class MasterFlat(_Master):
    master_type = "flat"

    def __init__(self, master_dir: Path, filter_band: str, flat_night: str, signature: str = "",
                 prefix: str = DEFAULT_FILE_PREFIX):
        super().__init__(master_dir, f"masterflat_{filter_band}_{flat_night}.fits", signature, prefix)
        self.header["FILTER"] = (filter_band, "observed filter band")
        self.header["FLATDATE"] = (flat_night, "night of the flat frames")

    def _prepare(self, files: list, nproc: int, remove: bool) -> list:
        reference = Path(files[len(files) // 2])
        models = modelfits(files, nproc=nproc)
        reference_model = reference.with_name("model." + reference.name)
        value = float(np.nanmax(fits.getdata(reference_model)))
        scaled = scalefits(files, reference, remove=remove, nproc=nproc)
        normed = normfits(scaled, value, remove=remove, nproc=nproc)
        if remove:
            for model in models:
                Path(model).unlink(missing_ok=True)
        return normed

    def _finish(self, data: np.ndarray) -> np.ndarray:
        # lights are divided by the flat: no zeros or NaNs (autoreduce: zeros -> 1)
        data[~np.isfinite(data) | (data == 0)] = 1
        return data
