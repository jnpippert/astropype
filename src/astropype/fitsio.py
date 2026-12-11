"""Reading parts of FITS images without loading whole frames.

Camera frames are usually 16-bit unsigned, stored as int16 with BZERO = 32768.
astropy refuses to memory-map such scaled data, so these helpers map the raw
integers (do_not_scale_image_data) and apply BSCALE/BZERO themselves, to just
the part that is read."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.io import fits

__all__ = ["open_raw", "scaled_section"]


def open_raw(path) -> fits.HDUList:
    """Memory-mapped, unscaled view of a FITS file (use as a context manager)."""
    return fits.open(Path(path), memmap=True, do_not_scale_image_data=True)


def scaled_section(hdu, section=(), dtype=np.float64) -> np.ndarray:
    """``hdu.data[section]`` with BSCALE/BZERO applied, for an HDU opened by
    open_raw(). Only the section is read from disk."""
    raw = np.asarray(hdu.data[section], dtype=dtype)
    bscale = hdu.header.get("BSCALE", 1)
    bzero = hdu.header.get("BZERO", 0)
    if bscale != 1:
        raw *= bscale
    if bzero != 0:
        raw += bzero
    return raw
