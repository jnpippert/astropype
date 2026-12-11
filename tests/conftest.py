"""Test helpers: tiny synthetic FITS frames with the header keywords of real
camera frames (and a TAN WCS), so the tests run in milliseconds and never
touch real data."""

from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

NX, NY = 60, 40
PIXSCALE = 10.0  # arcsec / px -> 10' x 6.67' frames


def make_header(
    obj: str = "m33",
    filt: str = "r",
    exptime: float = 60.0,
    ra: float = 23.46,
    dec: float = 30.66,
    dateobs: str = "2026-12-02T20:00:00",
    wcs: bool = True,
    rotated: bool = False,
) -> fits.Header:
    header = fits.Header()
    header["NAXIS"] = 2
    header["NAXIS1"] = NX
    header["NAXIS2"] = NY
    if wcs:
        scale = PIXSCALE / 3600
        header["CTYPE1"] = "RA---TAN"
        header["CTYPE2"] = "DEC--TAN"
        header["CRPIX1"] = (NX + 1) / 2
        header["CRPIX2"] = (NY + 1) / 2
        header["CRVAL1"] = ra
        header["CRVAL2"] = dec
        if rotated:  # detector x along Dec, like the real QHY headers
            header["CD1_1"], header["CD1_2"] = 0.0, -scale
            header["CD2_1"], header["CD2_2"] = scale, 0.0
        else:
            header["CD1_1"], header["CD1_2"] = -scale, 0.0
            header["CD2_1"], header["CD2_2"] = 0.0, scale
    header["DATE-OBS"] = dateobs
    header["OBJECT"] = obj
    header["EXPTIME"] = exptime
    header["FILTER"] = filt
    header["TEMPAVG"] = -20.0
    header["TEMPMIN"] = -20.5
    header["TEMPMAX"] = -19.5
    header["RA"] = ra / 15.0  # hours, as written by the telescope
    header["DE"] = dec
    header["PXSCALE"] = PIXSCALE
    header["AIRMASS"] = 1.2
    return header


def write_frame(path: Path, level: float = 1000.0, **header_kwargs) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.full((NY, NX), level, dtype=np.float32)
    fits.PrimaryHDU(data=data, header=make_header(**header_kwargs)).writeto(path, overwrite=True)
    return path
