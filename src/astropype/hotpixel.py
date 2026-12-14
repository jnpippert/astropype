"""Hot-pixel masks from dark frames, and the per-frame weight maps made from them.

Hot pixels sit at fixed places on the sensor and their dark signal grows with
the exposure time, so the longest darks show them best. A mask is made from
raw darks (full sensor, no overscan subtraction, no crop):

1. the darks are combined pixel by pixel (median by default, so a cosmic ray
   in one dark does not look like a hot pixel);
2. a ``box`` x ``box`` median filter of that master is the local level
   (gradients, amp glow, the bias level);
3. a pixel is hot when it lies more than ``kappa`` robust sigma above its
   local level, the sigma being 1.4826 x the MAD of master - local level;
   optionally pixels that far *below* it count too (cold/dead pixels).

A camera has one mask, ``<prefix>_hotpixel.fits`` in the master directory
(e.g. ``qhy_hotpixel.fits``, see ``mask_filename``): a new mask replaces the
old one. It is a uint8 FITS image, 1 = good, 0 = hot (or cold): the convention
of SExtractor's and SWarp's MAP_WEIGHT weight maps. Its header records the
darks and settings (NFRAMES, EXPTIME, TEMPAVG, READMODE, GAIN, OFFSET, KAPPA,
BOX, NHOT, NCOLD, ...).

``write_weights`` gives every frame a copy of the mask as its weight map
``<frame>.weight.fits`` (all 1 without a mask); with a ``saturation`` level,
the frame's saturated pixels (raw value >= the level) get weight 0 too. Made
from the raw frames, the weight maps can then be cropped and rotated together
with them (``cropfits``, ``rotatefits``).

Command line::

    python -m astropype.hotpixel --out <master dir>/qhy_hotpixel.fits [--method median]
        [--kappa 5] [--box 5] [--cold] dark1.fits dark2.fits ...
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
from astropy.io import fits
from scipy import ndimage

from .logger import logger
from .master import COMBINE_METHODS, DEFAULT_FILE_PREFIX, combine_frames

__all__ = [
    "MASK_KEY", "SATURATION_KEY", "NSATURATED_KEY", "WEIGHT_SUFFIX", "DEFAULT_KAPPA", "DEFAULT_BOX", "DEFAULT_METHOD", "MaskResult",
    "detect", "create_mask", "mask_filename", "weight_name", "write_weights", "mask_summary", "main",
]

# header key of a weight map naming the mask it was made from
MASK_KEY = "HPMASK"
# header keys of a weight map: the saturation level, and how many pixels reach it
SATURATION_KEY, NSATURATED_KEY = "SATLEVEL", "NSATUR"
# <frame>.fits -> <frame>.weight.fits: SWarp's default WEIGHT_SUFFIX
WEIGHT_SUFFIX = ".weight.fits"
DEFAULT_KAPPA, DEFAULT_BOX, DEFAULT_METHOD = 5.0, 5, "median"
# FITS keys copied from the first dark into the mask header
_CAMERA_KEYS = ("INSTRUME", "READMODE", "GAIN", "OFFSET", "BINNING")
# keys of a light's header that do not fit the uint8 weight map
_SCALING_KEYS = ("BZERO", "BSCALE", "BLANK", "DATAMIN", "DATAMAX", "BUNIT")
# a subsample is enough for the MAD of a 61 Mpx frame
_MAD_SAMPLES = 4_000_000

Progress = Callable[[int, int, str], None]


@dataclass
class MaskResult:
    path: Path
    shape: tuple
    nhot: int
    ncold: int
    sigma: float

    @property
    def fraction(self) -> float:
        """Share of masked pixels."""
        return (self.nhot + self.ncold) / float(np.prod(self.shape))


def _robust_sigma(residual: np.ndarray) -> float:
    values = residual.ravel()
    values = values[np.isfinite(values)]
    if values.size > _MAD_SAMPLES:
        values = values[:: values.size // _MAD_SAMPLES]
    if values.size == 0:
        return float("nan")
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def detect(master: np.ndarray, kappa: float = DEFAULT_KAPPA, box: int = DEFAULT_BOX, cold: bool = False):
    """
    Hot (and optionally cold) pixels of a combined dark.

    Returns
    -------
    hot, cold_pixels : np.ndarray
        Boolean images (cold_pixels is all False unless ``cold``).
    sigma : float
        Robust sigma of the master around its local level.
    """
    if box < 3 or box % 2 == 0:
        raise ValueError(f"box must be an odd number >= 3, not {box}")
    if kappa <= 0:
        raise ValueError(f"kappa must be > 0, not {kappa}")
    master = np.asarray(master, dtype=np.float32)
    local = ndimage.median_filter(master, size=box, mode="nearest")
    residual = master - local
    del local
    sigma = _robust_sigma(residual)
    finite = np.isfinite(residual)
    if not np.isfinite(sigma) or sigma == 0:
        # a perfectly flat master: only real outliers are hot
        sigma = float(np.finfo(np.float32).eps)
    hot = ~finite | (residual > kappa * sigma)
    cold_pixels = (residual < -kappa * sigma) & finite if cold else np.zeros_like(hot)
    return hot, cold_pixels, sigma


def mask_filename(prefix: str = DEFAULT_FILE_PREFIX) -> str:
    """The one name of a camera's hot-pixel mask: <prefix>_hotpixel.fits
    (qhy_hotpixel.fits), next to its master files."""
    return f"{prefix}_hotpixel.fits"


def create_mask(
    files: list,
    output,
    method: str = DEFAULT_METHOD,
    kappa: float = DEFAULT_KAPPA,
    box: int = DEFAULT_BOX,
    cold: bool = False,
    clip_kappa: float = 3.0,
    iterations: int = 5,
    progress: Progress | None = None,
) -> MaskResult:
    """
    Combine raw darks into a temporary master (kept in memory only) and write
    the hot-pixel mask of it to ``output``.

    Parameters
    ----------
    files : list
        Raw dark frames (full sensor).
    output : Path
        The mask file (its directory is created).
    method : str
        Combination of the darks: 'median', 'mean' or 'kappa' (kappa-sigma
        clipping with ``clip_kappa`` x ``iterations``, then mean).
    kappa : float
        Detection threshold in robust sigma.
    box : int
        Size of the local median filter (odd).
    cold : bool
        Also mask pixels ``kappa`` sigma below their local level.
    """
    progress = progress or (lambda step, total, text: None)
    files = [Path(f) for f in files]
    if not files:
        raise ValueError("no dark frames given")
    if method not in COMBINE_METHODS:
        raise ValueError(f"unknown combination method {method!r}")
    output = Path(output)
    total = 3
    progress(0, total, f"Combining {len(files)} darks ({method}) ...")
    logger.info(f"hot-pixel mask from {len(files)} darks: {method} combination ...")
    master = combine_frames(files, method, clip_kappa, iterations)
    progress(1, total, f"Finding hot pixels ({box}x{box} median, kappa {kappa:g}) ...")
    hot, cold_pixels, sigma = detect(master, kappa=kappa, box=box, cold=cold)
    del master
    mask = np.ones(hot.shape, dtype=np.uint8)
    mask[hot | cold_pixels] = 0
    nhot, ncold = int(hot.sum()), int(cold_pixels.sum())

    progress(2, total, "Writing the mask ...")
    headers = [fits.getheader(f) for f in files]
    exptimes = [float(h.get("EXPTIME", 0) or 0) for h in headers]
    temps = [float(h["TEMPAVG"]) for h in headers if isinstance(h.get("TEMPAVG"), (int, float))]
    header = fits.Header()
    header["OBJECT"] = ("hotpixel_mask", "type of image")
    header["COMMENT"] = "weight map: 1 = good pixel, 0 = hot (or cold) pixel"
    for key in _CAMERA_KEYS:
        if key in headers[0]:
            header[key] = (headers[0][key], "of the darks")
    header["NFRAMES"] = (len(files), "number of combined darks")
    header["EXPTIME"] = (float(np.median(exptimes)), "median exposure time of the darks [s]")
    if min(exptimes) != max(exptimes):
        header["EXPMIN"] = (min(exptimes), "shortest dark [s]")
        header["EXPMAX"] = (max(exptimes), "longest dark [s]")
        logger.warning(f"the darks differ in exposure time ({min(exptimes):g}-{max(exptimes):g} s)")
    if temps:
        header["TEMPAVG"] = (round(float(np.mean(temps)), 2), "mean sensor temperature of the darks [C]")
    header["COMBINE"] = (method if method != "kappa" else f"kappa {clip_kappa} x{iterations}", "combination of the darks")
    header["KAPPA"] = (float(kappa), "threshold in robust sigma")
    header["BOX"] = (int(box), "size of the local median filter [px]")
    header["COLDPIX"] = (bool(cold), "cold pixels masked too")
    header["SIGMA"] = (round(sigma, 4), "robust sigma of master - local median [ADU]")
    header["NHOT"] = (nhot, "number of hot pixels")
    header["NCOLD"] = (ncold, "number of cold pixels")
    header["DATE"] = (datetime.now().isoformat(timespec="seconds"), "creation of the mask")
    for f in files:
        header["HISTORY"] = f"dark: {f.name}"
    output.parent.mkdir(parents=True, exist_ok=True)
    fits.writeto(output, mask, header, overwrite=True)
    result = MaskResult(output, mask.shape, nhot, ncold, sigma)
    logger.info(
        f"hot-pixel mask saved as '{output}': {nhot} hot"
        + (f", {ncold} cold" if cold else "")
        + f" pixels ({100 * result.fraction:.4f} %), sigma {sigma:.3g} ADU"
    )
    progress(total, total, "Done")
    return result


def mask_summary(path) -> str:
    """One line about a mask file, e.g. for a log or status line."""
    header = fits.getheader(path)
    parts = [Path(path).name]
    if "NHOT" in header:
        parts.append(f"{header['NHOT']} hot")
    if header.get("NCOLD"):
        parts.append(f"{header['NCOLD']} cold")
    if "EXPTIME" in header and "NFRAMES" in header:
        parts.append(f"{header['NFRAMES']} x {header['EXPTIME']:g}s darks")
    return ", ".join(parts)


def weight_name(frame) -> Path:
    """<dir>/<frame>.fits -> <dir>/<frame>.weight.fits"""
    frame = Path(frame)
    return frame.with_name(frame.name.removesuffix(".fits") + WEIGHT_SUFFIX)


def write_weights(frames: list, mask, destination, saturation: float | None = None) -> list[Path]:
    """
    One weight map per frame, ``<destination>/<frame name>``, with the
    frame's header (so TRACK, DATE-OBS and the WCS travel along through the
    crop and the rotation): a copy of the hot-pixel `mask`, which must have
    the frames' raw shape, or with `mask` None all 1 (for masks drawn later).
    With `saturation` (ADU) the pixels of the raw frame at or above it get
    weight 0 as well: their true value is unknown, so they never enter a
    catalogue or a stack. The weight map's header records the level
    (SATLEVEL) and the number of such pixels (NSATUR).
    """
    data = fits.getdata(Path(mask)).astype(np.uint8) if mask is not None else None
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    weights = []
    nsaturated = 0
    for frame in frames:
        frame = Path(frame)
        header = fits.getheader(frame)
        shape = (header.get("NAXIS2"), header.get("NAXIS1"))
        if data is None:
            weight = np.ones(shape, dtype=np.uint8)
        elif shape != data.shape:
            raise ValueError(
                f"hot-pixel mask {Path(mask).name} is {data.shape[1]} x {data.shape[0]} px, "
                f"the frame {frame.name} {shape[1]} x {shape[0]}: make the mask from darks of this camera"
            )
        else:
            weight = data.copy()  # the mask itself stays the same for the next frame
        for key in _SCALING_KEYS:
            header.remove(key, ignore_missing=True, remove_all=True)
        if mask is not None:
            header[MASK_KEY] = (Path(mask).name, "hot-pixel mask; weight 0 = bad pixel")
        if saturation is not None:
            saturated = fits.getdata(frame) >= saturation
            weight[saturated] = 0
            nsaturated += int(saturated.sum())
            header[SATURATION_KEY] = (float(saturation), "[ADU] raw pixels at or above it: weight 0")
            header[NSATURATED_KEY] = (int(saturated.sum()), "saturated pixels set to weight 0")
        fits.writeto(destination / frame.name, weight, header, overwrite=True)
        weights.append(destination / frame.name)
    what = f"hot-pixel mask {Path(mask).name}" if mask is not None else "weight 1 everywhere"
    if saturation is not None:
        what += f", saturated pixels (>= {saturation:g} ADU, {nsaturated} in all) weight 0"
    logger.info(f"{what} -> weight maps of {len(weights)} frames")
    return weights


def main(argv: list | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m astropype.hotpixel", description=__doc__.split("\n\n")[0])
    parser.add_argument("darks", nargs="+", type=Path, help="raw dark frames")
    parser.add_argument("--out", type=Path, required=True, help="the mask file to write")
    parser.add_argument("--method", choices=COMBINE_METHODS, default=DEFAULT_METHOD)
    parser.add_argument("--kappa", type=float, default=DEFAULT_KAPPA, help="threshold in robust sigma")
    parser.add_argument("--box", type=int, default=DEFAULT_BOX, help="local median filter size (odd)")
    parser.add_argument("--cold", action="store_true", help="mask cold pixels too")
    parser.add_argument("--clip-kappa", type=float, default=3.0, help="for --method kappa")
    parser.add_argument("--iterations", type=int, default=5, help="for --method kappa")
    args = parser.parse_args(argv)

    def progress(step, total, text):
        print(f"##PROGRESS {step} {total} {text}", flush=True)

    try:
        result = create_mask(
            args.darks, args.out, method=args.method, kappa=args.kappa, box=args.box, cold=args.cold,
            clip_kappa=args.clip_kappa, iterations=args.iterations, progress=progress,
        )
    except (ValueError, OSError) as exc:
        print(f"ERROR hotpixel: {exc}", flush=True)
        return 1
    print(f"##RESULT {result.nhot} {result.ncold} {result.fraction:.8f} {result.sigma:.6g} {result.path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
