"""Hot-pixel masks: detection, the mask file, its command line and the
weight maps made from it."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from astropy.io import fits

from astropype import hotpixel

from conftest import NX, NY, make_header

HOT = [(5, 30), (20, 50), (33, 7)]  # (y, x) on the raw sensor
COLD = (12, 12)


def _dark(level=600.0, seed=0, cosmic=None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:NY, 0:NX]
    data = level + 0.5 * xx + rng.normal(0, 2, (NY, NX))  # gradient + read noise
    for y, x in HOT:
        data[y, x] += 400
    data[COLD] -= 300
    if cosmic is not None:
        data[cosmic] += 5000
    return data.astype(np.float32)


@pytest.fixture
def darks(tmp_path):
    files = []
    for i in range(5):
        path = tmp_path / "darks" / f"dark_{i}.fits"
        path.parent.mkdir(exist_ok=True)
        header = make_header(obj="dark_pipeline", filt="O", exptime=300, wcs=False,
                             dateobs=f"2026-12-0{2 + i % 2}T07:00:0{i}")
        header["READMODE"], header["GAIN"], header["OFFSET"] = "High Gain 16BIT", 56, 14
        fits.writeto(path, _dark(seed=i, cosmic=(30, 40) if i == 0 else None), header)
        files.append(path)
    return files


def test_detect_finds_hot_and_cold_pixels():
    hot, cold, sigma = hotpixel.detect(_dark(), kappa=5, box=5)
    assert sorted(zip(*np.nonzero(hot))) == sorted(HOT)
    assert not cold.any()  # only on request
    assert 1.0 < sigma < 4.0  # the read noise, not the gradient
    _, cold, _ = hotpixel.detect(_dark(), kappa=5, box=5, cold=True)
    assert list(zip(*np.nonzero(cold))) == [COLD]
    with pytest.raises(ValueError):
        hotpixel.detect(_dark(), box=4)


def test_create_mask(darks, tmp_path):
    steps = []
    out = tmp_path / "masks" / "hp.fits"
    result = hotpixel.create_mask(darks, out, progress=lambda *a: steps.append(a))
    assert steps[-1] == (3, 3, "Done")
    mask, header = fits.getdata(out, header=True)
    assert mask.dtype == np.uint8 and mask.shape == (NY, NX)
    # the cosmic ray in one dark is no hot pixel: the median rejects it
    assert sorted(zip(*np.nonzero(mask == 0))) == sorted(HOT)
    assert (result.nhot, result.ncold) == (3, 0) and result.fraction == pytest.approx(3 / (NX * NY))
    assert header["NHOT"] == 3 and header["NFRAMES"] == 5 and header["EXPTIME"] == 300
    assert header["READMODE"] == "High Gain 16BIT" and header["GAIN"] == 56 and header["KAPPA"] == 5
    assert sum("dark: dark_" in str(h) for h in header["HISTORY"]) == 5
    assert "5 x 300s darks" in hotpixel.mask_summary(out)
    assert hotpixel.mask_filename("qhy") == "qhy_hotpixel.fits" and hotpixel.mask_filename("c5d") == "c5d_hotpixel.fits"


def test_mean_combination_takes_the_cosmic_ray_for_a_hot_pixel(darks, tmp_path):
    mask = fits.getdata(hotpixel.create_mask(darks, tmp_path / "m.fits", method="mean").path)
    assert mask[30, 40] == 0  # why the median is the default


def test_cli(darks, tmp_path):
    out = tmp_path / "cli.fits"
    result = subprocess.run([sys.executable, "-m", "astropype.hotpixel", "--out", str(out), "--cold",
                             "--kappa", "6", *map(str, darks)], capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "##PROGRESS 0 3" in result.stdout
    line = next(l for l in result.stdout.splitlines() if l.startswith("##RESULT"))
    assert line.split()[1:3] == ["3", "1"] and line.endswith(str(out))
    assert fits.getval(out, "COLDPIX") is True
    bad = subprocess.run([sys.executable, "-m", "astropype.hotpixel", "--out", str(out), str(tmp_path / "nope.fits")],
                         capture_output=True, text=True, timeout=60)
    assert bad.returncode == 1 and "ERROR hotpixel" in bad.stdout


def test_write_weights(tmp_path, darks):
    mask = hotpixel.create_mask(darks, tmp_path / "m.fits").path
    frame = tmp_path / "light.fits"
    header = make_header()
    header["BZERO"], header["BSCALE"], header["TRACK"] = 32768, 1, "1"
    fits.writeto(frame, np.zeros((NY, NX), dtype=np.int16), header)
    (weight,) = hotpixel.write_weights([frame], mask, tmp_path / "weights")
    data, wheader = fits.getdata(weight, header=True)
    assert weight.name == frame.name and data.dtype == np.uint8 and data[HOT[0]] == 0
    assert "BZERO" not in wheader and wheader["TRACK"] == "1" and wheader[hotpixel.MASK_KEY] == "m.fits"
    assert hotpixel.weight_name(tmp_path / "a.fits") == tmp_path / "a.weight.fits"

    small = tmp_path / "small.fits"
    fits.writeto(small, np.zeros((10, 10), dtype=np.float32))
    with pytest.raises(ValueError, match="make the mask from darks of this camera"):
        hotpixel.write_weights([small], mask, tmp_path / "weights")
