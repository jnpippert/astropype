# astropype

Building blocks for reducing astronomical CCD/CMOS images, to put together
your own reduction pipeline: calibration masters, FITS arithmetic that runs
over many files in parallel, and hot-pixel masks with weight maps.

## Installation

```bash
pip install astropype
```

## Usage

Every `*fits` function takes a list of FITS files, writes one new file per
input (`<prefix><name>`, next to the input) and returns the new paths. With
`nproc` > 1 the files are processed in a process pool.
On macOS and Windows a script that uses `nproc` > 1 needs its code under
`if __name__ == "__main__":` (Python's multiprocessing starts fresh processes).

```python
from astropype import MasterBias, MasterFlat, dividefits, subtractfits

# remove=False keeps the input files (the default deletes them: for copies)
bias = MasterBias("masters").create(bias_files, method="median", nproc=4, remove=False)
flat = MasterFlat("masters", "r", "20261202").create(flat_files, nproc=4, remove=False)
debiased = subtractfits(lights, bias, nproc=4)        # s<name>.fits
reduced = dividefits(debiased, flat, nproc=4)         # ds<name>.fits
```

| Module | Contents |
| --- | --- |
| `astropype.fitstools` | `subtractfits`, `dividefits`, `cropfits`, `rotatefits`, `binfits`, `subtract_overscan`, `normfits`, `scalefits`, `modelfits` |
| `astropype.funcs` | the per-file workers behind them (`subtract_func`, `divide_func`, …), usable on their own or with `astropype.pool.init_pool` |
| `astropype.master` | `MasterBias`, `MasterDark`, `MasterFlat`, `combine_frames` (mean, median, kappa-sigma; row blocks, so large stacks fit in memory) |
| `astropype.hotpixel` | hot-pixel masks from darks (`create_mask`, also `python -m astropype.hotpixel`), `write_weights` for SExtractor/SWarp weight maps (optionally with saturated pixels at weight 0) |
| `astropype.sky`, `astropype.badpixel`, `astropype.pixelmath` | sky models, star masks, bad pixels, clipping |
| `astropype.utilities` | staging archive frames under readable names, file helpers |
| `astropype.logger` | the shared logger; `log_to_file(path)` for one logfile per run |

A complete desktop app built on astropype is
[astroreduce](https://github.com/jnpippert/astroreduce).

## Development

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest            # runs in parallel via pytest-xdist (-n auto)
pytest -n 0       # serial, for debugging
```
