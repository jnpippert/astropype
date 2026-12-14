"""astropype: building blocks for reducing astronomical CCD/CMOS images.

Each ``*fits`` function takes a list of FITS files, writes a new file per
input (``<prefix><name>``, in parallel with ``nproc`` > 1) and returns the
new paths; the matching ``*_func`` in ``astropype.funcs`` does the work on
one file and can be used on its own or with ``astropype.pool.init_pool``::

    from astropype import MasterBias, MasterFlat, dividefits, subtractfits

    # remove=False keeps the input files (the default deletes them: for copies)
    bias = MasterBias("masters").create(bias_files, method="median", nproc=4, remove=False)
    flat = MasterFlat("masters", "r", "20261202").create(flat_files, nproc=4, remove=False)
    debiased = subtractfits(lights, bias, nproc=4)        # s<name>.fits
    reduced = dividefits(debiased, flat, nproc=4)         # ds<name>.fits
"""

__version__ = "2.1.0"

from .fitstools import (  # noqa: E402
    binfits,
    cropfits,
    dividefits,
    modelfits,
    normfits,
    rotatefits,
    scalefits,
    subtract_overscan,
    subtractfits,
)
from .hotpixel import create_mask, write_weights  # noqa: E402
from .logger import log_to_file, logger  # noqa: E402
from .master import COMBINE_METHODS, MasterBias, MasterDark, MasterFlat, combine_frames  # noqa: E402
from .pool import init_pool  # noqa: E402
from .utilities import stage_files  # noqa: E402

__all__ = [
    "binfits", "cropfits", "dividefits", "modelfits", "normfits", "rotatefits", "scalefits",
    "subtract_overscan", "subtractfits",
    "MasterBias", "MasterDark", "MasterFlat", "combine_frames", "COMBINE_METHODS",
    "create_mask", "write_weights", "init_pool", "stage_files", "logger", "log_to_file",
]
