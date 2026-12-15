"""Start the Windows operator panel with v06.5 DIRECT background capture."""

import os

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key, "1")

from kpx_v063.gui import launch

if __name__ == "__main__":
    raise SystemExit(launch())
