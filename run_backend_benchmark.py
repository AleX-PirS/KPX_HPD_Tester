"""Launch the KPX v06.2 backend comparison."""

import os

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key,"1")

from backend_benchmark.cli import main


if __name__=="__main__":
    raise SystemExit(main())
