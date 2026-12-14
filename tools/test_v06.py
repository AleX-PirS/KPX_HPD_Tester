"""Run native v06 tests with external network and non-Python children blocked."""

import argparse
import os
from pathlib import Path
import sys
import unittest

from offline_guard import assert_offline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pattern",default="test*.py")
    parser.add_argument("--suite",choices=("science","direct","both"),default="both")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    guard = root/"tools"/"test_guard"
    sys.path.insert(0,str(root))
    os.environ["PYTHONPATH"] = os.pathsep.join((str(guard),str(root/"tools"),str(root),
                                               os.environ.get("PYTHONPATH","")))
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    for variable in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[variable] = "1"
    assert_offline()
    runner = unittest.TextTestRunner(verbosity=2)
    folders = {"science":"calibration_campaign_tests","direct":"mgpd_direct_tests"}
    names = folders.keys() if args.suite=="both" else (args.suite,)
    results = [runner.run(unittest.TestLoader().discover(str(root/folders[name]),pattern=args.pattern))
               for name in names]
    return int(not all(result.wasSuccessful() for result in results))


if __name__ == "__main__":
    raise SystemExit(main())
