"""Run autonomous v06.2 regression without external sockets."""

import os
from pathlib import Path
import sys
import unittest

from offline_guard import assert_offline

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
os.environ["QT_QPA_PLATFORM"]="offscreen"
os.environ["OPENBLAS_NUM_THREADS"]="1"
assert_offline()
result=unittest.TextTestRunner(verbosity=2).run(
    unittest.TestLoader().discover(str(root/"backend_benchmark_tests")))
raise SystemExit(0 if result.wasSuccessful() else 1)
