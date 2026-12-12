"""Measure standalone reprocessing with a selected frozen campaign and release."""
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

try:
    import resource
except ImportError:
    resource = None

from calibration_campaign import analysis
from calibration_campaign.settings import Settings
from calibration_campaign.storage import Store
from mgpd import MGPDClient


def forbid(*args, **kwargs):
    raise AssertionError("Hardware access is forbidden")


def main():
    MGPDClient.connect = forbid
    path = Path(sys.argv[1]).resolve()
    settings = Settings(generate_plots=False, export_analysis_archive=False)
    count = dict(control_npz=0)
    get = Store.get

    def counted(self, name):
        if name.startswith("verification/"):
            count["control_npz"] += 1
        return get(self, name)

    with patch.object(Store, "get", counted):
        start = time.perf_counter()
        tables = analysis.analyze(path, path.parent.parent, settings)
        seconds = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else None
    print(json.dumps(dict(seconds=seconds, max_rss_native=rss, count=count,
        hashes={k:hashlib.sha256((path/k).read_bytes()).hexdigest() for k in tables}),indent=2))


if __name__ == "__main__":
    main()
