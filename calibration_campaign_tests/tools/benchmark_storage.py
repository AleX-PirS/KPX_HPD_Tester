"""Measure ZIP codecs and telemetry overhead on a copied database."""
import json
from pathlib import Path
import tempfile
import time
import zipfile

import numpy as np

from calibration_campaign.backend import Frame
from calibration_campaign.storage import Store
from calibration_campaign.telemetry import Profiler


def measure(path):
    sizes = {}
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        for label, method in (("deflated",zipfile.ZIP_DEFLATED),("stored",zipfile.ZIP_STORED)):
            target = Path(temp)/f"{label}.zip"
            start = time.perf_counter()
            with zipfile.ZipFile(target,"w",compression=method,compresslevel=3,allowZip64=True) as archive:
                archive.write(path,"raw/campaign.sqlite")
            size = target.stat().st_size
            with zipfile.ZipFile(target) as archive:
                if archive.testzip() is not None:
                    raise RuntimeError("Archive verification failed")
            sizes[label] = dict(seconds=time.perf_counter()-start,bytes=size)
        rows = {}
        rng = np.random.default_rng(42)
        frames = [Frame(rng.integers(0,65535,512,dtype="<u2"),
                       rng.integers(0,65535,512,dtype="<u2"),np.ones(512,"u1"),{})
                  for _ in range(32)]
        for label, observer in (("without_profile",None),("with_profile",Profiler())):
            target = Path(temp)/f"{label}.sqlite"
            with Store(target,profiler=observer) as db:
                db.scan("benchmark",{})
                start = time.perf_counter()
                for j in range(3000):
                    db.take("benchmark",j,0,512,lambda:frames[j%len(frames)],"emulator")
                rows[label] = 1000*(time.perf_counter()-start)/3000
    return dict(raw_bytes=path.stat().st_size,zip=sizes,mean_frame_ms=rows)


if __name__ == "__main__":
    import sys
    print(json.dumps(measure(Path(sys.argv[1])),indent=2))
