"""Measure a full-grid, 512-pixel synthetic FAST with either archive on PYTHONPATH."""
import argparse
import contextlib
import hashlib
import json
from pathlib import Path
import time


from calibration_campaign import run_fast
from calibration_campaign.backend import Emulator
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store
from mgpd import MGPDClient


def reject(*args, **kwargs):
    raise AssertionError("Hardware access is forbidden in benchmark")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    opt = parser.parse_args()
    root = opt.output.resolve()
    root.mkdir(exist_ok=True, parents=True)
    MGPDClient.connect = reject
    settings = Settings(results_dir=str(root),generate_plots=False,export_analysis_archive=False)
    limits = Limits()
    start = time.perf_counter()
    prepared = prepare(settings,limits)
    emu = Emulator(prepared,settings,limits)
    with (root/"progress.log").open("w") as log, contextlib.redirect_stdout(log):
        path = run_fast(config=settings,limits=limits,backend=emu)
    total = time.perf_counter()-start
    database = path/"raw"/"campaign.sqlite"
    with Store(database,read_only=True) as db:
        frames, samples = db.db.execute("SELECT COUNT(*), SUM(sample_count) FROM shots").fetchone()
        maps = len(db.names("map/"))
        controls = len(db.names("verification/"))
    report = dict(seconds=total,frames=frames,pixel_samples=samples,maps=maps,controls=controls,
                  sqlite_bytes=database.stat().st_size,path=str(path),
                  csv={str(f.relative_to(path)):hashlib.sha256(f.read_bytes()).hexdigest()
                       for f in path.rglob("*.csv") if "metadata" not in f.parts})
    (root/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    print(frames, samples,total,path)


if __name__ == "__main__":
    main()
