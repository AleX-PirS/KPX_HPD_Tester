"""Verify reanalysis using unmodified v01-v03 input directories."""

import argparse
import json
from pathlib import Path
from time import perf_counter

from calibration_campaign import run_analysis
from calibration_campaign.settings import Settings
from calibration_campaign.storage import sha256


def verify(root, origin):
    root.mkdir(exist_ok=True,parents=True)
    original=origin/"raw/campaign.sqlite"
    start=perf_counter()
    before=sha256(original)
    s=Settings(results_dir=str(root),generate_plots=False,export_analysis_archive=False)
    path=run_analysis(config=s,source_path=origin)
    elapsed=perf_counter()-start
    names=("metrics","features","maps","scurves","timing","diagnostics")
    tables=[p.relative_to(origin) for key in names for p in (origin/key).glob("*.csv")]
    check={p.as_posix():dict(published=(path/p).is_file(),
                            sha256_equal=(path/p).is_file() and sha256(path/p)==sha256(origin/p))
        for p in sorted(tables)}
    same=sha256(original)==before
    assert same
    return dict(elapsed_s=elapsed,source=origin.name,database_sha256=before,database_unchanged=same,
                byte_identical_tables=sum(r["sha256_equal"] for r in check.values()),checks=check)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output",type=Path)
    parser.add_argument("sources",nargs="+",type=Path)
    opt=parser.parse_args()
    rows=[verify(opt.output,s.resolve()) for s in opt.sources]
    (opt.output/"compatibility_v04.json").write_text(json.dumps(rows,indent=2)+"\n")
    for row in rows:
        print(row["source"],row["byte_identical_tables"],len(row["checks"]),row["elapsed_s"],flush=True)


if __name__=="__main__":
    main()
