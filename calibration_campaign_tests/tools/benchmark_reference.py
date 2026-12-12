"""Generate and count a synthetic one-mode reference over the production grid."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import time

from calibration_campaign import run_full_single
from calibration_campaign.backend import Emulator
from calibration_campaign.reference import legacy_settings
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store
from mgpd import MGPDClient


class CleanEmulator(Emulator):
    """Complete synthetic readouts for timings. Fault handling has dedicated tests."""
    def acquire(self, *args, **kwargs):
        from calibration_campaign.backend import INVALID_DECODE, VALID
        result=super().acquire(*args,**kwargs)
        result.flags[(result.flags&INVALID_DECODE)!=0]=VALID
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--pixels",type=int,default=32)
    parser.add_argument("--strict",action="store_true")
    args=parser.parse_args()
    def forbidden(*_args,**_kwargs):
        raise AssertionError("Hardware access is forbidden")
    MGPDClient.connect=forbidden
    settings=Settings(results_dir=str(args.root),single_comparator="CMP_B",
                      generate_plots=False,export_analysis_archive=False)
    if args.strict:
        settings=legacy_settings(settings)
    all_limits=Limits()
    limits=replace(all_limits,pixels=all_limits.pixels[:args.pixels])
    emu=CleanEmulator(prepare(settings,limits),settings,limits)
    start=time.monotonic()
    path=run_full_single(config=settings,limits=limits,backend=emu,currents=(600,))
    with Store(path/"raw"/"campaign.sqlite",read_only=True,frozen=True) as db:
        entry=db.get("reference/B600")[0]
    source=args.root/"references"/entry["path"]
    result=dict(seconds=time.monotonic()-start,path=str(path),reference=str(source),
                pixels=args.pixels,db_bytes=source.stat().st_size,entry=entry,
                sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    (args.root/"report.json").write_text(json.dumps(result,indent=2)+"\n")
    print(f"Reference: {entry['n_shots']} frames in {result['seconds']:.3f}s")


if __name__=="__main__":
    main()
