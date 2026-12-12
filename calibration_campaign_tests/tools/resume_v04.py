"""Generate paused campaigns under earlier source trees and finish them in v04."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from compare_releases import GRID, shot_digest
from benchmark_reference import CleanEmulator
from calibration_campaign import run_fast, run_full_single
from calibration_campaign.backend import Emulator
from calibration_campaign.campaign import read_campaigns
from calibration_campaign.settings import Settings, prepare
from calibration_campaign.storage import Store


def verify(output, version, source, test):
    root=output/version
    root.mkdir(exist_ok=True,parents=True)
    script=Path(__file__).with_name("compare_releases.py")
    env={**os.environ,"PYTHONPATH":str(source)}
    interrupted=root/"interrupted"
    clean=root/"clean"
    clean_args=["--clean-readouts"] if version=="v03" else []
    with (root/"prior.log").open("w") as log:
        for path,case in ((interrupted,test),(clean,"finished_fast" if test=="inside_repeats" else "finished_reference")):
            subprocess.run([sys.executable,str(script),str(path),"--generate",case,*clean_args],cwd=source,
                           env=env,check=True,stdout=log,stderr=subprocess.STDOUT)
    path,doc=read_campaigns(interrupted)[0]
    with Store(path/"raw/campaign.sqlite",read_only=True) as db:
        confirmed=db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]
    settings=Settings(results_dir=str(interrupted),single_comparator="CMP_B",
                      generate_plots=False,export_analysis_archive=False,enable_live_gui=False)
    backend=CleanEmulator if version=="v03" else Emulator
    options=dict(config=settings,limits=GRID,resume_from=path,
                 backend=backend(prepare(settings,GRID),settings,GRID))
    result=run_fast(**options) if test=="inside_repeats" else run_full_single(currents=(300,),**options)
    assert result==path
    clean_path,_=read_campaigns(clean)[0]
    if test=="inside_repeats":
        assert shot_digest(result)==shot_digest(clean_path)
    else:
        def accepted(root):
            dbs=list((root/"references").rglob("*.sqlite"))
            assert len(dbs)==1
            with Store(dbs[0],read_only=True) as s:
                return [(name,g,r,f.count.tobytes(),f.raw.tobytes(),f.flags.tobytes())
                        for name,_ in s.scan_docs() for g,r,f in s.frames(name)]
        assert accepted(interrupted)==accepted(clean)
    return dict(version=version,case=test,verified_same_pointer=True,confirmed_before_resume=confirmed,
                reference_or_main_shots_equal=True,version_before=doc.get("software_version","v01"))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("v01",type=Path)
    p.add_argument("v02",type=Path)
    p.add_argument("v03",type=Path)
    a=p.parse_args()
    result=[]
    for version in ("v01","v02","v03"):
        result.append(verify(a.output.resolve(),version,getattr(a,version).resolve(),
                             "inside_repeats" if version!="v03" else "partial_reference"))
    (a.output/"resume_v04.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
