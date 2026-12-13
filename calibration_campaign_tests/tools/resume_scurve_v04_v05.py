"""Produce interrupted v04 S-curves, then check explicit continuation in v05."""

import argparse
from dataclasses import replace
import json
import os
from pathlib import Path
import subprocess
import sys

from benchmark_reference import CleanEmulator
from compare_releases import shot_digest
from calibration_campaign import run_scurves
from calibration_campaign.campaign import read_campaigns
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store
from mgpd import MGPDClient


LIMITS=replace(Limits(),pixels=Limits().pixels[:32],report_interval_s=200.)


def forbidden(*args,**kwargs):
    raise AssertionError("This fixture forbids access to hardware")


def settings(root):
    return Settings(results_dir=str(root),single_comparator="CMP_B",generate_plots=False,
                    export_analysis_archive=False,enable_live_gui=False,preview_every=0)


def emulate(root, interrupt=None, resume=None):
    s=settings(root)
    adapter=CleanEmulator(prepare(s,LIMITS),s,LIMITS,interrupt=interrupt)
    try:
        path=run_scurves(config=s,backend=adapter,limits=LIMITS,currents=(600,),resume_from=resume)
    except ConnectionError:
        if interrupt is None:
            raise
        return None,len(adapter.calls)
    return path,len(adapter.calls)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--baseline",type=Path)
    p.add_argument("--generate",choices=("interrupted","clean"))
    a=p.parse_args()
    root=a.root.resolve()
    MGPDClient.connect=forbidden
    if a.generate:
        path,_=emulate(root,500 if a.generate=="interrupted" else None)
        if a.generate=="interrupted":
            assert path is None
        return
    base=a.baseline.resolve()
    env={**os.environ,"PYTHONPATH":str(base)}
    root.mkdir(exist_ok=True,parents=True)
    for tag in ("interrupted","clean"):
        subprocess.run([sys.executable,str(Path(__file__).resolve()),str(root/tag),"--generate",tag],
                       cwd=base,env=env,check=True)
    p,doc=read_campaigns(root/"interrupted")[0]
    baseline,_=read_campaigns(root/"clean")[0]
    with Store(p/"raw/campaign.sqlite",read_only=True) as db:
        recorded=db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]
    path,shots=emulate(root/"interrupted",resume=p)
    raw_match=shot_digest(path)==shot_digest(baseline)
    science=[]
    for rel in ("scurves/adaptive_detail_v04.csv","scurves/parameters.csv","scurves/profile_examples.csv"):
        assert (path/rel).read_bytes()==(baseline/rel).read_bytes(),rel
        science.append(rel)
    assert p==path and raw_match
    payload=dict(version=doc["software_version"],resume_kept_folder=p==path,already_recorded=recorded,
                 issued_after_resume=shots,physical_payload_matches=raw_match,identical_tables=science)
    (root/"resume_v04_v05.json").write_text(json.dumps(payload,indent=2)+"\n")


if __name__=="__main__":
    main()
