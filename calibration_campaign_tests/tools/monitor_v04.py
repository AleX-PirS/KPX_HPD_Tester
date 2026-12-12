"""Use the v04 scanner with a real detached Qt monitor and an active WAL."""

import argparse
from dataclasses import replace
import os
from pathlib import Path
import socket
import subprocess
import sys
from time import sleep

import numpy as np

from calibration_campaign.backend import Frame, VALID
from calibration_campaign.campaign import Campaign, _new_campaign
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store, utc
from run_calibration_campaign import launch_monitor


class ShapedMatrix:
    kind="emulator"

    def __init__(self, pixels):
        self.index={p:i for i,p in enumerate(pixels)}

    def acquire(self,mode,upper,trim,code,pixels,**_):
        sleep(.012)
        p=np.array([self.index[x] for x in pixels])
        center=476+7*(p%16)+3*((p//16)%10)
        n=np.rint(200*np.exp(-.5*((code-center)/4)**2)).astype(np.uint16)
        return Frame(n,n.copy(),np.full(len(n),VALID,"u1"),dict(
            get_pixel_requests=len(n),upo_acquisition_attempt_count=1,exposure_s=.010))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("screenshot",type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    limits=replace(Limits(),report_interval_s=.1)
    settings=Settings(results_dir=str(root),mode="full_single",single_comparator="CMP_B")
    prep=prepare(settings,limits)
    path,doc=_new_campaign(root,settings,limits,prep,"emulator","fixture","fixture")
    doc.update(acquisition_status="running",process_id=os.getpid(),process_host=socket.gethostname(),
               process_started_utc=utc(),progress_stages={"n_stages":1},
               stages={"reference/B600":{"status":"running"}})
    wrote=[]
    process=reopened=None
    with Store(path/"raw/campaign.sqlite") as db:
        run=Campaign(path,root,doc,db,ShapedMatrix(limits.pixels),prep,settings,limits)
        run.save()

        def watch(name,mode,code,repeat,done,total,eta,**rest):
            nonlocal process,reopened
            run.progress(name,mode,code,repeat,done,total,eta,**rest)
            if code>=440 and process is None:
                process=launch_monitor(path,root)
            if code>=536 and reopened is None:
                assert process is not None and process.poll() is None
                process.kill()
                process.wait(timeout=10)
                wrote.append(db.shots_saved)
                cmd=[sys.executable,str(Path(__file__).resolve().parents[2]/"run_campaign_monitor.py"),
                     "--campaign",str(path),"--results-dir",str(root),"--screenshot",str(args.screenshot.resolve()),
                     "--layer","automaton"]
                with (root/"monitor_restart.log").open("wb") as out:
                    reopened=subprocess.Popen(cmd,stdout=out,stderr=out)

        run.scanner.progress=watch
        run.scanner.noise("full/16",("CMP_B",600),np.full(len(run.pixels),16),128,3,expand=False)
        assert db.shots_saved>wrote[0]
        assert db.db.execute("PRAGMA quick_check").fetchone()[0]=="ok"
        assert reopened is not None and reopened.wait(timeout=20)==0
        assert args.screenshot.is_file()
        doc.update(acquisition_status="complete",analysis_status="complete",
                   stages={"reference/B600":{"status":"complete"}})
        run.save()
    print("Qt detached and reopened with active v04 masks. The SQLite writer continued and passed quick_check.")


if __name__=="__main__":
    main()
