"""Exercise a real UI and an active synthetic WAL writer in independent processes."""

import argparse
import os
from pathlib import Path
import socket
import subprocess
import sys
import time

import numpy as np

from calibration_campaign.backend import Frame, VALID
from calibration_campaign.settings import PIXELS
from calibration_campaign.storage import Store, utc, write_json
from run_calibration_campaign import launch_monitor


def live(root, screenshot):
    campaign=root/"campaigns"/"live-visual-check"
    metadata=campaign/"metadata"/"campaign.json"
    dbfile=campaign/"raw"/"campaign.sqlite"
    path=campaign/"metadata"/"progress.json"
    meta=dict(id=campaign.name,mode="full_single",software_version="v03",source="emulator",schema=1,
              acquisition_status="running",analysis_status="pending",active_pixels=PIXELS,pixels=PIXELS,masked=[],
              created=utc(),process_host=socket.gethostname(),process_id=os.getpid(),process_started_utc=utc(),
              stages={"reference/B600":dict(status="running")})
    write_json(metadata,meta)
    write_json(campaign/"metadata"/"voltages.json",{"CMP_B":{"mv":[float(c)*.56+219 for c in range(1024)]}})
    name="full/16"
    flag=np.full(512,VALID,np.uint8)
    grid=tuple(range(500,650))
    with Store(dbfile) as journal:
        journal.scan(name,dict(mode=("CMP_B",600),trim=[16]*512,repeats=2,grid=grid,
                               pixel_indices=list(range(512)),repeat_policy="adaptive_nonzero"))
        def write(g):
            center=543 + (np.arange(512)%16)*.8+(np.arange(512)//16)*.23
            count=np.rint(300*np.exp(-.5*((g-center)/6)**2)).astype("<u2")
            n=1+int(np.any(count))
            for r in range(n):
                base=count//(1+r*.04)
                journal.take(name,g,r,512,lambda:Frame(base,count,flag,{}),"emulator",
                             assess=lambda frame:dict(reference_frame_status="positive" if n==2 else "zero"))
            write_json(path,dict(comparator="CMP_B",bias_code=600,phase=name,global_code=g,repeat=n,
                       recent_frame_s=.012,utc=utc(),group_shots_session=journal.shots_saved,
                       pixel_samples_session=journal.samples_saved,saved_stages=0,planned_stages=1,
                       num=16,eta_s=max(0,(560-g)*.015),
                       reference=dict(unique_points_total=len(grid),unique_points_done=g-499,skipped=max(0,g-520))))
        for g in range(500,552):
            write(g)
        first=launch_monitor(campaign,root)
        deadline=time.monotonic()+7
        while time.monotonic()<deadline and first.poll() is None:
            time.sleep(.04)
            if time.monotonic()>deadline-5.7:
                break
        assert first.poll() is None
        first.kill()
        first.wait(timeout=10)
        before=journal.shots_saved
        write(552)
        assert journal.shots_saved>before
        command=[sys.executable,str(Path(__file__).resolve().parents[2]/"run_campaign_monitor.py"),
                 "--campaign",str(campaign),"--results-dir",str(root),"--screenshot",str(screenshot)]
        with (root/"monitor_restart.log").open("wb") as out:
            reopened=subprocess.Popen(command,stdout=out,stderr=out)
            for g in range(553,558):
                write(g)
                time.sleep(.12)
            reopened.wait(timeout=20)
        assert reopened.returncode==0 and screenshot.is_file()
        # The screenshot command closes the real Qt window. The same writer is still usable.
        before=journal.shots_saved
        write(558)
        assert journal.shots_saved>before
        assert journal.db.execute("PRAGMA quick_check").fetchone()[0]=="ok"
    print("Qt detached, killed, reopened, then closed. Writer continued with intact SQLite.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("screenshot",type=Path)
    args=parser.parse_args()
    live(args.root.resolve(),args.screenshot.resolve())
