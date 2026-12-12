"""Measure the same synthetic frame writer with and without a detached Qt monitor."""

import argparse
import json
from pathlib import Path
import random
import socket
import time

import numpy as np

from calibration_campaign.backend import Frame, VALID
from calibration_campaign.settings import PIXELS
from calibration_campaign.storage import Store, utc, write_json
from run_calibration_campaign import launch_monitor


def one(root, label, with_gui, frames, delay):
    campaign=root/"campaigns"/label
    raw=campaign/"raw"/"campaign.sqlite"
    metadata=campaign/"metadata"/"campaign.json"
    import os
    meta=dict(id=label,software_version="v03",mode="full_single",source="emulator",
              created=utc(),acquisition_status="running",analysis_status="pending",
              process_id=os.getpid(),process_host=socket.gethostname(),process_started_utc=utc(),
              active_pixels=PIXELS,pixels=PIXELS,masked=[],stages={"reference/B600":dict(status="running")})
    write_json(metadata,meta)
    write_json(campaign/"metadata"/"voltages.json",{"CMP_B":{"mv":[float(g) for g in range(1024)]}})
    process=launch_monitor(campaign,root) if with_gui else None
    clock_start=time.monotonic()
    delays=[]
    peak_wal=0
    existing=False
    try:
        # Identical local write sizes, phases and schedule in paired runs.
        grid=list(range(400,751))
        rng=np.random.default_rng(42)
        flags=np.full(len(PIXELS),VALID,np.uint8)
        phase=0
        with Store(raw) as db:
            for index in range(frames):
                name=f"full/{phase:02d}"
                g=400+index%351
                if g==400:
                    db.scan(name,dict(mode=("CMP_B",600),trim=[phase]*len(PIXELS),
                                      grid=grid,repeats=1,pixel_indices=list(range(len(PIXELS)))))
                counts=rng.poisson(1+80*np.exp(-.5*((g-550-np.arange(512)%19)/8)**2)).astype("<u2")
                frame=Frame(counts,counts,flags,{})
                def acquire():
                    if delay:
                        time.sleep(delay)
                    return frame
                start=time.perf_counter()
                db.take(name,g,0,len(PIXELS),acquire,"emulator")
                delays.append(time.perf_counter()-start)
                if index%20==0 or index==frames-1:
                    wal=raw.with_name(raw.name+"-wal")
                    peak_wal=max(peak_wal,wal.stat().st_size if wal.exists() else 0)
                    write_json(campaign/"metadata"/"progress.json",dict(
                        phase=name,global_code=g,num=phase,comparator="CMP_B",bias_code=600,utc=utc(),
                        repeat=1,committed=index%351+1,total=351,group_shots_session=index+1,
                        pixel_samples_session=(index+1)*len(PIXELS),saved_stages=0,planned_stages=1,
                        recent_frame_s=float(np.mean(delays[-20:])),wal_bytes=peak_wal))
                if g==750:
                    phase+=1
            existing=process is not None and process.poll() is None
            if process and not existing:
                raise RuntimeError((campaign/"metadata"/"monitor.log").read_text())
        meta.update(acquisition_status="complete",analysis_status="complete")
        write_json(metadata,meta)
    finally:
        if process and process.poll() is None:
            process.terminate()
            process.wait(timeout=10)
    p50,p95,p99=np.percentile(delays,[50,95,99])
    return dict(gui=with_gui,n=frames,synthetic_shutter_s=delay,elapsed_s=time.monotonic()-clock_start,
                p50_ms=1000*p50,p95_ms=1000*p95,p99_ms=1000*p99,wal_max_bytes=peak_wal,
                monitor_running=existing)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--frames",type=int,default=1250)
    parser.add_argument("--delay",type=float,default=.004)
    parser.add_argument("--pairs",type=int,default=3)
    args=parser.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    order=[True,False]*args.pairs
    random.Random(2026).shuffle(order)
    values=[]
    for i,gui in enumerate(order):
        values.append(one(args.root.resolve(),f"comparison-{i:02}",gui,args.frames,args.delay))
        (args.root/"report.json").write_text(json.dumps(values,indent=2)+"\n")
        print(values[-1],flush=True)


if __name__=="__main__":
    main()
