"""Replay earlier S-curves using only committed archived observations at each stage."""

import argparse
import csv
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from calibration_campaign.scurve_estimation import transition
from calibration_campaign.scurve_plan import mask_intervals, plan_pixel


G=np.arange(1023,-1,-1)
COARSE=np.r_[G[::8],0]


def raw_archive(path, dataset):
    with ZipFile(path) as z:
        prefix=dataset+"/"
        meta=json.loads(z.read(prefix+"metadata.json"))
        rows=list(csv.DictReader(io.StringIO(z.read(prefix+"raw/measurement_index.csv").decode("utf-8-sig"))))
        lut=np.full(1024,np.nan)
        calib=prefix+f"inputs/calibrations/{meta['threshold_dac']}.csv"
        table=pd.read_csv(z.open(calib))
        col=next(c for c in table if "code" in c.lower() or c.strip().lower()=="dac")
        mv=next(c for c in table if "voltage" in c.lower() or "volt" in c.lower())
        lut[table[col].astype(int).to_numpy()]=1000*table[mv].to_numpy()
        groups=defaultdict(list)
        for row in rows:
            if row["status"]!="complete" or row["acquisition_type"] not in ("signal","background") or not row["pulse_amplitude"]:
                continue
            contract=json.loads(row["acquisition_key"])
            if contract.get("injection_group_id")!="all":
                continue
            groups[row["stage"]].append(row)
        for phase,rows in groups.items():
            sig=np.full((1024,512),np.nan,dtype=np.float32)
            bg=np.full_like(sig,np.nan)
            sat=np.zeros(sig.shape,bool)
            repeats=np.zeros(sig.shape,dtype=np.uint8)
            times=set()
            names=("column","row","selected_count","measurement_valid","counter_decode_valid","counter_saturated",
                   "shutter_duration_s")
            selected=sorted(rows,key=lambda r:(r["scan_phase"]!="coarse",r["scan_phase"]=="fine",-int(r["repeat_index"])))
            for row in selected:
                i=int(row["threshold_dac_code"])
                with z.open(prefix+"raw/"+row["relative_path"]) as file:
                    p=pd.read_csv(file,usecols=lambda name:name in names)
                times.update(float(t) for t in p.shutter_duration_s.unique())
                good=p.measurement_valid.to_numpy(dtype=bool)&p.counter_decode_valid.to_numpy(dtype=bool)
                cols=(p.row*16+p.column-16).to_numpy(dtype=int)
                dest=sig if row["acquisition_type"]=="signal" else bg
                dest[i,cols[good]]=p.selected_count.to_numpy()[good]
                if dest is sig:
                    repeats[i,cols[good]]|=1<<int(row["repeat_index"])
                    sat[i,cols[good]]=p.counter_saturated.to_numpy(dtype=bool)[good]
            pulse=json.loads(rows[0]["pulse_amplitude"])
            yield dict(dataset=dataset,phase=phase,comparator=meta["comparator_under_test"],
                       nominal_mv=pulse["requested_voltage_step_v"]*1000,
                       applied_mv=pulse["voltage_step_v"]*1000,exposures_s=sorted(times)),lut,sig,bg,sat,repeats


def assess(lut,sig,sat,repeats,bg,plateau_points):
    stats=Counter()
    error=[]
    width_change=[]
    masks=np.zeros((1024,sig.shape[1]),bool)
    for i in range(sig.shape[1]):
        coarse=sig[COARSE,i]
        if not np.isfinite(coarse).any():
            stats["no_coarse_observations"]+=1
            continue
        p=plan_pixel(COARSE,lut[COARSE],coarse,np.where(np.isfinite(coarse),1,0),sat[COARSE,i],G,lut,
                     center=np.nan,plateau_points=plateau_points)
        stats[p.kind]+=1
        stats["plan_"+p.reason]+=1
        stats["coarse_usable_sum"]+=int(np.isfinite(coarse).sum())
        if p.probe is not None:
            stats["planned_intermediate_search"]+=1
        mask=mask_intervals(G,p.intervals)
        masks[:,i]=mask
        y=np.where(sat[G,i],np.nan,sig[G,i])
        shared=np.isfinite(y)
        count=np.where(shared,1,0)
        stats["planned_codes"]+=int(mask.sum())
        stats["present_codes"]+=int((mask&shared).sum())
        stats["all_required_single_observations"]+=int(shared[mask].all())
        stats["all_required_double_observations"]+=int((repeats[G,i][mask]>=3).all())
        ctr=lut[p.center_code]
        if not np.isfinite(ctr):
            continue
        sides=[]
        for polarity in (-1,1):
            old=transition(G,lut[G],y,count,np.zeros(len(G),bool),ctr,np.nan,polarity,minimum=1)
            new=transition(G,lut[G],np.where(mask,y,np.nan),np.where(mask,count,0),
                           np.zeros(len(G),bool),ctr,np.nan,polarity,minimum=1)
            if old["complete"]:
                stats["archive_bracket"]+=1
                lo,hi=old["g_transition_lo"],old["g_transition_hi"]
                if mask[(G>=lo)&(G<=hi)].all():
                    stats["planned_archive_bracket"]+=1
                label="positive" if polarity>0 else "negative"
                stats["archive_bracket_"+label]+=1
                stats["captured_"+label]+=int(mask[(G>=lo)&(G<=hi)].all())
                if np.isfinite(old["v50_mv"]) and np.isfinite(new["v50_mv"]):
                    error.append(abs(new["v50_mv"]-old["v50_mv"]))
                    width_change.append(abs(new["width_mv"]-old["width_mv"]))
            if np.isfinite(old["g_plateau"]) and old["complete"]:
                sides.append(old["g_plateau"])
        if len(sides)==2:
            core=(G>=min(sides))&(G<=max(sides))
            if shared[core].all():
                stats["archive_central_span"]+=1
                stats["planned_central_span"]+=int(mask[core].all())
        for anchor,x in ((p.anchors[1],0),(p.anchors[5],1)):
            if anchor>=0:
                stats["coarse_plateau_anchors"]+=1
                other=bg[anchor,i]
                if np.isfinite(other) and other>0.15*sig[anchor,i]:
                    stats["coarse_plateau_with_high_direct_background"]+=1
    return dict(stats,planned_fine_shutter=2*int(masks.any(1).sum()),planned_fine_get_pixel=2*int(masks.sum()),
        common_single_observation_v50=len(error),median_abs_v50_mv=float(np.median(error)) if error else None,
        max_abs_v50_mv=float(np.max(error)) if error else None,
        median_width_difference_mv=float(np.median(width_change)) if width_change else None,
        max_width_difference_mv=float(np.max(width_change)) if width_change else None)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("datasets",nargs="+")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    rows=[]
    for dataset in args.datasets:
        for info,lut,sig,bg,sat,rep in raw_archive(args.archive,dataset):
            for k in (2,3):
                rows.append(dict(info,plateau_points=k,**assess(lut,sig,sat,rep,bg,k)))
            print(dataset,info["phase"],rows[-2].get("CONTINUOUS",0),rows[-2].get("archive_bracket",0),flush=True)
            name=f"{dataset}_{info['phase']}"
            # Keep compact representative primary archived profiles. The
            # original archive remains required for full-matrix replay.
            np.savez_compressed(args.output/(name+".npz"),global_code=np.arange(1024),voltage_mv=lut,
                                signal=sig[:,::67],background=bg[:,::67],saturated=sat[:,::67])
    (args.output/"historical_v05.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2)+"\n")
    pd.DataFrame(rows).to_csv(args.output/"historical_v05.csv",index=False)


if __name__=="__main__":
    main()
