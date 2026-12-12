"""Replay archived CMP_B observations in G order without filling historical gaps."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from calibration_campaign.adaptive_noise import NoiseState, StopRule, estimator, remaining_voltage
from calibration_campaign.scans import Profile


def simulate(tensor, saturated, present, voltage, tail, trim):
    grid=np.arange(400,751)
    remaining=remaining_voltage(grid,voltage)
    values=tensor[trim,grid]
    saturated=saturated[trim,grid]
    entered=present[trim,grid]
    original=values.copy()
    cs=np.full_like(values,np.nan)
    retained=np.zeros_like(saturated)
    n=values.shape[-1]
    state=NoiseState(n,StopRule(tail,1.))
    full=NoiseState(n,StopRule(tail,1.))
    all_slots=np.arange(n)
    frames=reads=reference_frames=0
    tails={}
    for i,g in enumerate(grid):
        x=original[i]
        first=x[0]
        # Preserve a missing archived G as a gap in both state trackers.
        if not entered[i]:
            continue
        base_repeat=bool((first>0).any() or saturated[i,0].any() or not np.isfinite(first).all())
        selected=x[:1+base_repeat]
        y=np.mean(selected,axis=0)
        full.update(g,voltage[g],remaining[0][i],remaining[1][i],all_slots,y,
                    saturated[i,:1+base_repeat].any(0))
        reference_frames+=1+base_repeat
        live=np.flatnonzero(~state.finished)
        if not live.size:
            continue
        second=bool((first[live]>0).any() or saturated[i,0,live].any() or not np.isfinite(first[live]).all())
        r=1+second
        cs[i,:r,live]=x[:r,live].T
        retained[i,:r,live]=saturated[i][:r,live].T
        frames+=r
        reads+=r*len(live)
        final=state.update(g,voltage[g],remaining[0][i],remaining[1][i],live,
                           np.mean(x[:r,live],axis=0),saturated[i][:r,live].any(0))
        if len(final):
            tails[int(g)]=len(final)
    # Compare only the continuation present in the archive. A first new
    # cluster needs a measured adjacent zero gap and voltage separation.
    missed_near=missed_remote=peak_changed=0
    for j in np.flatnonzero(state.finished):
        post=(grid>state.end[j]) & entered & np.any(original[:,:,j]>0,axis=1)
        i=np.flatnonzero(post)
        if not len(i):
            continue
        margin=max(2.,1.5*(state.max_v[j]-state.min_v[j]))
        distance=np.abs(voltage[grid[i]]-state.peak_v[j])
        missed_near+=int(np.min(distance)<=margin)
        missed_remote+=int(np.max(distance)>margin)
        peak_changed+=int(np.nanmax(original[i,:,j])>state.max_count[j])
    state.finalize()
    full.finalize()
    baseline=original.copy()
    ref_second=(np.any(original[:,0]>0,axis=1)|saturated[:,0].any(1)|~np.isfinite(original[:,0]).all(1))
    baseline[~ref_second,1]=np.nan
    old=estimator(Profile(grid,voltage[grid],baseline,saturated),full.arrays())
    new=estimator(Profile(grid,voltage[grid],cs,retained),state.arrays())
    center=abs(old["center"]-new["center"])
    width=abs(old["width"]-new["width"])
    change_max=abs(old["peak_center"]-new["peak_center"])

    def median(a):
        return float(np.nanmedian(a)) if np.isfinite(a).any() else None

    def max_abs(a):
        return float(np.nanmax(a)) if np.isfinite(a).any() else None

    return dict(tail=tail,num=trim,paired_g=int(entered.sum()),frames=frames,reads=reads,
                reference_frames=reference_frames,reference_reads=reference_frames*n,
                g_closed={str(g):t for g,t in tails.items()},
                closed=int(state.finished.sum()),raw_response=int(full.response.sum()),
                resolved=int(np.isfinite(new["center"]).sum()),
                strict=int((new["fit_status"]==1).sum()),
                resolved_full_archive=int(np.isfinite(old["center"]).sum()),
                common_fit=int(np.isfinite(center).sum()),median_center_delta_mv=median(center),
                median_width_delta_mv=median(width),median_peak_delta_mv=median(change_max),
                max_center_delta_mv=max_abs(center),max_width_delta_mv=max_abs(width),
                max_peak_delta_mv=max_abs(change_max),changed_peak=int((change_max>1e-9).sum()),
                missed_near=missed_near,missed_remote=missed_remote,larger_later_peak=peak_changed)


def describe(counts,sat,present,voltage):
    rows=[]
    n_codes=np.arange(1024)
    for trim in range(len(counts)):
        real=present[trim,:]
        observed=counts[trim,real]
        if not len(observed):
            continue
        provided=n_codes[real]
        mean=(observed[:,0]+observed[:,1])/2
        peak=np.max(np.where(np.isfinite(mean),mean,0),axis=0)
        above=mean>=.25*peak[None,:]
        significant=above.sum(0)
        near=np.zeros(len(peak),bool)
        separated=np.zeros(len(peak),bool)
        mid=(mean[1:-1]>=mean[:-2])&(mean[1:-1]>mean[2:])&above[1:-1]&(peak>0)
        triples=(np.diff(provided)[:-1]==1)&(np.diff(provided)[1:]==1)
        for j in np.flatnonzero(mid.any(0)):
            maxima=provided[1:-1][mid[:,j]&triples]
            close=np.diff(maxima)
            near[j]=np.any((close>=2)&(close<=10))
            for left,right in zip(maxima[:-1],maxima[1:]):
                span=(provided>left)&(provided<right)
                if span.sum()!=right-left-1:
                    continue
                y=mean[span,j]
                sustained=np.convolve((y==0).astype(int),np.ones(7,dtype=int),mode="valid") if len(y)>=7 else []
                separated[j]|=np.any(np.asarray(sustained)==7)
        rows.append(dict(num=trim,paired_total=int(real.sum()),no_positive=int((peak==0).sum()),
                         narrow_1_to_3_measured_above_quarter=int(((peak>0)&(significant<=3)).sum()),
                         wide_at_least_8_measured_above_quarter=int(((peak>0)&(significant>=8)).sum()),
                         with_detected_near_maxima=int(near.sum()),with_confirmed_separate_lobes=int(separated.sum()),
                         saturated=int(sat[trim,real].any(axis=(0,1)).sum())))
    diffs=np.diff(voltage)
    direction=np.sign(np.nanmedian(diffs))
    return dict(by_num=rows,lut_local_reversals=int(np.sum(diffs*direction<0)),
                band_reversals=int(np.sum(diffs[400:750]*direction<0)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    source=parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--tensor",type=Path)
    source.add_argument("--archive",type=Path)
    parser.add_argument("--dataset")
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    if args.tensor:
        with np.load(args.tensor,allow_pickle=False) as t:
            data=[t[k] for k in ("counts","saturated","present","voltage","exposure")]
    else:
        from study_historical_ab import load_pair_tensor
        data=load_pair_tensor(args.archive,args.dataset)
    counts,sat,present,voltage,exposures=data
    rows=[simulate(counts,sat,present,voltage,n,t) for n in (5,7,10) for t in range(32)]
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/"ab_replay_v04.json").open("w") as file:
        json.dump(dict(exposure_s=list(exposures),whole_archive_pairs=int(present.sum()),
                       archive_missing_codes_are_unknown=True,real_shapes=describe(counts,sat,present,voltage),
                       rows=rows),file,indent=2)
    seen=[{k:v for k,v in row.items() if k!="g_closed"} for row in rows]
    with (args.output/"ab_replay_v04.csv").open("w",newline="") as file:
        out=csv.DictWriter(file,list(seen[0]))
        out.writeheader()
        out.writerows(seen)


if __name__=="__main__":
    main()
