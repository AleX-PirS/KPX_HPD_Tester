"""Conservative relative GAIN equalization; never generates loadable hardware maps."""
from collections import defaultdict
import math
import numpy as np
from .charge import GAIN_MODES
from .storage import write_json

def qualify(data):
    g=np.asarray(data["gain_secant_mv_per_ke"],float)
    asym=np.asarray(data["asymmetry"],float)
    # Reject individually implausible observations, not the physical channel.
    finite=np.isfinite(g)&(g>0)&np.asarray(data["valid_both"],bool)&np.isfinite(asym)&(abs(asym)<=.20)
    m=np.median(g[finite]) if finite.any() else np.nan
    return np.where(finite&(abs(g/m-1)<=.15),g,np.nan)

def metric(v,t):
    v=np.asarray(v);return dict(n=int(len(v)),rmse_percent=float(100*np.sqrt(np.mean((v/t-1)**2))) if len(v) else None,
                                 std_mv_per_ke=float(np.std(v,ddof=1)) if len(v)>1 else None)

def select_codes(codes, data, anchors, train, *, improvement=.005, tolerance=.05):
    """Data indexed by requested amplitude, matrix [gain, channel].
    Require the anchor and selected code at every training amplitude. No
    assumed missing data, no GAIN=1, no monotonic interpolation."""
    codes=np.asarray(codes,int)
    ix=int(np.flatnonzero(codes==anchors)[0])
    shape=data[train[0]].shape
    targets=np.array([np.nanmedian(data[q][ix]) if np.isfinite(data[q][ix]).any() else np.nan for q in train])
    selected=np.full(shape[1],-1,int);states=np.full(shape[1],"unresolved",dtype="U32")
    if not np.isfinite(targets).all():return selected,states,targets
    err=np.stack([abs(data[q]/t-1) for q,t in zip(train,targets)])
    anchor_err=err[:,ix,:]
    known=np.isfinite(anchor_err).all(0)
    selected[known]=anchors;states[known]="anchor_kept"
    for j in np.flatnonzero(known):
        base=anchor_err[:,j]
        e=err[:,:,j]
        valid=np.isfinite(e).all(0)&(codes>=2)&(codes!=anchors)&(e<=base[:,None]+1.e-12).all(0)&(e.max(0)<=tolerance)&(base.max()-e.max(0)>=improvement)
        candidates=np.flatnonzero(valid)
        if len(candidates):
            k=min(candidates,key=lambda x:(float(e[:,x].max()),abs(int(codes[x])-anchors),int(codes[x])))
            selected[j]=codes[k];states[j]="candidate_changed"
    return selected,states,targets

def export_calibration(path,db,doc,write_csv):
    groups=defaultdict(list)
    for stage in doc["plan"]:
        groups[(stage["current"],tuple(sorted(stage["fields"].items())))].append(stage)
    maprows=[];summary=[];maps=[];nominal_rows=[]
    n=len(doc["active_pixels"])
    for gi,((current,fields),stages) in enumerate(groups.items()):
        stages=sorted(stages,key=lambda s:s["gain"]);codes=np.array([s["gain"] for s in stages])
        values={}
        for a,pulse in enumerate(doc["pulses"]):
            q=float(pulse["requested_voltage_step_v"]*1000)
            arr=[]
            for stage in stages:
                item=db.get(stage["id"]+f"/result/q{a}")
                arr.append(qualify(item[1]) if item else np.full(n,np.nan))
            values[q]=np.stack(arr)
        if not values:continue
        qs=sorted(values)
        primary=min(qs,key=lambda q:(abs(q-120),-q))
        strategies=[("relative_single",(primary,))]
        if len(qs)>1:
            # use all available >=80 mV, or strongest pair if no two
            robust=tuple(q for q in qs if q>=80.)
            if len(robust)<2:robust=tuple(qs[-2:])
            strategies.append(("relative_multi",robust))
        for mode,(anchor,design,target_range) in GAIN_MODES.items():
            if anchor not in codes:
                for method,train in strategies:
                    summary.append(dict(group=gi,current=current,**dict(fields),mode=mode,anchor=anchor,method=method,train_mv="+".join(map(str,train)),eval_mv=None,known=0,changed=0,unresolved=n,n_paired=0,target=None,rmse_before=None,rmse_after=None,std_before=None,std_after=None,validation="anchor_not_measured"))
                continue
            ax=int(np.flatnonzero(codes==anchor)[0])
            design_m=np.nanmedian(values[primary][ax]) if np.isfinite(values[primary][ax]).any() else np.nan
            nominal_rows.append(dict(group=gi,current=current,**dict(fields),mode=mode,anchor=anchor,design_mv_per_ke=design,nominal_range_e=target_range,
                  requested_mv=primary,measured_median=design_m,nominal_target_status="diagnostic_only_uncalibrated_REF"))
            for method,train in strategies:
                codes_out,states,targets=select_codes(codes,values,anchor,train)
                known=states!="unresolved";changed=states=="candidate_changed"
                record=dict(group=gi,current=current,fields=dict(fields),mode=mode,anchor=anchor,method=method,training_amplitudes_mv=train,
                    target_mv_per_ke=[float(x) if np.isfinite(x) else None for x in targets],status="UNVERIFIED_NOT_FOR_LOADING",
                    coordinates=doc["active_pixels"],candidate_gain=[int(x) if x>=0 else None for x in codes_out],channel_status=states.tolist())
                maps.append(record)
                for j,(col,row) in enumerate(doc["active_pixels"]):
                    maprows.append(dict(group=gi,current=current,**dict(fields),mode=mode,anchor=anchor,method=method,train_mv="+".join(map(str,train)),
                        column=col,row=row,candidate_gain=int(codes_out[j]) if known[j] else None,status=states[j],verification="required"))
                for q in qs:
                    x=values[q][ax];y=np.full(n,np.nan)
                    for k,g in enumerate(codes):y[codes_out==g]=values[q][k,codes_out==g]
                    paired=np.isfinite(x)&np.isfinite(y)
                    target=float(np.nanmedian(x)) if np.isfinite(x).any() else np.nan
                    pre=metric(x[paired],target);post=metric(y[paired],target)
                    summary.append(dict(group=gi,current=current,**dict(fields),mode=mode,anchor=anchor,method=method,train_mv="+".join(map(str,train)),eval_mv=q,
                       known=int(known.sum()),changed=int(changed.sum()),unresolved=int((~known).sum()),n_paired=pre["n"],
                       target=target,rmse_before=pre["rmse_percent"],rmse_after=post["rmse_percent"],std_before=pre["std_mv_per_ke"],std_after=post["std_mv_per_ke"],
                       validation="training" if q in train else "held_out_amplitude_uniform_GAIN_not_hardware_map"))
    out=path/"analysis"
    write_csv(out/"gain_calibration_summary.csv",summary)
    write_csv(out/"gain_calibration_candidates_NOT_FOR_LOADING.csv",maprows)
    write_csv(out/"gain_nominal_comparison.csv",nominal_rows)
    write_json(out/"gain_calibration_candidates_NOT_FOR_LOADING.json",dict(status="UNVERIFIED_NOT_FOR_LOADING",
               notes="Nominal charge only; independent physical mixed-GAIN verification required. Missing anchor remains unresolved; GAIN=1 excluded.",maps=maps))
