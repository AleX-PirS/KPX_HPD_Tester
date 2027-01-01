"""Read-only CSA reanalysis from committed frames, never connected to hardware."""
from pathlib import Path
from dataclasses import replace
import math
import shutil
import numpy as np
from .settings import Settings, Limits, prepare
from .storage import Store, read_json, write_json, utc
from .scans import profile_buffer, set_sample, load_profile
from .scurve_estimation import characterize_pixel, observations, edge_background, invalidate_edge, secondary_plateau
from .scurve_plan import Plan
from .csa import derive_metrics, export_results, _write_csv

def recover_profile(db, scans, base, lut):
    md=scans[base+"/sig"]
    det=profile_buffer(md,lut)
    pos={int(k):i for i,k in enumerate(det.codes)}
    for suffix in ("sig","sig_extension","sig_quality_rescue"):
        scan=base+"/"+suffix
        if scan not in scans:continue
        for g,r,f in db.frames(scan):
            set_sample(det,pos[g],r,f)
    bname=base+"/bg_sparse"
    bg=load_profile(db,bname,scans[bname],lut) if bname in scans else None
    bgmean=bg.aggregate()[0] if bg is not None else np.full((len(det.codes),det.counts.shape[2]),np.nan)
    if bg is not None:
        bgmean=np.where(bg.saturated.any(1),np.nan,bgmean)
    return det,bgmean

def refit(db,scans,base,lut,noise):
    meta,old=db.get("scurve_state/"+base)
    det,bg=recover_profile(db,scans,base,lut)
    y,n,unstable=observations(det.counts,det.saturated)
    code=det.codes;volts=det.voltage;out={};diagnostic=[]
    nominal=meta["nominal_n"]
    size=len(noise["center"])
    for j in range(size):
        intervals=tuple(tuple(map(int,a)) for a in old["intervals"][j] if a[0]>=0)
        if not intervals: intervals=((int(code.min()),int(code.max())),)
        bounds=(min(x[0] for x in intervals),max(x[1] for x in intervals))
        plan=Plan(str(old["detail_mode"][j]),"recorded_plan",intervals,bounds,(),int(old["center_code"][j]),None, np.empty(0))
        c=float(noise["center"][j]);w=float(noise["width"][j])
        sides,shape=characterize_pixel(code,volts,y[:,j],n[:,j],unstable[:,j],det.saturated[:, :, j].any(1),plan,
                   center=c,width=w,minimum=1,critical_minimum=2,nominal_n=nominal)
        before_bg=all(s["levels_reliable"] for s in sides)
        local_sat=det.saturated[:,:,j].any()
        for k,side in enumerate(sides):
            # Preserve strict signal-only estimate separately from the independently controlled result.
            reason=edge_background(volts,bg[:,j],side)
            secondary=secondary_plateau(volts,y[:,j],n[:,j],shape["noise_center"],w,(-1,1)[k],side,nominal)
            diagnostic.append(dict(index=j,side=k,signal_only_v50_mv=side["v50_mv"],plateau=side["plateau"],
                secondary_counts=secondary[0],secondary_ratio=secondary[1],secondary_voltage_mv=secondary[2],
                local_background_reason=reason or "controlled",old_plateau=old["plateau"][k,j],old_v50_mv=old["v50_mv"][k,j]))
            if side["levels_reliable"] and (reason or local_sat):
                invalidate_edge(side,"saturated_profile" if local_sat else reason)
            for name,val in side.items():
                if name not in out:out[name]=np.empty((2,size),dtype="U64" if isinstance(val,str) else float)
                out[name][k,j]=val
        ok=all(s["levels_reliable"] for s in sides)
        shape["edge_pair_valid"]=ok
        shape["profile_complete"]=ok and shape["physical_complete"]
        shape["signal_pair_before_bg"]=before_bg and not local_sat
        if shape["profile_status"]=="COMPLETE_AND_VALID" and not shape["profile_complete"]:
            shape["profile_status"]="COMPLETE_BUT_AMBIGUOUS"
        for name,val in shape.items():
            if name not in out:out[name]=np.empty(size,dtype="U64" if isinstance(val,str) else type(val))
            out[name][j]=val
    return out,diagnostic

def run(source,destination,progress=None):
    source=Path(source).resolve();destination=Path(destination).resolve()
    if destination==source or destination.is_relative_to(source):raise ValueError("Output must be separate from source")
    doc=read_json(source/"metadata"/"campaign.json")
    if not str(doc.get("schema","")).startswith("kpx-csa-"):raise ValueError("Not a CSA campaign")
    cfg0=doc["config"]
    # Re-analysis uses saved pulse metadata, not a recalculated charge.
    # Older campaigns did not save the threshold array; use identical supplied project LUT.
    cfg=replace(Settings.from_user(),voltage_model=cfg0["voltage_model"],
                scurve_amplitudes_mv=tuple(cfg0["scurve_amplitudes_mv"]),exposure_s=cfg0["exposure_s"],
                comparators=tuple(cfg0["comparators"]),single_comparator=cfg0["single_comparator"])
    cmp=cfg.comparators[0]
    saved=doc.get("threshold_voltage_mv",{}).get(cmp)
    if saved is not None:
        lut=np.asarray([np.nan if v is None else v for v in saved],float);lut_source="saved_campaign_array"
    else:
        prepared=prepare(cfg,Limits());lut=prepared["voltage"][cmp];lut_source="release_calibration_LUT_not_recorded_in_V10"
        for a,b in zip(doc["pulses"],prepared["pulses"]):
            if (a["DAC_TST_REF1"],a["DAC_TST_REF2"])!=(b["DAC_TST_REF1"],b["DAC_TST_REF2"]) or not math.isclose(a["voltage_step_v"],b["voltage_step_v"],abs_tol=1e-8):
                raise ValueError("Reanalysis REF calibration does not match historical source")
    destination.mkdir(parents=True,exist_ok=False)
    doc.update(reanalysis_source=str(source),reanalysis_version="v10.1",analysis_status="running",analysis_lut_source=lut_source,
               analysis_utc=utc(),reanalysis_only=True,derived_database="analysis/recomputed.sqlite",raw_source_unchanged=True)
    doc["threshold_voltage_mv"]={cmp:[float(v) if np.isfinite(v) else None for v in lut]}
    write_json(destination/"metadata"/"campaign.json",doc)
    diag=[];comp=[]
    with Store(source/"raw"/"campaign.sqlite",read_only=True) as db, Store(destination/"analysis"/"recomputed.sqlite") as result:
        scans=dict(db.scan_docs())
        for stage in doc["plan"]:
            base=stage["id"];noiseitem=db.get(base+"/result/noise")
            if noiseitem is None:continue
            noise=noiseitem[1];result.put(base+"/result/noise",noiseitem[0],**noise)
            for a,pulse in enumerate(doc["pulses"]):
                name=base+f"/q{a}"
                if not db.get("scurve_state/"+name) or name+"/sig" not in scans:continue
                info,details=refit(db,scans,name,lut,noise)
                md,prior=db.get(base+f"/result/q{a}")
                new=derive_metrics(info,noise,md["applied_mv"])
                new["signal_pair_before_bg"]=info["signal_pair_before_bg"]
                new["profile_complete"]=info["profile_complete"]
                result.put(base+f"/result/q{a}",dict(md,analysis_version="v10.1"),**new)
                result.put("scurve_state/"+name,dict(analysis_version="v10.1",source="recorded_frames"),**info)
                for d in details:
                    col,row=doc["active_pixels"][d.pop("index")]
                    diag.append(dict(condition=base,GAIN=stage["gain"],requested_mv=md["requested_mv"],column=col,row=row,**d))
                old=prior["valid_both"];ok=new["valid_both"]
                comp.append(dict(condition=base,GAIN=stage["gain"],requested_mv=md["requested_mv"],
                   old_strict=int(old.sum()),new_strict=int(ok.sum()),gained=int((ok&~old).sum()),lost=int((old&~ok).sum()),
                   signal_pair_before_bg=int(info["signal_pair_before_bg"].sum()),
                   full_profile=int(info["profile_complete"].sum())))
                if progress:progress(comp[-1])
        _write_csv(destination/"analysis"/"edge_diagnostics.csv",diag)
        _write_csv(destination/"analysis"/"reanalysis_comparison.csv",comp)
        export_results(destination,result,doc)
        result.flush()
    doc["analysis_status"]="complete";write_json(destination/"metadata"/"campaign.json",doc)
    import zipfile
    tmp=destination/"analysis_recomputed.tmp.zip";target=destination/"analysis_recomputed.zip"
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for directory in ("metadata","analysis"):
            for f in (destination/directory).rglob("*"):
                if f.is_file() and f.suffix not in (".sqlite",".tmp"):
                    z.write(f,f.relative_to(destination).as_posix())
    with zipfile.ZipFile(tmp) as z:
        if z.testzip() is not None:raise RuntimeError("Reanalysis archive integrity failed")
    tmp.replace(target)
    return destination

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path);parser.add_argument("destination",type=Path)
    a=parser.parse_args();run(a.source,a.destination,lambda d:print(d,flush=True))
