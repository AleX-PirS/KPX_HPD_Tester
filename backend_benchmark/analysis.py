"""Reproducible, offline reduction of blocks, profiles, and paired observations."""

from collections import Counter, defaultdict
from datetime import datetime
import math
from pathlib import Path
import warnings

import numpy as np

from calibration_campaign.backend import SATURATED, VALID
from calibration_campaign.scans import Profile, noise_features
from calibration_campaign.scurve_estimation import observations, transition
from calibration_campaign.storage import Store, read_json, sha256


def nullable(value):
    if isinstance(value,dict):
        return {str(k):nullable(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):
        return [nullable(v) for v in value]
    if isinstance(value,(float,np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value,np.integer):
        return int(value)
    return value


def median(y,axis=None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore",RuntimeWarning)
        return np.nanmedian(y,axis=axis)


def samples_sum(y,axis):
    return np.where(np.isfinite(y).any(axis=axis),np.nansum(y,axis=axis),np.nan)


def analyze_block(study,block):
    path=study.folder(block)
    status=study.status(block)
    points=study.points(block)
    active=tuple(map(tuple,study.common["pixels"]))
    injection=tuple(map(tuple,study.common["injection"]))
    pos={p:i for i,p in enumerate(active)}
    issues=Counter()
    records=[]
    database=path/"raw/campaign.sqlite"
    if database.is_file():
        if status.get("raw_sha256") and sha256(database)!=status["raw_sha256"]:
            issues["raw_checksum_mismatch"]+=1
        with Store(database,read_only=True,frozen=True) as db:
            scans=dict(db.scan_docs())
            for p in points:
                frame=db.frame(p["id"],p["code"],0)
                if frame is None:
                    issues["missing_frame"]+=1
                    continue
                stored=scans[p["id"]]
                expected=injection if p["injection"] else active
                coordinates=tuple(map(tuple,stored["physical_pixels"]))
                if (coordinates!=expected or any(p[key]!=stored.get(key) for key in
                        ("bias","map","code","signal","injection","repeat","test","arm"))
                        or stored["trim"]!=study.plan["maps"][p["map"]]
                        or stored["upper"]!=study.common["upper"]):
                    issues["plan_or_pixel_mapping_mismatch"]+=1
                    continue
                detail=frame.details
                issues.update(detail.get("technical",[]))
                issues["saturated_pixels"]+=int(detail.get("saturated",0))
                row=np.full(len(active),np.nan)
                sat=np.zeros(len(active),bool)
                slots=[pos[pix] for pix in expected]
                row[slots]=frame.mean_input()
                sat[slots]=(frame.flags&SATURATED)!=0
                records.append(dict(p,values=row,sat=sat,seconds=detail.get("benchmark_cycle_s",np.nan),
                                    valid=float(np.count_nonzero(frame.flags&VALID)),
                                    parts=detail.get("benchmark_parts_s",{}),
                                    configured=any(detail.get(key,0) for key in ("mode_initialization",
                                        "trim_map_commit","injection_map_commit","threshold_write","ref_write_pair"))))
            for name,count in db.db.execute(
                    "SELECT status,COUNT(*) FROM attempts WHERE status!='complete' GROUP BY status"):
                issues[f"attempt_{name}"]+=count
    else:
        issues["missing_frame"]=len(points)
    sessions=sorted((path/"sessions").glob("*.timing.json"))
    timings=[dict(row,session=p.name.split(".timing.json")[0]) for p in sessions for row in read_json(p,[])]
    sources=[read_json(p,{}) for p in sorted((path/"sessions").glob("*.json"))
             if not p.name.endswith(".timing.json")]
    return dict(block=block,status=status.get("state","pending"),profile=status.get("hardware"),
                records=records,issues=dict(+issues),timings=timings,
                wall_s=sum(float(p.get("wall_s",0)) for p in sources),
                started=min((str(p["utc"]) for p in sources if p.get("utc")),default=""),
                finished=max((str(p["finished"]) for p in sources if p.get("finished")),default=""))


def profile(records,voltage,n):
    series=defaultdict(list)
    for row in records:
        series[row["code"]].append(row)
    if not series:
        return Profile(np.array([],int),np.array([]),np.empty((0,1,n)),np.empty((0,1,n),bool))
    codes=np.array(sorted(series))
    repeats=max(len(rows) for rows in series.values())
    x=np.full((len(codes),repeats,n),np.nan)
    saturated=np.zeros(x.shape,bool)
    for i,code in enumerate(codes):
        for j,row in enumerate(series[code]):
            x[i,j]=row["values"]
            saturated[i,j]=row["sat"]
    return Profile(codes,voltage[codes],x,saturated)


def combined(blocks,test, *, arm=None, bias=None, trim=None):
    return [r for b in blocks for r in b["records"] if r["test"]==test and
            (arm is None or r["arm"]==arm) and (bias is None or r["bias"]==bias)
            and (trim is None or r["map"]==trim)]


def noise(blocks,voltage,n,trim="16"):
    p=profile(combined(blocks,"T02" if trim=="16" else "T03",trim=trim),voltage,n)
    mean,_,_=p.aggregate()
    data={name:np.full(n,np.nan) for name in ("center","width","center_code","peak_code","peak","integral",
                                               "amplitude","status","uncertainty")}
    if len(p.codes):
        fit=noise_features(p)
        data.update(fit)
        support=np.isfinite(mean).any(axis=0)
        supported=np.flatnonzero(np.isfinite(p.voltage))
        data["center_code"]=np.array([
            float(p.codes[supported[np.argmin(abs(p.voltage[supported]-v))]])
            if np.isfinite(v) and len(supported) else np.nan for v in fit["center"]])
        data["peak_code"][support]=p.codes[np.argmax(np.where(np.isfinite(mean),mean,-np.inf),axis=0)[support]]
        data["peak"][support]=np.max(np.where(np.isfinite(mean),mean,-np.inf),axis=0)[support]
        ordered=np.argsort(p.voltage)
        x,y=p.voltage[ordered],mean[ordered]
        usable=np.isfinite(x[1:,None])&np.isfinite(x[:-1,None])&np.isfinite(y[1:])&np.isfinite(y[:-1])
        area=np.where(usable,.5*(y[1:]+y[:-1])*np.diff(x)[:,None],np.nan)
        data["integral"]=samples_sum(area,axis=0)
    return p,data


def signal(blocks,voltage,n,center,width,plateau_code):
    p=profile(combined(blocks,"T05",arm="signal"),voltage,n)
    bg=profile(combined(blocks,"T05",arm="background"),voltage,n)
    ans={key:np.full(n,np.nan) for key in ("left","right","left_width","right_width","plateau","background")}
    match=np.flatnonzero(p.codes==plateau_code)
    known=[row["values"] for row in combined(blocks,"T01",arm="signal")
           if row["code"]==plateau_code and row["bias"]==300 and row["map"]=="16"]
    if len(match):
        known.extend(p.counts[match[0]])
    if known:
        ans["plateau"]=median(known,axis=0)
    bmean,_,_=bg.aggregate()
    anchor=np.flatnonzero(bg.codes==plateau_code)
    if len(anchor):
        ans["background"]=bmean[anchor[0]]
    if not len(p.codes):
        return p,bg,ans
    y,paid,unstable=observations(p.counts,p.saturated)
    # The v05 estimator sorts in physical voltage and verifies measured brackets.
    order=np.argsort(p.codes)[::-1]
    code_axis=p.codes[order]
    for j in range(n):
        pos=np.isfinite(y[:,j]) & (paid[:,j]>=2)
        if pos.sum()<10 or p.saturated[:, :, j].any() or not np.isfinite(center[j]):
            continue
        for sign,key in ((-1,"left"),(1,"right")):
            fit=transition(code_axis,p.voltage[order],y[order,j],paid[order,j],unstable[order,j],
                           center[j],width[j],sign)
            if not fit.get("levels_reliable"):
                continue
            v=fit["v50_mv"]
            valid_bg=np.isfinite(bg.voltage)&np.isfinite(bmean[:,j])
            if not valid_bg.any():
                continue
            indices=np.flatnonzero(valid_bg)
            nearest=indices[np.argmin(abs(bg.voltage[indices]-v))]
            background=bmean[nearest,j]
            # Require a nearby observed background for strict transition reporting.
            if (abs(bg.voltage[nearest]-v) <= 5. and
                    background <= max(2.,.01*fit["plateau"])):
                ans[key][j]=v
                ans[key+"_width"][j]=fit["width_mv"]
    return p,bg,ans


def paired(a,b,pixels, *, coverage_base=None):
    delta=np.asarray(b)-np.asarray(a)
    good=np.isfinite(delta)
    base=len(delta) if coverage_base is None else coverage_base
    if not good.any():
        return dict(n=0,coverage=0,ci=None,q95_abs=None),delta
    d=delta[good]
    q=np.quantile(abs(d),[.5,.9,.95,.99])
    groups=defaultdict(list)
    for (column,row),value in zip(pixels,delta):
        if np.isfinite(value):
            groups[(column//8,row//8)].append(float(value))
    ci=None
    if len(groups)>=4:
        # Resample spatial blocks jointly. Report temporal differences separately.
        spatial=[np.asarray(groups[key]) for key in sorted(groups)]
        rng=np.random.default_rng(20261214)
        vals=[np.concatenate([spatial[i] for i in rng.integers(len(spatial),size=len(spatial))])
              for _ in range(400)]
        ci=np.quantile([np.median(x) for x in vals],[.025,.975]).tolist()
        ci_q95=np.quantile([np.quantile(abs(x),.95) for x in vals],[.025,.975]).tolist()
    else:
        ci_q95=None
    result=dict(n=len(d),coverage=min(1.,len(d)/max(1,base)),mean=float(np.mean(d)),median=float(np.median(d)),
                sd=float(np.std(d,ddof=1)) if len(d)>1 else None,rms=float(np.sqrt(np.mean(d*d))),
                mae=float(np.mean(abs(d))),rmse=float(np.sqrt(np.mean(d*d))),
                q50_abs=float(q[0]),q90_abs=float(q[1]),q95_abs=float(q[2]),q99_abs=float(q[3]),
                ci=ci,ci_q95=ci_q95,spatial_blocks=len(groups),fraction_abs={str(v):float(np.mean(abs(d)<v))
                                                              for v in (.5,1,2,5)})
    return result,delta


def elapsed_summary(blocks):
    frames=[r for b in blocks for r in b["records"] if np.isfinite(r["seconds"])]
    x=np.array([r["seconds"] for r in frames])
    total=float(x.sum())
    wall=sum(b["wall_s"] for b in blocks)
    moments={}
    if len(x):
        q=np.quantile(x,[.5,.95,.99])
        moments=dict(mean_s=float(x.mean()),p50_s=float(q[0]),p95_s=float(q[1]),p99_s=float(q[2]),
                     min_s=float(x.min()),max_s=float(x.max()))
    parts=defaultdict(float)
    for r in frames:
        for name,value in r["parts"].items():
            parts[name]+=value
    rows=[r for b in blocks for r in b["timings"]]
    wire=[r for r in rows if r["operation"].startswith(("wire:","upo:"))]
    observed_bytes=sum(r["tx_bytes"]+r["rx_bytes"] for r in wire)
    init=sum(r["sum_s"] for r in rows if r["phase"]=="setup" and
             r["operation"]=="connection_profile_preparation")
    valid=sum(r["valid"] for r in frames)
    retained=total-len(frames)*.010
    steady=[r["seconds"] for r in frames if r["test"]=="T01" and not r["configured"]]
    return dict(n=len(x),cycle_s=total,elapsed_s=wall,valid_pixels=valid,frames_per_second=len(x)/total if total else None,
                pixels_per_second=valid/total if total else None,
                wire_bytes_per_second=observed_bytes/wall if wall else None, wire_bytes=observed_bytes,
                exposure_fraction=len(frames)*.010/total if total else None,
                other_nominal_fraction=retained/total if total else None,
                commands=sum(r["n"] for r in wire),setup_s=init,parts=dict(parts),
                unchanged_config_frames=len(steady),steady_state_p50_s=float(np.median(steady)) if steady else None,
                **moments)


def classification(metrics, legacy, checks, criteria, *, quick=False):
    """Equivalence is positive evidence inside a fixed engineering interval."""
    if any(checks):
        return "FAIL","technical_violation"
    if not criteria["accepted"]:
        return "INCONCLUSIVE","engineering_margins_not_accepted_before_ACQUISITION"
    wait=[]
    anchors = (("center",criteria["center_mv"]),("width",criteria["width_mv"]),
               ("plateau_relative",criteria["plateau_relative"]))
    signals = (
                     ("left",criteria["transition_mv"]),("right",criteria["transition_mv"]),
                     ("left_width",criteria["width_mv"]),("right_width",criteria["width_mv"]))
    for name,tol in (*anchors, *(() if quick else signals)):
        row=metrics[name]
        ref=legacy[name]
        if (row["coverage"]<criteria["coverage"] or ref["coverage"]<criteria["coverage"]
                or row["ci"] is None or ref["q95_abs"] is None):
            wait.append(f"insufficient_support_{name}")
            continue
        if ref["q95_abs"]>tol:
            wait.append(f"legacy_repeatability_{name}")
            continue
        lo,hi=row["ci"]
        if lo>tol or hi< -tol or (row.get("ci_q95") and row["ci_q95"][0]>tol):
            return "FAIL",f"systematic_difference_{name}"
        if row["q95_abs"]>tol or lo< -tol or hi>tol:
            wait.append(f"equivalence_not_established_{name}")
    if wait:
        return "INCONCLUSIVE",", ".join(wait)
    return "PASS","all_predeclared_metrics_inside_limits"


def reduced(study):
    voltage=study.voltage()
    pixels=study.common["pixels"]
    n=len(pixels)
    blocks=[analyze_block(study,b) for b in study.plan["blocks"]]
    variants=defaultdict(list)
    opt=[]
    for b in blocks:
        if "feature" in b["block"]:
            opt.append(b)
        else:
            variants[b["block"]["backend"]].append(b)
    result={}
    repeats={}
    display={}
    for backend,group in variants.items():
        p,main=noise(group,voltage,n)
        t0=noise(group,voltage,n,"0")[1]
        t31=noise(group,voltage,n,"31")[1]
        sg,bg,features=signal(group,voltage,n,main["center"],main["width"],study.plan["anchors"]["plateau"])
        by_round=[]
        for arm in group:
            _,fit=noise([arm],voltage,n)
            by_round.append(dict(fit,**signal([arm],voltage,n,fit["center"],fit["width"],
                                             study.plan["anchors"]["plateau"])[2]))
        result[backend]=dict(noise=main,signal=features,num0=t0,num31=t31,performance=elapsed_summary(group))
        repeats[backend]=by_round
        display[backend]=(p,sg,bg)
    return blocks,dict(variants),opt,result,repeats,display
