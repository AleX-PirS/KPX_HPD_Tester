"""Short on-bench CFG/mapping experiment, not an administrative qualification.

All coordinates in this module are (row, column). The unowned half is copied
from the adopted image. The analog profile is the existing v05 CD preset.
"""
from dataclasses import asdict, replace
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile, ZIP_DEFLATED
import json
import time

import numpy as np

from calibration_campaign.settings import Limits, SPECS, prepare
from calibration_campaign.storage import fresh_id, write_json, utc
from mgpd_direct.matrix import COUNTERS, WINDOWS, pack_config, WIN205_CFG_TRAILER, update_mifi, index
from mgpd_direct.sequence_plan import BIAS, kipix_target
from mgpd_direct.protocol import SafetyError
from .check import get_settings
from .session import FULL_COMPAT
from . import VERSION

OWNED=tuple((r,c) for r in range(32) for c in range(16,32))
OWNED_MASK=np.zeros((32,32),dtype=bool)
OWNED_MASK[:,16:]=True


def image_for(snapshot, enabled, *, gain=4, num=16):
    enabled=frozenset(enabled)
    if not enabled<=set(OWNED):
        raise ValueError("CFG test may only alter MIFI pixels")
    updates={p:update_mifi(snapshot.words[index(*p)], GAIN=gain, SHT=2,
                          MASK=int(p in enabled),SH_EN=0,TST_EN=0,BUF_NEN=1,
                          CMPA_TR=num,CMPB_TR=num,CMPC_TR=num,CMPD_TR=num)
             for p in OWNED}
    image=snapshot.update_owned(updates)
    assert image.preserves_other_half(snapshot)
    return image


def frame_arrays(frame):
    raw=np.asarray(frame.words,dtype=np.uint16).reshape((3,32,32))
    counts=np.full((3,32,32),-1,dtype=np.int32)
    saturated=np.zeros(counts.shape,dtype=bool)
    for i,channel in enumerate(COUNTERS):
        for r in range(32):
            for c in range(32):
                value,sat=frame.count(channel,r,c)
                if value is not None:
                    counts[i,r,c]=value
                saturated[i,r,c]=sat
    return raw,counts,saturated


def select_patterns(pilot):
    """Use actual responders; add predefined asymmetric coordinates only if
    needed, and keep the distinction explicit in the report."""
    score=np.maximum(np.asarray(pilot),0).copy()
    score[:,:16]=0
    responding=[p for p in OWNED if score[p]>0]
    ranked=sorted(responding,key=lambda p:(-int(score[p]),p))
    pivot=ranked[0] if ranked else (13,19)
    row=max(range(32),key=lambda r:(int(np.count_nonzero(score[r])), -abs(r-pivot[0])))
    col=max(range(16,32),key=lambda c:(int(np.count_nonzero(score[:,c])), -abs(c-pivot[1])))
    anchors=((3,18),(8,24),(19,17),(25,29),(30,21))
    candidates=ranked.copy()
    asym=[]
    for r,c in anchors:
        if candidates:
            point=min(candidates,key=lambda p:((p[0]-r)**2+(p[1]-c)**2,-int(score[p]),p))
            candidates.remove(point)
        else:
            point=(r,c)
        if point not in asym:
            asym.append(point)
    if not asym:
        asym=list(anchors)
    owned=set(OWNED)
    return [
        ("T1_single",{pivot}),
        ("T2_masked",set()),
        ("T3_all",owned),
        ("T4_row",{(row,c) for c in range(16,32)}),
        ("T5_column",{(r,col) for r in range(32)}),
        ("T6_asymmetric",set(asym)),
        ("T7_inverse",owned-set(asym)),
        ("T8_repeat",{pivot}),
    ]


def _shift(mask,dr,dc):
    out=np.zeros_like(mask)
    rs=slice(max(0,-dr),min(32,32-dr)); rd=slice(max(0,dr),min(32,32+dr))
    cs=slice(max(0,-dc),min(32,32-dc)); cd=slice(max(0,dc),min(32,32+dc))
    out[rd,cd]=mask[rs,cs]
    return out


def spatial_metrics(records):
    """Score only observed reference-responsive pixels; never assume that
    every unmasked pixel must have a nonzero response at a single GLOBAL."""
    if "T3_all" not in records:
        return dict(status="inconclusive",reason="missing unmasked reference")
    ref=np.any(records["T3_all"][1][:,0]>0,axis=0)&OWNED_MASK
    variants={"identity":lambda x:x,"row_reverse":lambda x:x[::-1],
              "owned_column_reverse":lambda x:np.concatenate((x[:,:16],x[:,16:][:,::-1]),axis=1),
              "full_column_reverse":lambda x:x[:,::-1],"transpose":lambda x:x.T,
              "row_plus1":lambda x:_shift(x,1,0),"row_minus1":lambda x:_shift(x,-1,0),
              "column_plus1":lambda x:_shift(x,0,1),"column_minus1":lambda x:_shift(x,0,-1)}
    scores={name:{"unexpected":0,"missing_reference":0,"hit":0} for name in variants}
    reports={}
    for label,(mask,counts) in records.items():
        positive=np.any(counts[:,0]>0,axis=0)&OWNED_MASK
        valid=np.all(counts[:,0]>=0,axis=0)&OWNED_MASK
        unexpected=positive&~mask
        missing=ref&mask&~positive&valid
        reports[label]=dict(expected_pixels=int(mask.sum()),positive=int(positive.sum()),
            expected_positive=int((positive&mask).sum()),unexpected_positive=int(unexpected.sum()),
            reference_eligible=int((ref&mask).sum()),missing_reference=int(missing.sum()),
            invalid_samples=int((counts[:,:, :,16:]<0).sum()),
            unexpected_coordinates=np.argwhere(unexpected).tolist(),
            missing_coordinates=np.argwhere(missing).tolist())
        if label in ("T2_masked","T3_all"):
            continue
        for name,transform in variants.items():
            alternative=transform(mask)&OWNED_MASK
            scores[name]["unexpected"]+=int((positive&~alternative).sum())
            scores[name]["missing_reference"]+=int((ref&alternative&~positive&valid).sum())
            scores[name]["hit"]+=int((positive&alternative).sum())
    informative=bool(ref.any() and all(name in reports for name in ("T1_single","T4_row","T5_column","T6_asymmetric","T8_repeat"))
                     and all(reports[name]["expected_positive"]>0 for name in ("T1_single","T4_row","T5_column","T6_asymmetric","T8_repeat")))
    unexpected=sum(x["unexpected_positive"] for x in reports.values())
    complete=len(records)==8
    invalid=sum(x["invalid_samples"] for x in reports.values())
    loss=lambda x:(x["unexpected"],x["missing_reference"],-x["hit"])
    best=min(loss(x) for x in scores.values())
    best_orientations=[name for name,x in scores.items() if loss(x)==best]
    status=("mismatch_candidate" if unexpected else "functional_match" if complete and informative
            and not invalid and best_orientations==["identity"] else "inconclusive")
    return dict(status=status,reference_responders=int(ref.sum()),tests=reports,orientation_scores=scores,
                complete=complete,informative=informative,best_orientations=best_orientations,
                invalid_samples=invalid,bitwise_cfg_readback=False,
                note="Spatial functional evidence only; not a proof of bitwise CFG or server memory safety.")


def _save_map_png(path,mask,counts,reference=None):
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    f=Figure(figsize=(11,8),layout="constrained")
    FigureCanvasAgg(f)
    ax=f.subplots(2,3).ravel()
    extent=(15.5,31.5,-.5,31.5)
    def panel(a,data,title,**opts):
        a.imshow(data[:,16:],origin="lower",extent=extent,interpolation="nearest",**opts)
        a.set_title(title);a.set_xlabel("Column");a.set_ylabel("Row")
    panel(ax[0],mask,"Expected enable mask",vmin=0,vmax=1,cmap="gray_r")
    for i,name in enumerate(("CD","BC","AB")):
        v=np.max(counts[:,i],axis=0)
        panel(ax[i+1],np.ma.masked_where(v<0,np.log1p(np.maximum(v,0))),name+" (log1p max)")
    pos=np.any(counts[:,0]>0,axis=0)
    panel(ax[4],pos&~mask,"CD unexpected response",vmin=0,vmax=1,cmap="Reds")
    if reference is None:
        panel(ax[5],pos&mask,"CD expected response",vmin=0,vmax=1,cmap="Greens")
    else:
        panel(ax[5],reference&mask&~pos,"CD missing reference response",vmin=0,vmax=1,cmap="Oranges")
    f.savefig(path,dpi=130)


def run_spatial(owner,settings,controls,options=FULL_COMPAT,notify=None):
    """Call from a worker on a connected owner. All actual I/O remains on
    the one owning thread. Recover stock on a successful or stopped test."""
    if owner.working is None:
        raise ValueError("Выберите рабочий CFG")
    cfg=get_settings(settings,shutter_us=controls.shutter_us)
    limits=Limits()
    prep=prepare(cfg,limits)
    upper=prep["upper"]["CMP_D"]
    spec=SPECS["CMP_D"]
    owner.apply(controls,options)
    with owner._manual():
        def work(engine):
            path=owner._out/"cfg_coordinates"
            path.mkdir(exist_ok=False)
            started=time.perf_counter()
            report=dict(version=VERSION,state="running",scope="functional_cfg_coordinate_check",coordinates="row,col; zero-based",
                        controls=asdict(controls),options=asdict(options),upper=int(upper),channel="CD",bias_lsb=300,
                        gain=4,num=16,base_matrix=engine.snapshot.digest,tests=[],pilot=[],server_memory_fix_verified=False)
            write_json(path/"spatial_report.json",report)
            write_json(path/"adopted_matrix.json",engine.snapshot.document())
            def save():
                report["elapsed_s"]=time.perf_counter()-started
                write_json(path/"spatial_report.json",report)
            def stopped():
                return owner.stop is not None and owner.stop.is_set()
            def inform(text):
                if notify: notify(text)
            def apply_image(name,enabled):
                image=image_for(engine.snapshot,enabled)
                mask=np.zeros((32,32),dtype=bool)
                for p in enabled: mask[p]=True
                payload=pack_config(image.words)+WIN205_CFG_TRAILER
                (path/f"{name}.payload").write_bytes(payload)
                write_json(path/f"{name}_matrix.json",dict(image.document(),mask=mask.astype(int).tolist(),payload_sha256=sha256(payload).hexdigest()))
                engine._set_frequency(engine.plan.clocks.configure)
                engine.staged=image
                engine.commit()
                return mask,image
            def shot(label):
                engine.point=label
                duration=cfg.noise_exposure_us if getattr(engine,"production_profile",False) and label.startswith("pilot_") else controls.shutter_us
                frame=engine.acquire(stimulus=False,duration_us=duration)
                owner._completed_frames+=1
                return frame,frame_arrays(frame)
            def threshold(code):
                current=engine.expected_kipix
                engine.apply_kipix(expected=current,target=kipix_target(current,{spec.threshold_dac:int(code)}))
                engine.clock.sleep(cfg.threshold_settling_s)
            try:
                engine.set_scientific_vb5()
                current=engine.expected_kipix
                engine.apply_kipix(expected=current,target=kipix_target(current,{BIAS:300,**spec.fixed_threshold_codes(upper)}))
                engine.clock.sleep(limits.mode_settle_s)
                apply_image("pilot_all",set(OWNED))
                best=None
                # Bounded coarse scan, then a short local refinement around the
                # strongest actual observed response. No guessed threshold.
                candidates=list(range(400,751,16))+[750]
                done=set()
                for phase in range(2):
                    for g in candidates:
                        if stopped(): break
                        if g in done: continue
                        done.add(g)
                        inform(f"CFG: пилот GLOBAL={g}")
                        threshold(g)
                        frame,(_,counts,saturated)=shot(f"pilot_{g}")
                        cd=counts[0].copy()
                        cd[:,:16]=0
                        positive=int((cd>0).sum())
                        nonsat=int(((cd>0)&~saturated[0]).sum())
                        key=(nonsat,positive,int(np.maximum(cd,0).sum()))
                        report["pilot"].append(dict(code=g,positive=positive,nonsaturated=nonsat,
                            total=key[2],frame=frame.metadata["attempt_id"]))
                        save()
                        if best is None or key>best[0]: best=(key,g,cd)
                    if stopped() or best is None: break
                    candidates=list(range(max(400,best[1]-12),min(750,best[1]+12)+1,3))
                records={}
                if best is None or not best[0][1] or stopped():
                    report.update(state="stopped" if stopped() else "inconclusive",reason="No informative pilot response" if not stopped() else "Operator stop")
                else:
                    report["global_code"]=best[1]
                    threshold(best[1])
                    for label,enabled in select_patterns(best[2]):
                        if stopped(): break
                        inform(f"CFG: {label}, {len(enabled)} активных пикселей")
                        mask,image=apply_image(label,enabled)
                        arrays=[]; ids=[]
                        for repeat in range(3):
                            if stopped(): break
                            inform(f"CFG: {label}, кадр {repeat+1}/3")
                            frame,data=shot(f"{label}_{repeat+1}")
                            ids.append(frame.metadata["attempt_id"])
                            arrays.append(data)
                            # Checkpoint every completed exposure.
                            raw=np.stack([a[0] for a in arrays]); counts=np.stack([a[1] for a in arrays]); saturated=np.stack([a[2] for a in arrays])
                            np.savez_compressed(path/f"{label}_maps.npz",mask=mask,raw=raw,count=counts,saturated=saturated)
                        if arrays:
                            records[label]=(mask,counts)
                            _save_map_png(path/f"{label}_map.png",mask,counts)
                        report["tests"].append(dict(name=label,enabled=len(enabled),image_sha256=image.digest,frames=ids))
                        save()
                    if "T3_all" in records:
                        reference=np.any(records["T3_all"][1][:,0]>0,axis=0)
                        for label,(mask,counts) in records.items():
                            _save_map_png(path/f"{label}_map.png",mask,counts,reference)
                    report["analysis"]=spatial_metrics(records)
                    report["state"]="stopped" if stopped() else "complete"
                inform("CFG: восстановление рабочего профиля")
                owner._finish_stock(engine)
                owner._config=None
                report["restored"]=True
                save()
                return report
            except BaseException as error:
                report.update(state="failed",error=str(error),restored=False)
                save()
                raise
        return owner._call(work)


def archive_session(folder):
    folder=Path(folder)
    result=folder.parent/(folder.name+f"-{VERSION}-cfg.zip")
    with ZipFile(result,"w",compression=ZIP_DEFLATED,compresslevel=5) as z:
        for p in sorted(folder.rglob("*")):
            if p.is_file(): z.write(p,p.relative_to(folder).as_posix())
    return result
