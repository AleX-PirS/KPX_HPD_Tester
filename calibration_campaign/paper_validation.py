"""One-button publication verification using sealed ALLINCLUSIVE reference data.

No reference acquisition, pilot search, DAC characterization or CSA sweep.
Source is read-only. Independent acquisitions are saved in their own campaign.
"""
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter
import csv
import shutil
import zipfile

import numpy as np
import EO_cfg
from .settings import Limits, prepare, result_root, effective_bad_pixels
from .storage import Store, read_json, write_json, write_progress_json, digest, utc, fresh_id, lock, sha256
from .campaign import _lut_hashes, key
from .analysis import reference_path, extract_profile
from .scans import Scanner, Profile, load_profile, noise_features, FEATURES
from .adaptive_noise import AdaptiveNoiseScanner
from .csa import priority_noise_codes, pulse_mv
from .backend import backend_context
from .pipeline import pipeline
from .strategies import Models, Coordinate, Query
from .frozen.core import empty
from .frozen.heads import Forecast
from .scurve_v05 import ScurveScanner

SCHEMA = "kpx-paper-validation-v105-1"
COMPS = ("CMP_B", "CMP_C", "CMP_D")
ANCHORS = (0, 1, 2, 4, 8, 15, 16, 31)
SEVEN = (0, 1, 2, 4, 8, 16, 31)
AMPS = (20., 40., 80.)
BUDGET = 4
MODEL_ANCHORS = (16,8,24)
SCALES = ("smooth_fit", "code_fit_raw", "code_fit_smooth", "smooth_fit_raw_transform")
X = np.column_stack((np.ones(32), (np.arange(32)[:, None] >> np.arange(5)) % 2))


def source_metadata(path, current):
    path = Path(path)
    d = read_json(path/"metadata"/"campaign.json", {})
    if d.get("mode") != "allinclusive" or d.get("acquisition_status") != "complete":
        raise ValueError("Требуется завершенный ALLINCLUSIVE")
    cfg = d.get("config", {})
    if not set(COMPS) <= set(cfg.get("comparators", ())) or current not in cfg.get("current_codes", ()):
        raise ValueError("В ALLINCLUSIVE должны быть B, C, D и выбранный код тока")
    if not (path/"raw"/"campaign.sqlite").is_file():
        raise ValueError("Нужна исходная SQLite база ALLINCLUSIVE, не только отчет")
    return d


def candidates(root, current):
    root = Path(root)
    base = root if root.name == "campaigns" else root/"campaigns"
    out = []
    for path in base.glob("*"):
        try:
            d = source_metadata(path, current)
            out.append((path, d))
        except (ValueError, OSError, TypeError):
            pass
    return sorted(out, key=lambda x: x[1].get("created", ""), reverse=True)


def inspect_source(path, cfg, limits=None):
    """Validate metadata before requesting a hardware session."""
    limits = limits or Limits()
    path = Path(path).resolve()
    current = cfg.current_codes[0]
    doc = source_metadata(path, current)
    old = doc["config"]
    profile=doc.get("hardware_profile",{})
    if profile.get("dac_code_dl",EO_cfg.DAC_code_DL)!=EO_cfg.DAC_code_DL:
        raise ValueError("DAC_code_DL источника отличается от текущего EO_cfg")
    if float(old.get("exposure_s",cfg.exposure_s))!=cfg.exposure_s:
        raise ValueError("Сигнальная экспозиция отличается от источника")
    for field in ("chip_id", "sample_id", "sensor_material", "sensor_bias_v", "temperature_c"):
        if old.get(field, getattr(cfg, field)) != getattr(cfg, field):
            raise ValueError("Источник и текущий образец различаются: "+field)
    old_coords = tuple(map(tuple, doc["active_pixels"]))
    if not old_coords or len(set(old_coords)) != len(old_coords) or not set(old_coords) <= set(limits.pixels):
        raise ValueError("Недопустимые координаты эталона")
    masks = set(effective_bad_pixels(cfg)) | (set(limits.pixels)-set(old_coords))
    cfg = replace(cfg, masked_pixels=tuple(sorted(masks)))
    prep = prepare(cfg, limits)
    coords = tuple(p for p in limits.pixels if p not in prep["masked"])
    ix = np.array([old_coords.index(p) for p in coords], dtype=int)
    entries = {}
    hashes = _lut_hashes(prep)
    source_fields = dict(EO_cfg.DEFAULT_FIELD_VALUES)
    for name in ("DAC_CMP_A", "DAC_CMP_B", "DAC_CMP_C", "DAC_CMP_D"):
        source_fields.pop(name, None)
    source_fields.update(DAC_CMP_VB5=limits.vb5, DAC_CMP_BIAS_LSB=current, DAC_CMP_BIAS_LSB_TR=limits.bias_tr)
    with Store(path/"raw"/"campaign.sqlite", read_only=True) as db:
        for comp in COMPS:
            slug = key((comp,current))
            row = db.get("reference/"+slug)
            if not row:
                raise ValueError("Нет полного эталона "+slug)
            entry = row[0]; spec = entry["compatibility"]
            if spec.get("eo") != source_fields or spec.get("pixel_gain") != limits.gain or spec.get("pixel_preset")!=prep["document"]["pixel_preset"]:
                raise ValueError("Аналоговая рабочая точка эталона отличается от EO_cfg: "+slug)
            if spec.get("voltage_model") != cfg.voltage_model:
                raise ValueError("Исходный эталон должен быть рассчитан на стандартной шкале local_linear_21")
            if abs(float(spec.get("exposure_s", -1))-cfg.point_exposure_s(None,False)) > 1e-8:
                raise ValueError("Экспозиция шума отличается от эталона "+slug)
            if any(hashes.get(k) != h for k,h in spec.get("lut",{}).items()):
                raise ValueError("LUT порогового ЦАП отличаются от эталона "+slug)
            source_order = tuple(p for p in map(tuple, spec["pixels"]) if p not in set(map(tuple,spec["masked"])))
            if source_order != old_coords or tuple(spec["grid_local"]) != tuple(range(32)):
                raise ValueError("Эталон должен содержать 32 кода NUM и те же координаты "+slug)
            ref = reference_path(path,path.parent.parent,entry)
            if not ref.is_file():
                raise ValueError("Не найдена база полного эталона "+str(ref))
            if ref.with_name(ref.name+"-wal").exists() and ref.with_name(ref.name+"-wal").stat().st_size:
                raise ValueError("Эталон содержит незавершенный WAL "+slug)
            for item in ("target/"+comp,"coordinate/"+slug,"map/"+slug+"/maj_abstain",
                         "map/"+slug+"/count2_balance","signal_map/"+slug+"/initial"):
                if not db.get(item):
                    raise ValueError("В исходном ALLINCLUSIVE нет "+item)
            coord = db.get("coordinate/"+slug)[0]
            if coord.get("status") != "compatible":
                raise ValueError("Нет совместимой координаты модели "+slug)
            sig = db.get(db.get("signal_map/"+slug+"/initial")[0]["ref"])
            if not sig:
                raise ValueError("Нет исходных S-кривых NUM16 "+slug)
            pulses = [round(pulse_mv(p),1) for p in sig[0]["pulses"]]
            # Requested amplitudes must be selected by the original nominal index,
            # since the physical REF-pair step is not exactly nominal.
            nominal = old.get("scurve_amplitudes_mv",[])
            if not set(AMPS) <= set(nominal) or len(nominal)!=len(pulses):
                raise ValueError("Нужны исходные S-кривые 20, 40, 80 мВ "+slug)
            for amp in AMPS:
                p0=sig[0]["pulses"][nominal.index(amp)]
                p1=prep["pulses"][AMPS.index(amp)]
                if abs(pulse_mv(p0)-pulse_mv(p1))>1e-6:
                    raise ValueError("Фактические ступени REF1/REF2 отличаются от источника")
            entries[comp]=(entry,ref)
    return cfg, prep, doc, coords, ix, entries


def nearest(y, target):
    y = np.asarray(y,float)
    e = np.where(np.isfinite(y),abs(y-target),np.inf)
    return np.where(np.isfinite(e).any(axis=-1),e.argmin(axis=-1),-1).astype(int)


def picked(y, codes):
    codes=np.asarray(codes,int)
    return np.where(codes>=0,np.take_along_axis(y,np.maximum(codes,0)[...,None],axis=-1)[...,0],np.nan)


def predict_anchors(y, ids, piecewise=False):
    a=np.asarray(y,float)[...,list(ids)]
    if piecewise:
        out=np.array([np.interp(np.arange(32),ids,r) for r in a.reshape(-1,len(ids))]).reshape(*a.shape[:-1],32)
    else:
        out=a@np.linalg.pinv(X[list(ids)]).T@X.T
    out[~np.isfinite(a).all(-1)]=np.nan
    return out


def convert(code, lut):
    good=np.flatnonzero(np.isfinite(lut))
    return np.interp(code,good,lut[good],left=np.nan,right=np.nan)


def center_scales(profile, smooth, raw):
    f=noise_features(profile)
    # Refit on exactly the measured points in DAC code space, with the same
    # lobe evidence. Do not copy the already fitted mV result.
    p=Profile(profile.codes,np.asarray(profile.codes,float),profile.counts,profile.saturated,
              origin=profile.origin,evidence=profile.evidence)
    code_features=noise_features(p)
    g=code_features["center"]
    valid=np.flatnonzero(np.isfinite(smooth))
    transformed=np.interp(f["center"],smooth[valid],valid,left=np.nan,right=np.nan)
    return dict(smooth_fit=f["center"],code_fit_raw=convert(g,raw),
                code_fit_smooth=convert(g,smooth),
                smooth_fit_raw_transform=convert(transformed,raw),center_code=g,
                width=f["width"],status=f["status"],uncertainty=f["uncertainty"],code_fit_width=code_features["width"])


def joint_codes(tables,target,tol=2.,eta=1.,reserve=0.):
    """Exact minimax on B/C/D, preserve already feasible nearest solution.

    tables shape (scale,3,channel,32). Each selected code must satisfy
    constraints on every requested scale. No inferred success for missing data.
    """
    t=np.asarray(tables,float)
    base=nearest(t[0],target)
    out=base.copy()
    feasible=np.zeros(t.shape[2],bool)
    for p in range(t.shape[2]):
        vals=t[:,:,p,:]-target
        allowed=tol-reserve
        delta=eta-2*reserve
        cand=[np.flatnonzero(np.all(np.isfinite(vals[:,c]) & (abs(vals[:,c])<=allowed+1e-10),axis=0)) for c in range(3)]
        if any(not len(c) for c in cand):
            continue
        b,c,d=base[:,p]
        if all(x>=0 for x in (b,c,d)):
            z=vals[:,np.arange(3),base[:,p]]
            if np.all(abs(z)<=allowed+1e-10) and np.all(abs(np.diff(z,axis=1))<=delta+1e-10):
                feasible[p]=True
                continue
        # For each middle code, independently find closest left/right
        # neighbors in worst-case scale distance. Then minimize max gap.
        u,v,w=[vals[:,j,cand[j]] for j in range(3)]
        L=np.max(abs(u[:,:,None]-v[:,None,:]),axis=0)
        R=np.max(abs(w[:,:,None]-v[:,None,:]),axis=0)
        l=L.argmin(0); r=R.argmin(0); k=np.argmin(np.maximum(L.min(0),R.min(0)))
        if max(L[l[k],k],R[r[k],k])<=delta+1e-10:
            out[:,p]=cand[0][l[k]],cand[1][k],cand[2][r[k]]
            feasible[p]=True
    return out,feasible


def bipolar_codes(y,target,center,edges):
    lo,hi=np.asarray(edges,float)
    h=(hi-lo)/2
    d=(hi+lo)/2-center
    valid=np.isfinite(h)&np.isfinite(d)&(h>0)
    if not valid.any():
        return np.full(len(y),-1),np.full(len(y),-1),np.nan,np.nan
    h0=float(np.median(h[valid])); d0=float(np.median(d[valid]))
    z=y-target
    m=np.min(np.where(np.isfinite(z),abs(z),np.inf),axis=1)
    allowed=np.where(abs(z)<=np.maximum(2.,m)[:,None]+1e-10,z,np.nan)
    n=nearest(allowed,0.)
    k=nearest(allowed+d[:,None]-d0,0.)
    n[~valid]=-1; k[~valid]=-1
    return n,k,h0,d0


def cross_column_priors(data,coords):
    """Use other 12 columns, pooled B/C/D, never held-out column block.
    Matches the empirical adaptation in rev7; source full measurements are
    charged separately and no network weights are retrained.
    """
    group=np.array([(p[0]-16)//4 for p in coords])
    y=np.concatenate([np.where(a["status"]==1,a["smooth_fit"]-m["nominal"],np.nan)
                      for m,a in data.values()])
    bins=np.tile(group,len(COMPS))
    priors={}
    for k in np.unique(group):
        train=y[(bins!=k)&np.isfinite(y).all(1)]
        if len(train)<3:
            raise ValueError("Недостаточно полноценных эталонов за пределами блока столбцов")
        priors[int(k)]=(train.mean(0),np.cov(train.T),len(train))
    return group,priors


def adapted_policy(models,method,mode,nominal,group,priors,anchors,query):
    """Three shared measured anchors, then one unobserved NUM if necessary.

    Article rev7: empirical conditional Gaussian update (0.04 mV²), same
    posterior, statistical distance or frozen neural candidate ranking.
    Hidden reference samples are not visible to the selection function.
    """
    model,ci,context=models.for_current(mode[1])
    n=len(group); idx=np.arange(n)
    state=empty(n,np.full(n,ci),np.zeros(n));post=model.posterior(state,"direct")
    mu=np.stack([priors[int(k)][0] for k in group])
    cv=np.stack([priors[int(k)][1] for k in group])
    paid=np.full((n,BUDGET),-1,dtype=np.int16)
    traces={k:np.full((n,BUDGET),np.nan) for k in FEATURES}
    errors=np.full((n,32),np.inf)
    for i,code in enumerate(MODEL_ANCHORS):
        a=anchors[code];r=np.asarray(a["center"])-nominal
        st=np.asarray(a["status"]);r=np.where(st==1,r,np.nan)
        unc=np.asarray(a["uncertainty"])
        state.y[idx,code]=-r;state.status[idx,code]=st;state.paid[idx,code]=True;state.unc[idx,code]=unc
        post.update(idx,np.full(n,code),-r,st,unc)
        errors[idx,code]=np.where(np.isfinite(r),abs(r),np.inf)
        col=cv[:,code,:].copy();w=col/(col[:,code]+.04)[:,None]
        mu+=np.where(np.isfinite(r),r-mu[:,code],0.)[:,None]*w
        cv-=np.isfinite(r)[:,None,None]*w[:,:,None]*col[:,None,:]
        paid[:,i]=code
        for f in FEATURES:traces[f][:,i]=a[f]
    active=np.flatnonzero(errors.min(1)>2.)
    sd=np.sqrt(np.clip(np.diagonal(cv,axis1=1,axis2=2),.01,np.inf))
    forecast=Forecast(-mu,sd,np.ones_like(mu))
    priority,_=model.priority("direct" if method=="hybrid" else "stat_distance",state,post,2.,1,prior=forecast)
    priorities=np.where(state.paid,-np.inf,priority)
    fallback=~np.isfinite(priorities).any(1)
    priorities[fallback]=np.where(state.paid[fallback],-np.inf,-abs(mu[fallback]))
    selected=priorities.argmax(1)
    if active.size:
        asked=selected[active]
        ans=query(4,active,asked,nominal+mu[active,asked])
        r=np.asarray(ans["center"])-nominal;st=np.asarray(ans["status"])
        errors[active,asked]=np.where((st==1)&np.isfinite(r),abs(r),np.inf)
        paid[active,3]=asked
        for f in FEATURES:traces[f][active,3]=ans[f]
    choice=np.where(np.isfinite(errors).any(1),errors.argmin(1),-1)
    return dict(method=method,budgets=[4],anchors=MODEL_ANCHORS,regularization_mv2=.04,
                training_fold_counts={str(k):v[2] for k,v in priors.items()},current_model_context=context,
                active_after_anchors=int(active.size),training_scope="complete strict reference curves outside queried four-column block",
                reference_training_cost_not_zero=True),dict(paid=paid,choices=choice[None,:],forecast_mv=nominal+mu,
                     candidate_priority=priorities,requested_candidate=selected,**traces)

def _csv(path, rows):
    if not rows:return
    path.parent.mkdir(parents=True,exist_ok=True)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(rows)


def _finite(x):
    return float(x) if np.isfinite(x) else None


def _signature(cfg,doc,coords,entries,contract,target,source_hash,hardware_signature):
    return digest(dict(config={k:v for k,v in asdict(cfg).items() if k not in ("enable_live_gui","generate_plots")},
                       source=doc.get("id"),coords=coords,refs={c:v[0]["sha256"] for c,v in entries.items()},
                       contract=contract,target=target,eo=EO_cfg.DEFAULT_FIELD_VALUES,source_main_sha256=source_hash,hardware_signature=hardware_signature))


def reference_data(source, cfg, prep, ix, entries, db, progress=lambda *_:None):
    """Single CPU pass over already acquired reference rows; no shutter."""
    current=cfg.current_codes[0]
    data={}
    with Store(Path(source)/"raw"/"campaign.sqlite",read_only=True) as src:
        for c,(entry,path) in entries.items():
            slug=key((c,current))
            saved=db.get("source/"+slug)
            if saved:
                data[c]=(saved[0],saved[1]);continue
            if sha256(path)!=entry["sha256"]:
                raise ValueError("Контрольная сумма полного эталона не совпала: "+slug)
            fields={k:np.full((len(ix),32),np.nan) for k in SCALES+("center_code","width","status","uncertainty","code_fit_width")}
            with Store(path,read_only=True,frozen=True) as ref:
                seal=ref.get("seal")
                if not seal or seal[0]["compatibility"]!=entry["compatibility"]:
                    raise ValueError("Неподтвержденный эталон "+slug)
                docs=dict(ref.scan_docs())
                for num in range(32):
                    name=f"full/{num:02d}"
                    if name not in docs:raise ValueError("Нет измерений "+slug+"/"+name)
                    p=load_profile(ref,name,docs[name],prep["voltage"][c])
                    extra=f"anchor/{num:02d}"
                    if extra in docs:p=p.combine(load_profile(ref,extra,docs[extra],prep["voltage"][c]))
                    # Subset before fitting, preserving column correspondence.
                    evidence=p.evidence
                    if evidence is not None:evidence={k:np.asarray(v)[ix] if np.asarray(v).ndim and len(v)==p.counts.shape[2] else v for k,v in evidence.items()}
                    p=Profile(p.codes,p.voltage,p.counts[:,:,ix],p.saturated[:,:,ix],
                              p.origin[:,:,ix] if p.origin is not None else None,evidence=evidence)
                    scales=center_scales(p,prep["voltage"][c],prep["voltage_raw"][c])
                    for k,v in scales.items():fields[k][:,num]=v
                    progress("Эталон "+slug,num+1,32)
            target_doc=src.get("target/"+c)[0]
            nom=target_doc["nominal"]
            nominal_code=target_doc["global_code"]
            co=src.get("coordinate/"+slug)[0]
            maps={}
            for method in ("maj_abstain","count2_balance"):
                md,a=src.get("map/"+slug+"/"+method)
                maps[method]=a["codes"][ix]
            sig=src.get(src.get("signal_map/"+slug+"/initial")[0]["ref"])
            original=read_json(Path(source)/"metadata"/"campaign.json")["config"]["scurve_amplitudes_mv"]
            for amp in AMPS:
                j=original.index(amp); d=sig[1]["results"]
                edge=np.full((2,len(ix)),np.nan)
                reverse={int(p):k for k,p in enumerate(ix)}
                for row in d[(d[:,1]==j)&(d[:,8]==0)]:
                    k=reverse.get(int(row[0]))
                    if k is not None:edge[0 if row[2]<0 else 1,k]=row[3]
                fields[f"edge_{int(amp)}"]=edge
            for method,arr in maps.items():fields["map_"+method]=arr
            for method in ("stat_distance","physics"):
                trace=src.get("trace/"+slug+"/offline/"+method)
                if trace and BUDGET in trace[0]["budgets"]:
                    b=trace[0]["budgets"].index(BUDGET)
                    fields["replay_"+method]=trace[1]["choices"][b,ix]
                    fields["replay_paid_"+method]=trace[1]["paid"][ix,:BUDGET]
            meta=dict(nominal=nom,nominal_code=nominal_code,target_raw=float(prep["voltage_raw"][c][nominal_code]),coordinate=co,ref_sha256=entry["sha256"],reference_physical_frames=entry["n_shots"])
            db.put("source/"+slug,meta,**fields)
            data[c]=(meta,fields)
    return data


def couple_plans(plans):
    """Apply B/C/D maps simultaneously, even for independently selected
    nominal targets. Only explicit common-target methods enter joint-gap scoring.
    """
    groups={}
    for p in plans:
        if not p.get("offline_only") and p.get("joint") is None:
            groups.setdefault(p["label"],{})[p["comparator"]]=p
    for v in groups.values():
        if set(v)==set(COMPS):
            maps={c:v[c]["codes"] for c in COMPS}
            for p in v.values():p["joint"]=maps
    return plans

def prepare_plans(data,target):
    plans=[]
    def add(label,c,arr,guess,nominal,q=None,**meta):
        plans.append(dict(label=label,comparator=c,codes=np.asarray(arr,int),guess=np.asarray(guess,float),
                          nominal=float(nominal),amplitude=q,**meta))
    for c,(m,a) in data.items():
        nom=m["nominal"]; y=a["smooth_fit"]
        for method in ("maj_abstain","count2_balance","full"):
            codes=nearest(y,nom) if method=="full" else a["map_"+method]
            add(method,c,codes,picked(y,codes),nom,origin="saved_count_scan" if method!="full" else "full_reference")
        for scale in SCALES:
            table=a[scale]
            # Hold the common physical nominal (same mV scalar) for cross-scale
            # sensitivity; the actual nominal code conversion is exported too.
            for method,ids,pwl in (("bit7",SEVEN,False),("bit8",ANCHORS,False),("pwl8",ANCHORS,True),("full",None,False)):
                pred=table if ids is None else predict_anchors(table,ids,pwl)
                scale_target=m.get("target_raw",nom) if scale in ("code_fit_raw","smooth_fit_raw_transform") else nom
                codes=nearest(pred,scale_target)
                add(f"reference_{scale}_{method}",c,codes,picked(y,codes),nom,
                    origin="reference_prediction",scale=scale,method=method,selection_target_mv=scale_target,offline_only=True)
        for method in ("stat_distance","physics"):
            code=a.get("replay_"+method)
            if code is not None:add("replay_"+method,c,code,picked(y,code),nom,origin="saved_replay_prefix",offline_only=True)
        for amp in AMPS:
            n,k,h0,d0=bipolar_codes(y,nom,y[:,16],a[f"edge_{int(amp)}"])
            for label,codes in (("N",n),("K",k)):
                add(f"bipolar_{label}_{int(amp)}",c,codes,picked(y,codes),nom,q=amp,
                    origin="initial_bipolar_reference",h0=_finite(h0),d0=_finite(d0),rule=label)
    # Optimize the joint map at a common fixed physical target; three scales
    # are kept separate, robust uses both independent estimates.
    tables={s:np.stack([data[c][1][s] for c in COMPS]) for s in SCALES}
    for label,table in (("nearest_smooth",tables["smooth_fit"][None]),("joint_smooth",tables["smooth_fit"][None]),
                        ("nearest_raw",tables["code_fit_raw"][None]),("joint_raw",tables["code_fit_raw"][None]),
                        ("joint_both",np.stack([tables["smooth_fit"],tables["code_fit_raw"]])),
                        ("joint_both_reserve",np.stack([tables["smooth_fit"],tables["code_fit_raw"]]))):
        for tol in (1.,2.):
            reserve=.15 if label.endswith("reserve") else 0.
            if label.startswith("nearest"):codes=nearest(table[0],target);f=np.zeros(table.shape[2],bool)
            else:codes,f=joint_codes(table,target,tol=tol,eta=1.,reserve=reserve)
            all_maps={c:codes[j] for j,c in enumerate(COMPS)}
            for j,c in enumerate(COMPS):
                add(f"{label}_tol{int(tol)}",c,codes[j],picked(tables["smooth_fit"][j],codes[j]),target,
                    origin="joint_reference",joint=all_maps,tolerance=tol,reserve=reserve,predicted_feasible=int(f.sum()),
                    offline_only=False)
    # Repeat only the primary nearest/joint pair to estimate drift, rather
    # than all profiles. Acquisition order is reversed on the repeat.
    repeats=[dict(p,label="repeat_"+p["label"],replicate=1) for p in plans
             if p["label"] in ("nearest_smooth_tol2","joint_smooth_tol2")]
    plans.extend(sorted(repeats,key=lambda p:(0 if "repeat_joint" in p["label"] else 1,p["comparator"])))
    return couple_plans(plans)


def execute(cfg, backend, source, target=539.7, *, resume_from=None, notify=None, limits=None):
    limits=limits or Limits()
    if not cfg.scurve_fifo_reuse or cfg.scurve_repeat_order!="paired":
        raise ValueError("Для контролируемого FIFO A/B нужны сохранение полных FIFO и paired")
    cfg,prep,doc,coords,ix,entries=inspect_source(source,cfg,limits)
    from .release import verify_release
    contract=verify_release(allow_user_profiles=True)
    sig=_signature(cfg,doc,coords,entries,contract,target,sha256(Path(source)/"raw"/"campaign.sqlite"),getattr(backend,"hardware_signature",None))
    path=Path(resume_from).resolve() if resume_from else result_root(cfg)/"paper_validation"/fresh_id()
    if not resume_from:path.mkdir(parents=True,exist_ok=False)
    with lock(path/"metadata"/"campaign.lock"):
        return _run(cfg,backend,Path(source),target,limits,prep,doc,coords,ix,entries,sig,path,notify,bool(resume_from))


def _run(cfg,backend,source,target,limits,prep,source_doc,coords,ix,entries,sig,path,notify,resume):
    meta=path/"metadata"/"campaign.json"; current=cfg.current_codes[0]
    if resume:
        doc=read_json(meta)
        if doc.get("schema")!=SCHEMA or doc.get("signature")!=sig or (doc.get("analysis_status")=="complete" and (path/"analysis_for_chat.zip").is_file()):
            raise ValueError("Нельзя продолжить: изменился источник, контракт или настройки")
    else:
        doc=dict(schema=SCHEMA,software_version="v10.5",mode="paper_validation",id=path.name,created=utc(),
                 source=str(source.resolve()),source_id=source_doc["id"],signature=sig,config=asdict(cfg),
                 active_pixels=coords,target_mv=target,amplitudes_mv=AMPS,stages={},analysis_status="pending",
                 hardware_profile=getattr(backend,"hardware_profile",{}),
                 reference_note="Existing sealed reference, no new DAC or full NUM scan",
                 neural_protocol="rev7 empirical cross-column prior, frozen direct ranking, 3 shared anchors + at most 1 new query")
    if doc.get("error"):doc.setdefault("previous_interruptions",[]).append(doc.pop("error"))
    doc["acquisition_status"]="running";write_json(meta,doc)
    if notify:notify(path)
    start=perf_counter(); active=["Подготовка"]; total=[0]; scheduled={}
    def stopped():
        event=getattr(getattr(backend,"owner",None),"stop",None)
        if event is not None and event.is_set():
            raise RuntimeError("Остановлено оператором; сохраненные результаты доступны для продолжения")
    def publish(name,mode,code,rep,committed,points,eta,**kw):
        completed=len(doc["stages"])
        # Extrapolate only from measured stage groups, never from frame count
        # of a scientifically different stage. Unknown classes leave ETA blank.
        pending=[(k,v) for k,v in scheduled.items() if k not in doc["stages"]]
        timings={}
        for name,v in doc["stages"].items():
            if v.get("frames",0)>0:
                timings.setdefault(scheduled.get(name,v["group"]),[]).append(v["seconds"])
        est=None
        forecast=dict(timings)
        if "noise_verify" in timings:forecast.setdefault("noise_pte",timings["noise_verify"])
        if "signal_verify" in timings:forecast.setdefault("signal_pte",[3*t for t in timings["signal_verify"]])
        if pending and all(group in forecast for _,group in pending):
            est=float(sum(np.median(forecast[group]) for _,group in pending))
        if not pending and scheduled:est=0.
        write_progress_json(path/"metadata"/"progress.json",dict(phase=name,comparator=mode[0],bias_code=mode[1],
              global_code=int(code),committed=int(committed),total=int(points),eta_s=_finite(eta) if eta is not None else None,
              campaign_eta_s=est,completed_stages=completed,total_stages=total[0],active_stage=active[0],
              physical_frames=db.physical_count(),logical_frames=int(db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]),
              utc=utc()),advisory=True)
    def stage(name,fn):
        active[0]=name
        stopped()
        if name in doc["stages"]:return
        if cfg.min_free_mib and shutil.disk_usage(path).free<cfg.min_free_mib*1024**2:
            raise OSError("Недостаточно места для сохранения новых результатов")
        t=perf_counter();old=db.physical_count();logical=int(db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0])
        fn();db.flush()
        doc["stages"][name]=dict(group=scheduled.get(name,name.split("/")[0]),seconds=perf_counter()-t,frames=db.physical_count()-old,
             logical_frames=int(db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0])-logical)
        write_json(meta,doc)
        publish(name,(COMPS[0],current),0,1,len(doc["stages"]),total[0],None)
    try:
        with Store(path/"raw"/"campaign.sqlite",chain_commit=cfg.sqlite_chain_commit) as db:
            data=reference_data(source,cfg,prep,ix,entries,db,lambda name,i,n:(stopped(),publish(name,(COMPS[0],current),0,1,i,n,None)))
            db.put("lut_axes",dict(pulses=prep["pulses"],lut_hashes=_lut_hashes(prep)),
                   raw=np.stack([prep["voltage_raw"][c] for c in COMPS]),smooth=np.stack([prep["voltage"][c] for c in COMPS]),
                   code=np.arange(1024),comparators=np.array(COMPS))
            plans=prepare_plans(data,target)
            # Reference-derived plans have fixed inputs, do not rescan them.
            # Independently measure only eight anchors and two four-query methods.
            for c in COMPS:
                slug=key((c,current))
                for num in (*ANCHORS,24):scheduled[f"anchors/{slug}/{num:02d}"]="anchors"
                for method in ("stat_distance","hybrid"):scheduled[f"models/{slug}/{method}"]="model"
                for method in ("bit7","bit8","pwl8","stat_distance","hybrid"):scheduled[f"verification/{slug}/direct_{method}"]="noise_verify"
            for p in plans:
                if not p.get("offline_only"):scheduled[f"verification/{key((p['comparator'],current))}/{p['label']}"]="signal_verify" if p.get("amplitude") is not None else "noise_verify"
            scheduled.update({"pte/full":"noise_pte","pte/coarse":"noise_pte","pte/fifo_pair":"signal_pte"})
            total[0]=len(scheduled)
            with pipeline(backend_context(prep,cfg,limits,backend),cfg.enable_pipeline,cfg.compute_workers) as hw:
                sc=Scanner(hw,db,prep,cfg,limits,publish,campaign_id=path.name)
                models=Models()
                group,priors=cross_column_priors(data,coords)
                def scan_noise(name,c,trim,guess,nom,*,joint=None,full=False,coarse=False):
                    saved=db.get("result/"+name)
                    if saved:return saved[1]
                    sc.joint_trims=joint
                    original=sc.settings
                    if full:sc.settings=replace(original,noise_start_policy="coarse" if coarse else "full")
                    try:
                        center=np.where(np.isfinite(guess),guess,nom)
                        codes=None if full else priority_noise_codes(prep,limits,c,center,margin_mv=20.)
                        p=AdaptiveNoiseScanner(sc).acquire(name,(c,current),trim,center=center,prior_halfwidth=23.,expand=True,codes=codes)
                        a=noise_features(p);a.update(center_scales(p,prep["voltage"][c],prep["voltage_raw"][c]))
                        db.put("result/"+name,dict(comparator=c,trim=list(map(int,trim)),joint=joint,nominal=nom),**a)
                        return a
                    finally:
                        sc.settings=original;sc.joint_trims=None
                # Eight physical observations are not repeated for each method.
                for c,(m,a) in data.items():
                    slug=key((c,current));nom=m["nominal"];y=a["smooth_fit"]
                    for num in (*ANCHORS,24):
                        name=f"anchors/{slug}/{num:02d}"
                        stage(name,lambda c=c,num=num,name=name,nom=nom,y=y:scan_noise(name,c,np.full(len(coords),num),y[:,num],nom))
                    paid=np.full_like(y,np.nan)
                    for num in ANCHORS:paid[:,num]=db.get(f"result/anchors/{slug}/{num:02d}")[1]["center"]
                    for method,ids,pwl in (("bit7",SEVEN,False),("bit8",ANCHORS,False),("pwl8",ANCHORS,True)):
                        pred=predict_anchors(paid,ids,pwl);code=nearest(pred,nom)
                        plans.append(dict(label="direct_"+method,comparator=c,codes=code,guess=picked(pred,code),nominal=nom,
                                          amplitude=None,origin="direct_anchor_queries",query_count=len(ids)))
                    co=m["coordinate"]; coord=Coordinate(co["origin_mv"],co["sign"])
                    anchor_data={num:db.get(f"result/anchors/{slug}/{num:02d}")[1] for num in MODEL_ANCHORS}
                    # Article's exact adapted hybrid, not the older physics-residual
                    # network. Both receive precisely the same measured anchors.
                    for method in ("stat_distance","hybrid"):
                        name=f"models/{slug}/{method}"
                        def live(name=name,method=method):
                            if db.get("trajectory/"+name):return
                            sc.joint_trims=None
                            q=Query(sc,(c,current),nom,name,coord)
                            md,a=adapted_policy(models,method,(c,current),nom,group,priors,anchor_data,q)
                            db.put("trajectory/"+name,md,**a)
                        stage(name,live)
                        md,a0=db.get("trajectory/"+name);code=a0["choices"][-1]
                        plans.append(dict(label="direct_"+method,comparator=c,codes=code,guess=picked(y,code),nominal=nom,
                                          amplitude=None,origin="direct_adapted_model_queries",query_count=BUDGET))
                couple_plans(plans)
                # All map selections are now fixed; a hardware map cache only
                # deduplicates identical configurations within this new session.
                total[0]=len(doc["stages"])+len([p for p in plans if not p.get("offline_only")])+3
                # Interleave the experimental pair order across comparators
                # (B/D forward, C reverse) to reduce time-order confounding.
                # Explicit drift replicas remain in reversed map order.
                def order(p):
                    label=p["label"];c=p["comparator"];ci=COMPS.index(c)
                    if label.startswith("bipolar_"):
                        return (2,ci,p["amplitude"],0 if (p["rule"]=="N")!=(ci==1) else 1)
                    if label in ("direct_stat_distance","direct_hybrid"):
                        return (1,ci,0 if (label=="direct_stat_distance")!=(ci==1) else 1)
                    if label.startswith("repeat_"):
                        return (4,0 if "repeat_joint" in label else 1,ci)
                    if p["origin"]=="joint_reference":
                        priority=("nearest_smooth_tol2","joint_smooth_tol2","nearest_smooth_tol1","joint_smooth_tol1",
                                  "nearest_raw_tol2","joint_raw_tol2","nearest_raw_tol1","joint_raw_tol1",
                                  "joint_both_tol2","joint_both_reserve_tol2","joint_both_tol1","joint_both_reserve_tol1")
                        return (3,priority.index(label),ci)
                    return (0,ci,label)
                for p in sorted(plans,key=order):
                    c=p["comparator"];slug=key((c,current)); label=p["label"]
                    codes=p["codes"];trim=np.where(codes>=0,codes,16)
                    joint=p.get("joint")
                    joint={k:np.where(v>=0,v,16).tolist() for k,v in joint.items()} if joint is not None else None
                    map_id=digest(dict(mode=slug,trim=trim.tolist(),joint=joint,replicate=p.get("replicate",0)))[:20]
                    name="verify/"+slug+"/"+map_id
                    p["map_id"]=map_id
                    p["installed"]=trim
                    # Save selections before verification for reproducibility.
                    md={k:v for k,v in p.items() if k not in ("codes","guess","installed","joint")}
                    db.put(f"selection/{slug}/{label}",md,codes=codes,installed=trim,reference_guess=p["guess"],
                           **({"joint_"+k:np.asarray(v) for k,v in joint.items()} if joint is not None else {}))
                    if p.get("offline_only"):continue
                    def verify():
                        if not np.any(codes>=0):return
                        a=scan_noise(name,c,trim,p["guess"],p["nominal"],joint=joint)
                        if p.get("amplitude") is not None and np.isfinite(a["center"]).any():
                            amp=AMPS.index(p["amplitude"]);item=f"signal/{slug}/{map_id}/q{amp}"
                            if not db.get(item):
                                sc.joint_trims=joint
                                prior=db.get("noise_state/"+name)
                                bounds=None
                                if prior:
                                    z=prior[1];bounds=np.column_stack((z["left"],z["right"])).astype(float);bounds[~z["complete"]]=np.nan
                                try:
                                    _,info=ScurveScanner(sc).acquire(item,(c,current),trim,coords,amp,a["center"],p["nominal"],
                                            noise_width=a["width"],noise_amplitude=a["amplitude"],noise_bounds=bounds,noise_source=name)
                                    db.put(item,dict(mode=(c,current),map_id=map_id,amplitude=p["amplitude"],applied_mv=pulse_mv(prep["pulses"][amp])),**info)
                                finally:sc.joint_trims=None
                    stage(f"verification/{slug}/{label}",verify)
                # Controlled PTE comparison: same D map and nominal, actual full
                # and coarse start runs from identical range. Separate invocations.
                c="CMP_D";slug=key((c,current));m,a=data[c];nom=m["nominal"];trim=np.full(len(coords),16);guess=a["smooth_fit"][:,16]
                for policy in ("full","coarse"):
                    name=f"full/pte/{policy}"
                    stage("pte/"+policy,lambda name=name,policy=policy:scan_noise(name,c,trim,guess,nom,full=True,coarse=policy=="coarse"))
                # Two controlled signal runs, paired repeats, with/without FIFO
                # reuse. Reuse stays within the exact verified acquisition.
                # Count the pair as one stage; individual times/frames retained.
                def fifo():
                    nf=db.get("result/full/pte/full")[1]
                    for index,enabled in enumerate((False,True,False)):
                        name=f"pte/fifo_{index}";saved=db.get(name)
                        if saved:continue
                        old=sc.settings; t=perf_counter();f=db.physical_count();l=int(db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0])
                        sc.settings=replace(old,scurve_fifo_reuse=enabled,scurve_repeat_order="paired")
                        try:
                            _,info=ScurveScanner(sc).acquire(name,(c,current),trim,coords,2,nf["center"],nom,
                                  noise_width=nf["width"],noise_amplitude=nf["amplitude"],noise_source="full/pte/full")
                            db.flush();db.put(name,dict(reuse=enabled,seconds=perf_counter()-t,frames=db.physical_count()-f,
                                logical_frames=int(db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0])-l),**info)
                        finally:sc.settings=old
                stage("pte/fifo_pair",fifo)
            db.flush()
            doc.update(acquisition_status="complete",analysis_status="running",physical_frames=db.physical_count(),
                       elapsed_last_session_s=perf_counter()-start,
                       logical_observations=int(db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]),
                       physical_attempts=int(db.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0]),
                       acquisition_attempt_seconds=float(db.db.execute("SELECT COALESCE(SUM(seconds),0) FROM attempts").fetchone()[0]))
            write_json(meta,doc)
            export(path,db,doc,data,plans)
            doc["analysis_status"]="complete";write_json(meta,doc)
        archive(path)
    except BaseException as e:
        if doc.get("acquisition_status")!="complete":doc["acquisition_status"]="interrupted"
        else:doc["analysis_status"]="interrupted"
        doc["error"]=str(e);write_json(meta,doc)
        raise
    return path


def export(path,db,doc,data,plans):
    rows=[];metrics=[];joint={};current=doc["config"]["current_codes"][0]
    for p in plans:
        c=p["comparator"];slug=key((c,current));a=data[c][1];code=p["codes"];nom=p["nominal"]
        result=db.get(f"result/verify/{slug}/{p['map_id']}") if not p.get("offline_only") else None
        signal=db.get(f"signal/{slug}/{p['map_id']}/q{AMPS.index(p['amplitude'])}") if p.get("amplitude") is not None and result else None
        for scale in SCALES:
            # Joint comparison intentionally fixes one numeric target on both
            # scales. Separate calibration preserves the physical global code.
            target_scale=(data[c][0].get("target_raw",nom) if p["origin"]!="joint_reference"
                 and scale in ("code_fit_raw","smooth_fit_raw_transform") else nom)
            ref=picked(a[scale],code)
            live=np.where(code>=0,result[1][scale],np.nan) if result else np.full(len(code),np.nan)
            for origin,v in (("reference",ref),("direct",live)):
                valid=np.isfinite(v);err=v-target_scale
                metrics.append(dict(comparator=c,method=p["label"],scale=scale,origin=origin,target_mv=target_scale,n=len(v),
                  valid=int(valid.sum()),within_1=int(np.sum(abs(err)<=1)),within_2=int(np.sum(abs(err)<=2)),
                  rmse_mv=_finite(np.sqrt(np.mean(err[valid]**2))) if valid.any() else None))
                if p["origin"]=="joint_reference":joint.setdefault((p["label"],scale,origin),{})[c]=v
            for j,(col,row) in enumerate(doc["active_pixels"]):
                rr=dict(comparator=c,method=p["label"],scale=scale,origin=p["origin"],column=col,row=row,
                        target_mv=target_scale,selected_num=int(code[j]),installed_num=int(p["installed"][j]),reference_mv=_finite(ref[j]),
                        measured_mv=_finite(live[j]),map_id=p["map_id"],amplitude_mv=p.get("amplitude"),query_count=p.get("query_count"))
                if signal and scale=="smooth_fit" and code[j]>=0:
                    info=signal[1];edges=np.where(info["levels_reliable"][:,j],info["v50_mv"][:,j],np.nan)
                    lo,hi=np.sort(edges)
                    rr.update(lower_mv=_finite(lo),upper_mv=_finite(hi),halfwidth_mv=_finite((hi-lo)/2),
                      delta_mv=_finite((hi+lo)/2-live[j]))
                    if p.get("h0") is not None and p.get("d0") is not None:
                        # Two independently measured edge errors, relative to reference geometry.
                        low=lo-(nom+p["d0"]-p["h0"]); high=hi-(nom+p["d0"]+p["h0"])
                        rr.update(edge_low_error_mv=_finite(low),edge_high_error_mv=_finite(high),
                                  both_edges_within_2=bool(max(abs(low),abs(high))<=2 and abs(live[j]-nom)<=2))
                rows.append(rr)
    joint_rows=[]
    for (name,scale,origin),v in joint.items():
        if set(v)!=set(COMPS):continue
        y=np.stack([v[c] for c in COMPS]);err=y-doc["target_mv"];adj=np.diff(y,axis=0)
        for tol in (1.,2.):
            ok=np.all(np.isfinite(y)&(abs(err)<=tol),axis=0)
            joint_rows.append(dict(method=name,scale=scale,origin=origin,tolerance_mv=tol,n=y.shape[1],
                valid=int(np.isfinite(y).all(0).sum()),whole_channel_hits=int(ok.sum()),
                whole_channel_gap_1=int((ok&np.all(abs(adj)<=1,axis=0)).sum())))
    # Whole-channel metrics apply to independent calibration and two-sided
    # tests as well as a joint map. Missing remains a failed channel.
    grouped={}
    for rr in rows:
        k=(rr["method"],rr["scale"],rr["column"],rr["row"])
        grouped.setdefault(k,{})[rr["comparator"]]=rr
    aggregate={}
    for (name,scale,col,row),v in grouped.items():
        if set(v)!=set(COMPS):continue
        for origin,field in (("reference","reference_mv"),("direct","measured_mv")):
            vals=[v[c][field] for c in COMPS]
            targets=[v[c]["target_mv"] for c in COMPS]
            valid=all(q is not None for q in vals)
            err=[abs(q-t) for q,t in zip(vals,targets)] if valid else [np.inf]*3
            k=(name,scale,origin)
            r=aggregate.setdefault(k,dict(method=name,scale=scale,origin=origin,n=0,valid=0,hits1=0,hits2=0,bipolar_all=0))
            r["n"]+=1;r["valid"]+=int(valid);r["hits1"]+=int(max(err)<=1);r["hits2"]+=int(max(err)<=2)
            if origin=="direct":r["bipolar_all"]+=int(all(v[c].get("both_edges_within_2",False) for c in COMPS))
    _csv(path/"analysis"/"whole_channel_accuracy.csv",list(aggregate.values()))
    _csv(path/"analysis"/"pixel_results.csv",rows)
    _csv(path/"analysis"/"method_accuracy.csv",metrics)
    _csv(path/"analysis"/"joint_suitability.csv",joint_rows)
    _csv(path/"analysis"/"stage_cost.csv",[dict(stage=k,**v) for k,v in doc["stages"].items()])
    pte=[]
    for policy in ("full","coarse"):
        a=db.get("result/full/pte/"+policy)[1];cost=doc["stages"]["pte/"+policy]
        pte.append(dict(test="noise_start",variant=policy,valid=int(np.isfinite(a["center"]).sum()),**cost))
    for enabled in (0,1,2):
        m,a=db.get("pte/fifo_"+str(enabled))
        pte.append(dict(test="signal_fifo",variant=str(enabled),valid=int(a["levels_reliable"].sum()),**m))
    _csv(path/"analysis"/"pte_cost.csv",pte)
    # Prediction error on the 24 unmeasured NUMs, hold out the same code
    # set for bit7/bit8/PWL8 to make their reconstruction comparison fair.
    reconstruction=[]
    hidden=np.setdiff1d(np.arange(32),ANCHORS)
    for c,(m,a) in data.items():
        slug=key((c,current))
        direct=np.full_like(a["smooth_fit"],np.nan)
        for k in ANCHORS:
            row=db.get(f"result/anchors/{slug}/{k:02d}")
            if row:direct[:,k]=row[1]["center"]
        for origin,scale,table,truth in (("direct","smooth_fit",direct,a["smooth_fit"]),*[
            ("reference",scale,a[scale],a[scale]) for scale in SCALES]):
            for method,ids,pwl in (("bit7",SEVEN,False),("bit8",ANCHORS,False),("pwl8",ANCHORS,True)):
                pred=predict_anchors(table,ids,pwl)
                err=(pred-truth)[:,hidden];v=np.isfinite(err)
                reconstruction.append(dict(comparator=c,origin=origin,scale=scale,method=method,
                  n=int(v.sum()),rmse_mv=_finite(np.sqrt(np.mean(err[v]**2))) if v.any() else None))
    _csv(path/"analysis"/"anchor_reconstruction.csv",reconstruction)
    # Real queries and paid prefix counts are separately exported, not mixed
    # with physical verification exposures.
    query=[]
    for name in db.names("trajectory/"):
        md,a=db.get(name)
        for j,(col,row) in enumerate(doc["active_pixels"]):
            for i,k in enumerate(a["paid"][j]):
                if k>=0:query.append(dict(trajectory=name,column=col,row=row,query=i+1,num=int(k),center_mv=_finite(a["center"][j,i])))
    _csv(path/"analysis"/"direct_queries.csv",query)
    model_cost=[]
    for name in db.names("trajectory/"):
        md,a=db.get(name)
        slug,method=name.split("/")[-2:]
        stage=doc["stages"].get(f"models/{slug}/{method}",{})
        base=[doc["stages"].get(f"anchors/{slug}/{num:02d}",{}) for num in MODEL_ANCHORS]
        model_cost.append(dict(method=method,comparator=slug,active_channels=len(a["paid"]),
           total_paid=int((a["paid"]>=0).sum()),shared_anchors_paid=int((a["paid"][:,:3]>=0).sum()),
           extra_paid=int((a["paid"][:,3]>=0).sum()),new_physical_frames=stage.get("frames"),
           shared_physical_frames=sum(x.get("frames",0) for x in base),
           new_seconds=stage.get("seconds"),shared_seconds=sum(x.get("seconds",0) for x in base),
           source_full_reference_frames=sum(m["reference_physical_frames"] for m,_ in data.values())))
    _csv(path/"analysis"/"model_cost.csv",model_cost)
    # Export all fitted reference arrays, actual paid records, and primary
    # derived estimates in a compact file set even when raw SQLite is large.
    evidence=path/"evidence";evidence.mkdir(exist_ok=True)
    index=[]
    for group in ("source/","result/","signal/","trajectory/","selection/","pte/fifo_","lut_axes"):
        for name in db.names(group):
            m,a=db.get(name)
            item=digest(name)[:20]+".npz"
            np.savez_compressed(evidence/item,**a)
            index.append(dict(item=name,file=item,metadata=m))
    write_json(evidence/"index.json",index)
    pte_pairs=[]
    n0=db.get("result/full/pte/full")[1]["center"];n1=db.get("result/full/pte/coarse")[1]["center"]
    fa=db.get("pte/fifo_0")[1];fb=db.get("pte/fifo_1")[1];fc=db.get("pte/fifo_2")[1]
    for j,(col,row) in enumerate(doc["active_pixels"]):
        rr=dict(column=col,row=row,noise_full_mv=_finite(n0[j]),noise_coarse_mv=_finite(n1[j]),
                noise_delta_mv=_finite(n1[j]-n0[j]))
        for side,tag in enumerate(("lower","upper")):
            v0=fa["v50_mv"][side,j] if fa["levels_reliable"][side,j] else np.nan
            v1=fb["v50_mv"][side,j] if fb["levels_reliable"][side,j] else np.nan
            v2=fc["v50_mv"][side,j] if fc["levels_reliable"][side,j] else np.nan
            rr.update({tag+"_no_reuse_mv":_finite(v0),tag+"_reuse_mv":_finite(v1),tag+"_delta_mv":_finite(v1-v0),
                       tag+"_no_reuse_repeat_mv":_finite(v2),tag+"_repeat_delta_mv":_finite(v2-v0)})
            if all("plateau" in v for v in (fa,fb,fc)):
                rr.update({tag+"_plateau_A":_finite(fa["plateau"][side,j]),tag+"_plateau_B":_finite(fb["plateau"][side,j]),
                           tag+"_plateau_A2":_finite(fc["plateau"][side,j])})
        pte_pairs.append(rr)
    _csv(path/"analysis"/"pte_paired.csv",pte_pairs)
    _plots(path,metrics,joint_rows,rows,pte)
    with (path/"analysis"/"summary.txt").open("w",encoding="utf-8") as f:
        f.write("KPX v10.5. Independent physical verification; immutable ALLINCLUSIVE reference.\n"
                "A DAC code fit and a post-fit axis transformation are different estimators.\n"
                "Unavailable values are blank; selected NUM=-1 is not an accepted channel.\n"
                "No absolute voltage/charge traceability is claimed. Physical frames and logical observations are separate.\n")


def _plots(path,metrics,joint_rows,rows,pte):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out=path/"figures";out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.size":11,"axes.grid":True,"grid.alpha":.18,
                         "axes.spines.top":False,"axes.spines.right":False})
    colors=("#3865a0","#238985","#bc7953")
    def save(fig,name):
        fig.tight_layout();fig.savefig(out/(name+".png"),dpi=220);fig.savefig(out/(name+".pdf"));plt.close(fig)
    # Independent accuracy on the full active population (missing = no hit).
    names=("maj_abstain","count2_balance","direct_bit7","direct_bit8","direct_pwl8","full","direct_stat_distance","direct_hybrid")
    fig,ax=plt.subplots(figsize=(13,5))
    for j,c in enumerate(COMPS):
        mm={r["method"]:r for r in metrics if r["comparator"]==c and r["origin"]=="direct" and r["scale"]=="smooth_fit"}
        y=[100*mm[k]["within_2"]/mm[k]["n"] if k in mm else np.nan for k in names]
        ax.bar(np.arange(len(names))+(j-1)*.25,y,.24,label=c,color=colors[j])
    ax.set_xticks(np.arange(len(names)),["Maj","Баланс\n2 отсч.","7 кодов","8 кодов","Интерп.\n8 кодов","Полный\nэталон","Статист.","Гибрид.\nНС"])
    ax.set_ylabel("Доля каналов ±2 мВ, %");ax.set_ylim(0,100);ax.legend();save(fig,"calibration_accuracy")
    fig,axes=plt.subplots(1,2,figsize=(13,5),sharey=True)
    names=("nearest_smooth","joint_smooth","nearest_raw","joint_raw","joint_both","joint_both_reserve")
    for a,origin in zip(axes,("reference","direct")):
        for j,scale in enumerate(("smooth_fit","code_fit_raw")):
            r={x["method"]:x for x in joint_rows if x["scale"]==scale and x["origin"]==origin and x["tolerance_mv"]==2}
            a.bar(np.arange(len(names))+(j-.5)*.37,[100*r[k+"_tol2"]["whole_channel_gap_1"]/r[k+"_tol2"]["n"] if k+"_tol2" in r else np.nan for k in names],.36,label=("Сглаженная","Исходная LUT")[j],color=colors[j])
        a.set_xticks(range(len(names)),["Незав.\nсгл.","Совм.\nсгл.","Незав.\nLUT","Совм.\nLUT","Общая","С\nзапасом"]);a.set_title("Эталон" if origin=="reference" else "Независимая проверка")
        a.set_ylim(0,100);a.legend()
    axes[0].set_ylabel("Все три порога ±2 мВ, соседние ≤1 мВ, %");save(fig,"joint_suitability")
    fig,axes=plt.subplots(1,3,figsize=(13,4),sharey=True)
    for ax,amp in zip(axes,AMPS):
        for j,c in enumerate(COMPS):
            for k,rule in enumerate(("N","K")):
                x=[r for r in rows if r["comparator"]==c and r["method"]==f"bipolar_{rule}_{int(amp)}" and r["scale"]=="smooth_fit"]
                ax.bar(j+(k-.5)*.37,100*sum(r.get("both_edges_within_2",False) for r in x)/max(1,len(x)),.36,color=colors[k],label=rule if j==0 else None)
        ax.set_xticks(range(3),["B","C","D"]);ax.set_title(f"{amp:g} мВ");ax.set_ylim(0,100);ax.legend()
    axes[0].set_ylabel("Обе границы и шумовой порог ±2 мВ, %");save(fig,"bipolar_accuracy")
    fig,axes=plt.subplots(1,2,figsize=(9,4))
    for ax,kind in zip(axes,("noise_start","signal_fifo")):
        v=[r for r in pte if r["test"]==kind]
        ax.bar(range(len(v)),[r["frames"] for r in v],color=colors[:len(v)])
        ax.set_xticks(range(len(v)),["Полное","Адаптивное"] if kind=="noise_start" else ["Без reuse","С reuse","Повтор\nбез reuse"])
        ax.set_title("Шумовой скан" if kind=="noise_start" else "S-кривые")
        ax.set_ylabel("Физические кадры")
    save(fig,"automation_cost")


def archive(path):
    dst=path/"analysis_for_chat.zip"; tmp=path/"analysis_for_chat.tmp"
    # Compact archive for the chat; new raw SQLite is included only when
    # size is comfortably below the upload limit. It always stays on disk.
    raw=path/"raw"/"campaign.sqlite"
    roots=["analysis","metadata","evidence","figures"]
    if raw.is_file() and raw.stat().st_size<380*1024**2:roots.append("raw")
    write_json(path/"metadata"/"archive_manifest.json",dict(raw_included="raw" in roots,
          raw_local=str(raw.relative_to(path)),source_databases_copied=False))
    with zipfile.ZipFile(tmp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for root in roots:
            for p in sorted((path/root).rglob("*")):
                if p.is_file() and not p.name.endswith(("-wal","-shm",".lock",".tmp")):
                    z.write(p,p.relative_to(path))
    tmp.replace(dst)
