"""V10 CSA characterization: fixed verified NUM maps, physical GAIN sweep.

The source is a calibration prior, not an observation of the changed CSA.
No comparator calibration or replay of signal counts is performed.
"""
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
from time import perf_counter
import csv
import math
import numpy as np
import EO_cfg

from .settings import PIXELS, SPECS, Limits, prepare, result_root, effective_bad_pixels
from .storage import Store, read_json, write_json, write_progress_json, digest, utc, fresh_id, lock
from .backend import backend_context
from .pipeline import pipeline
from .scans import Scanner, noise_features
from .scurve_v05 import ScurveScanner

PRESETS = {"CSA_FAST": (120,), "CSA_STANDARD": (40,80,120),
           "CSA_FULL": (10,20,40,60,80,100,120,150,200)}
CSA_FIELDS = tuple(k for k in EO_cfg.DEFAULT_FIELD_VALUES if k.startswith("DAC_CSA"))
GAIN_CODES = tuple(range(1,32))
ELECTRONS_PER_MV = 10e-15 * 1e-3 / 1.602176634e-19
SCHEMA = "kpx-csa-v10.1-1"


def parse_codes(text, lower, upper):
    values=tuple(int(x) for x in text.replace(","," ").split())
    if not values or len(set(values))!=len(values) or any(v<lower or v>upper for v in values):
        raise ValueError(f"Введите уникальные целые коды {lower}..{upper} через пробел")
    return values


def field_limit(name):
    return (1 << sum(x[2] for x in EO_cfg.REGS_FIELDS[name]))-1


def validate_csa(cfg):
    if not cfg.version8 or len(cfg.comparators)!=1 or cfg.single_comparator!=cfg.comparators[0]:
        raise ValueError("ЗЧУ: требуется один выбранный компаратор DIRECT")
    if not cfg.csa_gain_codes or len(set(cfg.csa_gain_codes))!=len(cfg.csa_gain_codes) or any(type(g) is not int or g not in GAIN_CODES for g in cfg.csa_gain_codes):
        raise ValueError("GAIN: уникальные коды 1..31; 0 исключен")
    domains=dict(cfg.csa_dac_domains)
    if len(cfg.csa_dac_domains)!=len(CSA_FIELDS) or set(domains)!=set(CSA_FIELDS):
        raise ValueError("ЗЧУ: нужны все поля DAC_CSA")
    for name, vals in domains.items():
        if not vals or len(set(vals))!=len(vals) or any(type(v) is not int or not 0<=v<=field_limit(name) for v in vals):
            raise ValueError("Недопустимый диапазон "+name)
    amps=cfg.scurve_amplitudes_mv
    if not amps or len(set(amps))!=len(amps) or any(not math.isfinite(a) or not 0<a<=1000 for a in amps):
        raise ValueError("Уникальные положительные амплитуды, мВ")
    if cfg.injection_pattern!="all" or cfg.scurve_protocol!="v05":
        raise ValueError("ЗЧУ: нужна одновременная инжекция активной матрицы и протокол v05")


def metadata(path, comparator, currents):
    doc=read_json(Path(path)/"metadata"/"campaign.json")
    if doc.get("mode")!="allinclusive" or doc.get("acquisition_status")!="complete":
        raise ValueError("Нужна завершенная кампания ALLINCLUSIVE")
    cfg=doc.get("config",{})
    if comparator not in cfg.get("comparators",()) or not set(currents)<=set(cfg.get("current_codes",())):
        raise ValueError("Нет выбранного компаратора или кода тока в ALLINCLUSIVE")
    return doc


def source_candidates(root, comparator, currents):
    result=[]
    root=Path(root)
    for p in (root if root.name=="campaigns" else root/"campaigns").glob("*"):
        try:
            d=metadata(p,comparator,currents)
            if not all((p/"joint"/f"recommended_trim_{i}.json").is_file() or
                       (p/"raw"/"campaign.sqlite").is_file() for i in currents):
                continue
            result.append((p,d))
        except (ValueError,OSError,AttributeError,TypeError):
            continue
    return sorted(result,key=lambda a:a[1].get("created",""),reverse=True)


def _codes(values,n):
    if len(values)!=n or any(not isinstance(x,(int,np.integer)) or isinstance(x,(bool,np.bool_)) or not 0<=int(x)<=31 for x in values):
        raise ValueError("Недопустимая карта NUM источника")
    return tuple(map(int,values))


def load_reference(path, comparator, current):
    """Prefer V9 joint verified map. Older runs: physically verified full NUM map."""
    path=Path(path).resolve()
    doc=metadata(path,comparator,(current,))
    coords=tuple(tuple(p) for p in doc["active_pixels"])
    if not coords or len(set(coords))!=len(coords) or not set(coords)<=set(PIXELS):
        raise ValueError("Некорректные координаты источника")
    n=len(coords)
    joint=path/"joint"/f"recommended_trim_{current}.json"
    if joint.is_file():
        d=read_json(joint)
        if (d.get("status")!="verified_selected_paths" or d.get("current")!=current or
                comparator not in d.get("comparators",()) or
                tuple(map(tuple,d["active_coordinates"]))!=coords):
            raise ValueError("Совместная карта не верифицирована или не совпадает с источником")
        maps={c:_codes(v,n) for c,v in d["installed_codes"].items()}
        center=tuple(d["verified_center_mv"][comparator])
        nominal=float(d["target_mv"])
        method="joint_verified"
    else:
        dbpath=path/"raw"/"campaign.sqlite"
        if not dbpath.is_file():
            raise ValueError("Не найден файл эталона или совместная карта")
        with Store(dbpath,read_only=True) as db:
            slug=f"{comparator[-1]}{current}"
            row=db.get(f"map/{slug}/full")
            link=db.get(f"verify_map/{slug}/full")
            if not row or not link:
                raise ValueError("Отсутствует физическая верификация полной карты NUM")
            verified=db.get(link[0]["ref"])
            if not verified:
                raise ValueError("Нет результатов верификации сохраненной карты")
            maps={comparator:_codes(row[1]["installed"],n)}
            center=tuple(float(v) if np.isfinite(v) else None for v in verified[1]["center"])
            nominal=float(row[0]["nominal"])
            method="full_verified"
    if comparator not in maps or not set(maps)<=set(SPECS) or len(center)!=n or not math.isfinite(nominal):
        raise ValueError("Неполный референс")
    center=tuple(float(v) if v is not None and math.isfinite(v) else None for v in center)
    # Source identity includes actual map/centers; no dependence on volatile file times.
    profile=dict(path=str(path),source_id=doc.get("id"),version=doc.get("software_version"),
                 sample=doc.get("config",{}).get("sample_id"),chip=doc.get("config",{}).get("chip_id"),
                 source_res_fb=doc.get("hardware_profile",{}).get("standard_fields",{}).get("DAC_CSA_RES_FB"),
                 coords=coords,maps=maps,center=center,nominal=nominal,method=method,
                 current=current,comparator=comparator)
    profile["digest"]=digest(profile)
    return profile


def build_plan(cfg):
    names=CSA_FIELDS
    domains=dict(cfg.csa_dac_domains)
    for current in cfg.current_codes:
        for combination in product(*(domains[n] for n in names)):
            for gain in cfg.csa_gain_codes:
                yield (int(current),int(gain),dict(zip(names,combination)))


def plan_size(cfg):
    return len(cfg.current_codes)*len(cfg.csa_gain_codes)*math.prod(len(v) for _,v in cfg.csa_dac_domains)


def _masked_refs(refs, cfg):
    # All selected currents must have the same valid footprint. Additional
    # operator masking is allowed, but excluded channels are never re-enabled.
    own=set(PIXELS)-set(effective_bad_pixels(cfg))
    for ref in refs.values():
        own &= set(ref["coords"])
    if not own:
        raise ValueError("Нет общих не замаскированных каналов")
    return tuple(p for p in PIXELS if p not in own)


def pulse_mv(pulse):
    return float(pulse["voltage_step_v"])*1000


def priority_noise_codes(prepared, limits, comparator, center, margin_mv=45.):
    """Prior determines order, never excludes the rest of the physical range.
    The existing adaptive scanner expands undecided channels outside this interval.
    """
    lookup=np.asarray(prepared["voltage"][comparator],float)
    v=np.asarray(center,float)
    v=v[np.isfinite(v)]
    if not len(v):return tuple(limits.globals)
    grid=np.asarray(limits.globals,int)
    selected=grid[np.isfinite(lookup[grid])&(lookup[grid]>=v.min()-margin_mv)&(lookup[grid]<=v.max()+margin_mv)]
    if len(selected)<3:return tuple(limits.globals)
    # Continuous code interval even if the transfer characteristic is folded.
    return tuple(int(g) for g in grid[(grid>=selected.min())&(grid<=selected.max())])


def derive_metrics(info, noise, applied_mv):
    """Use only two reliable crossing levels. One point is secant gain, not slope."""
    a,b=np.sort(np.asarray(info["v50_mv"],float),axis=0)
    center=np.asarray(noise["center"],float)
    width=np.asarray(noise["width"],float)
    reliable=(np.asarray(info["levels_reliable"])==1).all(axis=0) & np.asarray(info.get("edge_pair_valid",info["profile_complete"]),bool)
    valid=reliable & np.isfinite(a) & np.isfinite(b) & (b>a)
    half=np.where(valid,(b-a)/2,np.nan)
    mid=np.where(valid,(a+b)/2,np.nan)
    q=applied_mv*ELECTRONS_PER_MV/1000
    gain=half/q
    noise_valid=np.isfinite(center)&np.isfinite(width)&(width>0)
    plus=np.where(valid & noise_valid & (b>=center),(b-center)/q,np.nan)
    minus=np.where(valid & noise_valid & (center>=a),(center-a)/q,np.nan)
    enc=np.divide(width*1000,gain,out=np.full_like(gain,np.nan),where=noise_valid&(gain>0))
    result=dict(v50_low_mv=np.where(valid,a,np.nan),v50_high_mv=np.where(valid,b,np.nan),
                halfspan_mv=half,midpoint_mv=mid,noise_center_mv=center,noise_sigma_mv=width,
                midpoint_shift_mv=mid-center,gain_secant_mv_per_ke=gain,gain_plus_mv_per_ke=plus,
                gain_minus_mv_per_ke=minus,enc_estimate_e=enc,valid_both=valid,
                profile_status=np.asarray(info.get("profile_status",np.where(valid,"valid","invalid"))),
                noise_fit_status=np.asarray(noise.get("fit_status",noise.get("status",np.where(noise_valid,1,0)))),
                width_low_mv=np.asarray(info.get("width_mv",np.full((2,len(gain)),np.nan)))[np.argmin(np.asarray(info["v50_mv"]),axis=0),np.arange(len(gain))],
                width_high_mv=np.asarray(info.get("width_mv",np.full((2,len(gain)),np.nan)))[np.argmax(np.asarray(info["v50_mv"]),axis=0),np.arange(len(gain))],
                asymmetry=np.divide(plus-minus,plus+minus,out=np.full_like(gain,np.nan),
                                     where=(plus+minus)>0))
    result["profile_complete"]=np.asarray(info["profile_complete"],bool)
    for name in ("secondary_plateau_counts","secondary_plateau_ratio","secondary_plateau_mv"):
        if name in info:
            result[name+"_low"]=np.asarray(info[name])[0]
            result[name+"_high"]=np.asarray(info[name])[1]
    return result


def _write_csv(path, rows):
    rows=iter(rows)
    first=next(rows,None)
    if first is None: return
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    with tmp.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(first))
        w.writeheader();w.writerow(first);w.writerows(rows)
    tmp.replace(path)


def export_results(path,db,doc):
    """All arrays remain available in the SQLite database. CSV + compact plots."""
    coords=doc["active_pixels"]
    rows=[]; summary=[]; fits=[]
    for stage in doc["plan"]:
        base=stage["id"]
        signals=[]
        for a,pulse in enumerate(doc["pulses"]):
            item=db.get(base+f"/result/q{a}")
            if not item: continue
            md, data=item
            signals.append((md["applied_mv"]*ELECTRONS_PER_MV/1000,data))
            common=dict(condition=base,current=stage["current"],GAIN=stage["gain"],**stage["fields"],
                        requested_mv=md["requested_mv"],applied_mv=md["applied_mv"],charge_nominal_e=md["applied_mv"]*ELECTRONS_PER_MV)
            for j,(col,row) in enumerate(coords):
                rows.append(dict(common,column=col,row=row,**{k:v[j].item() for k,v in data.items()}))
            def med(v):
                return float(np.nanmedian(v)) if np.isfinite(v).any() else math.nan
            g=data["gain_secant_mv_per_ke"]
            summary.append(dict(common,active=len(coords),valid=int(data["valid_both"].sum()),
               coverage=float(data["valid_both"].mean()),median_gain=med(g),
               p10_gain=float(np.nanpercentile(g,10)) if np.isfinite(g).any() else math.nan,
               p90_gain=float(np.nanpercentile(g,90)) if np.isfinite(g).any() else math.nan,
               median_noise_mv=med(data["noise_sigma_mv"]),median_noise_center_mv=med(data["noise_center_mv"]),
               median_enc_estimate_e=med(data["enc_estimate_e"]),median_asymmetry=med(data["asymmetry"])))
        if len(signals)>=3:
            x=np.array([q for q,_ in signals])
            y=np.stack([a["halfspan_mv"] for _,a in signals])
            for j,(col,row) in enumerate(coords):
                valid=np.isfinite(y[:,j])
                slope=offset=rms=math.nan
                if valid.sum()>=3:
                    slope,offset=np.polyfit(x[valid],y[valid,j],1)
                    rms=np.sqrt(np.mean((y[valid,j]-slope*x[valid]-offset)**2))
                fits.append(dict(condition=base,current=stage["current"],GAIN=stage["gain"],**stage["fields"],
                                 column=col,row=row,n_points=int(valid.sum()),slope_mv_per_ke=slope,
                                 offset_mv=offset,residual_rms_mv=rms))
    _write_csv(path/"analysis"/"pixel_parameters.csv",rows)
    _write_csv(path/"analysis"/"gain_summary.csv",summary)
    _write_csv(path/"analysis"/"transfer_fits.csv",fits)
    from .csa_gain_calibration import export_calibration
    export_calibration(path,db,doc,_write_csv)
    # Candidate GAIN maps derived only from valid observations. No hardware
    # claim of calibrated gain, no extrapolated or unmeasured code.
    if summary and doc["config"]["generate_plots"]:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        groups={}
        for d in summary:
            key=(d["current"],tuple(d[n] for n in CSA_FIELDS),d["requested_mv"])
            groups.setdefault(key,[]).append(d)
        out=path/"analysis"/"figures";out.mkdir(parents=True,exist_ok=True)
        for k,vals in enumerate(groups.values()):
            vals=sorted(vals,key=lambda r:r["GAIN"])
            g=[r["GAIN"] for r in vals]
            fig,axs=plt.subplots(2,2,figsize=(10,7),layout="constrained")
            ax=axs[0,0];ax.plot(g,[r["median_gain"] for r in vals],"o-")
            ax.fill_between(g,[r["p10_gain"] for r in vals],[r["p90_gain"] for r in vals],alpha=.2)
            ax.set_ylabel("Gain, mV/ke- (secant)")
            for ax,key,label in ((axs[0,1],"median_noise_mv","Noise sigma, mV"),
                                 (axs[1,0],"median_enc_estimate_e","Estimated ENC, e-"),
                                 (axs[1,1],"coverage","Valid fraction")):
                ax.plot(g,[r[key] for r in vals],"o-");ax.set_ylabel(label)
            for ax in axs.flat: ax.set_xlabel("GAIN code");ax.grid(alpha=.25)
            fig.suptitle(f"{vals[0]['current']} · RES_FB={vals[0]['DAC_CSA_RES_FB']} · {vals[0]['requested_mv']} mV")
            fig.savefig(out/f"gain_sweep_{k:03}.png",dpi=180);plt.close(fig)
            # Gain-code matrix per channel, preserving the original row-major
            # coordinate order. Missing data are gray, not assumed zero.
            pixels_by_gain=np.full((len(vals),len(coords)),np.nan)
            for gi,r in enumerate(vals):
                for a,pulse in enumerate(doc["pulses"]):
                    if pulse["requested_voltage_step_v"]*1000!=r["requested_mv"] and not math.isclose(pulse["requested_voltage_step_v"]*1000,r["requested_mv"]):
                        continue
                    item=db.get(r["condition"]+f"/result/q{a}")
                    if item:pixels_by_gain[gi]=item[1]["gain_secant_mv_per_ke"]
            if np.isfinite(pixels_by_gain).any():
                fig,ax=plt.subplots(figsize=(11,4.4),layout="constrained")
                cmap=plt.get_cmap("viridis").copy();cmap.set_bad("lightgray")
                im=ax.imshow(pixels_by_gain,aspect="auto",interpolation="nearest",cmap=cmap)
                ax.set_yticks(range(len(vals)),labels=[str(r["GAIN"]) for r in vals])
                ax.set_xlabel("Active channel index (row-major)");ax.set_ylabel("GAIN code")
                fig.colorbar(im,ax=ax,label="Secant gain, mV/ke-")
                fig.savefig(out/f"channel_gain_{k:03}.png",dpi=180);plt.close(fig)



def execute_csa(cfg,backend,source_paths,preset,*,resume_from=None,notify=None,limits=None):
    if preset not in PRESETS: raise ValueError("Unknown CSA preset")
    cfg.validate()
    cmp=cfg.comparators[0]
    refs={i:load_reference(source_paths[i],cmp,i) for i in cfg.current_codes}
    cfg=replace(cfg,masked_pixels=_masked_refs(refs,cfg))
    limits=limits or Limits()
    prepared=prepare(cfg,limits)
    coords=tuple(p for p in limits.pixels if p not in prepared["masked"])
    if not coords: raise ValueError("No active CSA channels")
    plans=[dict(id=f"csa/{k:06d}",current=i,gain=g,fields=f) for k,(i,g,f) in enumerate(build_plan(cfg))]
    from .release import verify_release
    contract=verify_release(allow_user_profiles=True)
    signature=digest(dict(config={k:v for k,v in asdict(cfg).items() if k not in ("enable_live_gui","generate_plots","export_analysis_archive")},sources={str(k):v["digest"] for k,v in refs.items()},
                          plan=plans,coords=coords,pulses=prepared["pulses"],contract=contract,
                          eo=EO_cfg.DEFAULT_FIELD_VALUES,hardware_signature=getattr(backend,"hardware_signature",None),
                          voltage={c:np.nan_to_num(prepared["voltage"][c],nan=-1e30).tolist() for c in cfg.comparators}))
    path=Path(resume_from).resolve() if resume_from else result_root(cfg)/"csa_campaigns"/fresh_id()
    meta=path/"metadata"/"campaign.json"
    if not resume_from:
        path.mkdir(parents=True,exist_ok=False)
    elif not path.is_dir():
        raise ValueError("Папка продолжения не существует")
    with lock(path/"metadata"/"campaign.lock"):
        return _run_locked(cfg,backend,refs,preset,limits,prepared,coords,plans,signature,path,meta,resume_from,notify)


def _run_locked(cfg,backend,refs,preset,limits,prepared,coords,plans,signature,path,meta,resume_from,notify):
    cmp=cfg.comparators[0]
    if resume_from:
        doc=read_json(meta)
        if doc.get("schema")!=SCHEMA or doc.get("signature")!=signature or doc.get("mode")!=preset.lower():
            raise ValueError("Настройки, источник или контракт не совпадают с прерванной CSA кампанией")
        if doc.get("acquisition_status")=="complete": raise ValueError("Кампания уже завершена")
        if not (path/"raw"/"campaign.sqlite").is_file(): raise ValueError("Отсутствует исходная SQLite база")
    else:
        doc=dict(schema=SCHEMA,software_version="v10.4",id=path.name,mode=preset.lower(),
                 acquisition_status="running",analysis_status="pending",created=utc(),config=asdict(cfg),
                 signature=signature,source={str(k):v for k,v in refs.items()},plan=plans,active_pixels=coords,
                 pulses=prepared["pulses"],threshold_voltage_mv={c:[float(v) if np.isfinite(v) else None for v in prepared["voltage"][c]] for c in cfg.comparators},eo_standard=dict(EO_cfg.DEFAULT_FIELD_VALUES),
                 charge_note="10 fF nominal; LUT-derived REF step, not independently measured; secant gain is not a fitted slope",
                 stages={},hardware_profile=getattr(backend,"hardware_profile",{}))
    doc["acquisition_status"]="running"
    write_json(meta,doc)
    if notify: notify(path)
    start=perf_counter()
    total=len(plans)*(1+len(cfg.scurve_amplitudes_mv))
    completed=sum(len(v) for v in doc["stages"].values())
    condition={}
    timings=doc.setdefault("stage_timings_s",{})
    def remaining_eta(scan_eta):
        # Only same observed stage types; do not extrapolate a noise scan to
        # a signal amplitude or fill unobserved phases with guessed durations.
        estimates={}
        for ident,elapsed in timings.items():
            estimates.setdefault(ident.rsplit("/",1)[1],[]).append(elapsed)
        total_eta=0.
        for stage in plans:
            base=stage["id"]
            for phase in ("noise",*(f"q{a}" for a in range(len(cfg.scurve_amplitudes_mv)))):
                if phase in doc["stages"].get(base,[]):
                    continue
                if phase not in estimates:
                    return None
                duration=float(np.median(estimates[phase]))
                if condition.get("active")==base+"/"+phase:
                    duration=max(0.,duration-(perf_counter()-condition["started"]),scan_eta or 0.)
                total_eta+=duration
        return total_eta
    doc.setdefault("hardware_sessions",[]).append(getattr(backend,"hardware_profile",{}))
    write_json(meta,doc)
    def progress(name,mode,code,rep,committed,points,eta,**kwargs):
        store=kwargs.get("store",db)
        write_progress_json(path/"metadata"/"progress.json",dict(phase=name,comparator=mode[0],bias_code=mode[1],gain=condition.get("gain"),csa_fields=condition.get("fields"),
            global_code=int(code),committed=int(committed),total=int(points),completed_stages=completed,
            physical_frames_session=store.durable_shots_saved-store.reused_saved,
            logical_observations_session=store.shots_saved,reused_observations_session=store.reused_saved,
            retained_physical_frames_session=store.retained_saved,
            direct_control_requests_session=store.direct_control_requests,logical_reuse_save_s_session=store.reuse_save_s,
            total_stages=total,eta_s=float(eta) if eta is not None and np.isfinite(eta) and eta>0 else None,campaign_eta_s=remaining_eta(eta),campaign_eta_condition="observed_same_stage_types_only",utc=utc(),adaptive_progress=(kwargs.get("scan") or {}).get("adaptive_progress",{})),advisory=True)
    try:
        with Store(path/"raw"/"campaign.sqlite",chain_commit=cfg.sqlite_chain_commit) as db:
            with pipeline(backend_context(prepared,cfg,limits,backend),cfg.enable_pipeline,cfg.compute_workers) as hw:
                sc=Scanner(hw,db,prepared,cfg,limits,progress,campaign_id=path.name)
                priors={}
                for stage in plans:
                    i,g,fields=stage["current"],stage["gain"],stage["fields"]
                    condition.update(gain=g,fields=fields)
                    base=stage["id"];mode=(cmp,i)
                    ref=refs[i]
                    ix=[ref["coords"].index(p) for p in coords]
                    maps={c:tuple(v[j] for j in ix) for c,v in ref["maps"].items()}
                    sc.joint_trims=maps
                    trim=maps[cmp]
                    key=(i,tuple(fields.items()))
                    center=priors.get(key,np.asarray([ref["center"][j] if ref["center"][j] is not None else ref["nominal"] for j in ix]))
                    nominal=ref["nominal"]
                    saved_noise=db.get(base+"/result/noise")
                    needed=not saved_noise or any(not db.has_item(base+f"/result/q{a}") for a in range(len(cfg.scurve_amplitudes_mv)))
                    if needed:
                        hw.configure_csa(mode,g,fields)
                    if saved_noise:
                        nf=saved_noise[1]
                    else:
                        condition.update(active=base+"/noise",started=perf_counter())
                        from .adaptive_noise import AdaptiveNoiseScanner
                        priority=priority_noise_codes(prepared,limits,cmp,center)
                        profile=AdaptiveNoiseScanner(sc).acquire(base+"/noise",mode,trim,
                                         center=center,prior_halfwidth=45.,expand=True,codes=priority)
                        nf=noise_features(profile)
                        db.put(base+"/result/noise",dict(mode=mode,gain=g,fields=fields),**nf)
                        timings[base+"/noise"]=perf_counter()-condition["started"]
                    priors[key]=np.where(np.isfinite(nf["center"]),nf["center"],center)
                    if "noise" not in doc["stages"].setdefault(base,[]):
                        doc["stages"][base].append("noise");completed+=1;write_json(meta,doc)
                    ns=db.get("noise_state/"+base+"/noise")
                    bounds=None
                    if ns:
                        bounds=np.column_stack((ns[1]["left"],ns[1]["right"])).astype(float)
                        bounds[~ns[1]["complete"]]=np.nan
                    for a,pulse in enumerate(prepared["pulses"]):
                        name=base+f"/q{a}"; item=base+f"/result/q{a}"
                        if not db.has_item(item):
                            condition.update(active=base+f"/q{a}",started=perf_counter())
                            _,info=ScurveScanner(sc).acquire(name,mode,trim,coords,a,nf["center"],nominal,
                                noise_width=nf["width"],noise_amplitude=nf["amplitude"],noise_bounds=bounds,
                                noise_source=base+"/noise")
                            data=derive_metrics(info,nf,pulse_mv(pulse))
                            db.put(item,dict(mode=mode,gain=g,fields=fields,requested_mv=cfg.scurve_amplitudes_mv[a],
                                            applied_mv=pulse_mv(pulse),pulse=pulse),**data)
                            timings[base+f"/q{a}"]=perf_counter()-condition["started"]
                        if f"q{a}" not in doc["stages"][base]:
                            doc["stages"][base].append(f"q{a}");completed+=1;write_json(meta,doc)
                    condition.pop("active",None)
                    db.flush()
                    progress(base+"/finished",mode,g,1,completed,total,None)
            doc["acquisition_status"]="complete";doc["analysis_status"]="running"
            doc["elapsed_last_session_s"]=perf_counter()-start
            doc["total_frames_committed"]=db.physical_count()
            doc["total_logical_observations"]=int(db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0])
            doc["total_reused_observations"]=doc["total_logical_observations"]-doc["total_frames_committed"]
            doc["physical_attempts"]=int(db.db.execute("SELECT COUNT(*) FROM attempts").fetchone()[0])
            doc["acquisition_attempt_seconds"]=float(db.db.execute("SELECT COALESCE(SUM(seconds),0) FROM attempts").fetchone()[0])
            write_json(meta,doc)
            export_results(path,db,doc)
            doc["analysis_status"]="complete";write_json(meta,doc)
            if cfg.export_analysis_archive:
                from .analysis import build_exports
                build_exports(path,db,(),(),raw_compression=__import__("zipfile").ZIP_DEFLATED)
    except BaseException as e:
        if doc["acquisition_status"]!="complete":
            doc["acquisition_status"]="interrupted"
        else:
            doc["analysis_status"]="interrupted"
        doc["last_error"]=str(e);write_json(meta,doc)
        raise
    return path
