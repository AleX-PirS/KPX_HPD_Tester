"""Reproduce synthetic acquisition counts, timing and paired v04 scenarios."""

import argparse
from collections import Counter
from contextlib import nullcontext, redirect_stdout
from dataclasses import replace
import json
import os
from pathlib import Path
from time import perf_counter, sleep

for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key,"1")

import numpy as np

from benchmark_reference import CleanEmulator
from calibration_campaign import run_fast, run_full_single, run_scurves
from calibration_campaign.adaptive_scurve import AdaptiveScurveScanner
from calibration_campaign.backend import Emulator
from calibration_campaign.pipeline import pipeline
from calibration_campaign.reference import legacy_settings
from calibration_campaign.scans import Scanner, noise_features
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store
from calibration_campaign.telemetry import rss_mib
from comparator_characterization.injection import build_injection_groups
from mgpd import MGPDClient


def forbidden(*args,**kwargs):
    raise AssertionError("This benchmark forbids hardware access")


def summarize(store):
    fields={"threshold_write":"threshold_writes","trim_map_commit":"trim_map_commits",
            "injection_map_commit":"injection_map_commits","ref_write_pair":"ref_write_pairs",
            "window_configuration":"window_configurations","mode_initialization":"mode_initializations"}
    c=Counter()
    rng=set()
    for name,g,r,status,stamp,elapsed,details in store.attempt_rows():
        rng.add((name,g))
        c["accepted_frames"]+=int(status=="complete")
        c["accepted_reads"]+=details.get("n_valid",0) if status=="complete" else 0
        c["get_shot"]+=details.get("upo_acquisition_attempt_count",0)
        c["get_pixel"]+=details.get("get_pixel_requests",0)
        c["observed_errors"]+=int(status!="complete")
        for key,dst in fields.items():
            c[dst]+=details.get(key,0)
        c["backend_s"]+=details.get("acquire_s",0.)
    for name in store.names("noise_state/"):
        md,a=store.get(name)
        c["quantitative"]+=np.isfinite(a["center"]).sum()
        c["complete"]+=a["complete"].sum()
        c["inferred_zeros"]+=md["coverage"]["inferred_zeros"]
        c["skipped_shutter"]+=md["coverage"]["skipped_shots"]
        c["skipped_repeats"]+=md["coverage"]["skipped_repeats"]
    for name in store.names("scurve_state/"):
        md,a=store.get(name)
        c["signal_frames"]+=md["totals"]["signal_frames"]
        c["signal_reads"]+=md["totals"]["signal_reads"]
        c["background_frames"]+=md["totals"]["background_frames"]
        c["background_reads"]+=md["totals"]["background_reads"]
        c["signal_complete"]+=a["profile_complete"].sum()
    return dict({k:float(v) if k.endswith("_s") else int(v) for k,v in c.items()},
                unique_scan_g=len(rng),tcp_commands=None,
                byte_count=store.path.stat().st_size if store.path.is_file() else 0)


def one_noise(root, label, base, limits, *, delay=0, **options):
    settings=replace(base,**options)
    prep=prepare(settings,limits)
    class Delayed(CleanEmulator):
        def acquire(self,*args,**kwargs):
            if delay:
                sleep(delay)
            return super().acquire(*args,**kwargs)
    emu=Delayed(prep,settings,limits)
    start=perf_counter()
    file=root/(label+".sqlite")
    with pipeline(nullcontext(emu),settings.enable_pipeline,settings.compute_workers) as back, Store(file) as s:
        p=Scanner(back,s,prep,settings,limits).noise("test",("CMP_B",600),
             np.full(len(limits.pixels),16),128,3,expand=True)
        wall=perf_counter()-start
        fit=noise_features(p)
        wal=file.with_name(file.name+"-wal")
        metrics=summarize(s)
        metrics.update(save_s=s.save_s,wal_bytes=wal.stat().st_size if wal.is_file() else 0,
                       quantitative=int(np.isfinite(fit["center"]).sum()),
                       pipeline=back.metrics() if hasattr(back,"metrics") else None)
    return dict(metrics,scenario=label,seconds=wall,rss_mib=rss_mib(),
                sqlite_bytes=file.stat().st_size,delay_s=delay)


def one_signal(root,label,base,limits,pattern,sparse):
    settings=replace(base,scurve_adaptive_background=sparse)
    prep=prepare(settings,limits)
    emu=CleanEmulator(prep,settings,limits)
    sc_time=perf_counter()
    path=root/(label+".sqlite")
    center=prep["voltage"]["CMP_B"][limits.globals[len(limits.globals)//2]]
    centers=np.array([center+(i%7-3)*.75+.75 for i in range(len(limits.pixels))])
    groups=build_injection_groups(limits.pixels,pattern)
    with Store(path) as s:
        shotgun=AdaptiveScurveScanner(Scanner(emu,s,prep,settings,limits))
        for g in groups:
            pix=g.active_pixels
            idx=[emu.index[p] for p in pix]
            shotgun.acquire(g.group_id,("CMP_B",600),np.full(len(limits.pixels),16),pix,0,centers[idx],center)
        elapsed=perf_counter()-sc_time
        metrics=summarize(s)
        metrics.update(save_s=s.save_s)
    return dict(metrics,scenario=label,seconds=elapsed,rss_mib=rss_mib(),
                sqlite_bytes=path.stat().st_size,phases=len(groups),sparse_background=sparse)


def run_mode(root, name, profile, pixels):
    base=Settings(results_dir=str(root),single_comparator="CMP_B",measurement_profile=profile,
        preview_every=0,enable_live_gui=False,generate_plots=False,export_analysis_archive=False)
    limits=replace(Limits(),pixels=Limits().pixels[:pixels],report_interval_s=200.)
    options={}
    fn={"fast":run_fast,"reference":run_full_single,"signal":run_scurves}[name]
    if name!="fast":
        options["currents"]=(600,)
    if profile=="strict-legacy":
        base=legacy_settings(base)
        adapter=Emulator
    elif name=="signal":
        adapter=CleanEmulator
    else:
        adapter=CleanEmulator
    backend=adapter(prepare(base,limits),base,limits)
    start=perf_counter()
    with (root/"progress.log").open("w") as log,redirect_stdout(log):
        path=fn(config=base,limits=limits,backend=backend,**options)
    elapsed=perf_counter()-start
    files=[path/"raw/campaign.sqlite"]
    with Store(files[0],read_only=True,frozen=True) as db:
        files.extend(root/"references"/db.get(k)[0]["path"] for k in db.names("reference/"))
        maps=len(db.names("map/"))
        controls=len(db.names("verification/"))
        sig=len(db.names("signal/"))
    totals=[]
    for file in files:
        with Store(file,read_only=True,frozen=True) as db:
            totals.append(summarize(db))
    sessions=[json.loads(p.read_text()) for p in (path/"timing/sessions").glob("*.json")]
    return dict(mode=name,scenario=profile,pixels=pixels,path=str(path),seconds=elapsed,
        rss_mib=rss_mib(),maps=maps,independent_controls=controls,signal_maps=sig,details=totals,
        sessions=sessions,sqlite_bytes=sum(f.stat().st_size for f in files))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--mode",choices=("paired","fast","reference","signal"),default="paired")
    parser.add_argument("--profile",choices=("adaptive","bounded","strict","strict-legacy"),default="adaptive")
    parser.add_argument("--pixels",type=int,default=512)
    args=parser.parse_args()
    MGPDClient.connect=forbidden
    root=args.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    if args.mode=="paired":
        base=Settings(generate_plots=False,export_analysis_archive=False)
        limits=replace(Limits(),pixels=Limits().pixels[:args.pixels])
        rows=[
            one_noise(root,"strict",base,limits,measurement_profile="strict",enable_pipeline=False),
            one_noise(root,"bounded",base,limits,measurement_profile="bounded",enable_pipeline=False),
            one_noise(root,"neither",base,limits,enable_pipeline=False,
                      noise_individual_pixel_completion=False,noise_early_scan_termination=False),
            one_noise(root,"mask_only",base,limits,enable_pipeline=False,noise_early_scan_termination=False),
            one_noise(root,"early_only",base,limits,enable_pipeline=False,noise_individual_pixel_completion=False),
            one_noise(root,"adaptive_sequential",base,limits,enable_pipeline=False,delay=.001),
            one_noise(root,"adaptive_parallel",base,limits,delay=.001),
        ]
        for pattern in ("all","tile_2x2","tile_4x4","tile_8x8"):
            rows.append(one_signal(root,"sig_"+pattern,base,limits,pattern,True))
        rows.append(one_signal(root,"sig_dense",base,limits,"all",False))
        result=dict(scenarios=rows,synthetic=True,pixels=args.pixels)
    else:
        result=run_mode(root,args.mode,args.profile,args.pixels)
    (root/"benchmark_v04.json").write_text(json.dumps(result,indent=2)+"\n")


if __name__=="__main__":
    main()
