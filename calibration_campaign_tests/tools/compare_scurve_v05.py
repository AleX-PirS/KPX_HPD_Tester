"""Paired v04/v05 S-curve benchmarks and compact primary data exports."""

import argparse
from collections import Counter, defaultdict
from contextlib import redirect_stdout
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from benchmark_reference import CleanEmulator
from calibration_campaign import run_scurves
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store, read_json, sha256
from calibration_campaign.scans import load_profile
from calibration_campaign.telemetry import rss_mib
from mgpd import MGPDClient


RUNS={"v04":dict(scurve_protocol="v04"),"v05_auto":{},
      "v05_split":dict(scurve_detail_strategy="separated",scurve_continuous_fallback=False),
      "v05_continuous":dict(scurve_detail_strategy="continuous"),
      "v05_dense":dict(scurve_adaptive_background=False),
      "v05_full_read":dict(scurve_individual_pixel_completion=False),
      "v05_three_anchors":dict(scurve_plateau_points=3)}


def reject(*args,**kwargs):
    raise AssertionError("This tool forbids access to hardware")


def quantify(path, duration=None):
    raw=path/"raw/campaign.sqlite"
    voltage=read_json(path/"metadata/voltages.json")
    records=[]
    with Store(raw,read_only=True,frozen=True) as db:
        idx=dict(db.scan_docs())
        attempts=defaultdict(list)
        for name,g,r,status,stamp,elapsed,md in db.attempt_rows():
            if name.startswith("signal/"):
                group=name.rsplit("/",1)[0].removesuffix("/window")
                attempts[group].append((name,g,r,status,elapsed,md))
        for key in db.names("scurve_state/"):
            md,f=db.get(key)
            group=key.removeprefix("scurve_state/")
            prefix=group.split("/q")[0]
            parent=db.get(prefix)[0]
            amp=parent["pulses"][md["amplitude"]]
            totals=Counter()
            by_role=Counter()
            by_role_px=Counter()
            for name,g,r,status,elapsed,a in attempts[group]:
                totals["get_shot"]+=a.get("upo_acquisition_attempt_count",0)
                totals["get_pixel"]+=a.get("get_pixel_requests",0)
                totals["config"]+=sum(a.get(k,0) for k in ("threshold_write","trim_map_commit",
                    "injection_map_commit","ref_write_pair","window_configuration","mode_initialization"))
                totals["threshold_writes"]+=a.get("threshold_write",0)
                totals["backend_elapsed_s"]+=a.get("acquire_s",0.)
                totals["partial"]+=int(status=="partial")
                role="check_window" if "/window/" in name else name.rsplit("/",1)[1]
                if role in ("sig","sig_extension") and r>=2:
                    role="extra_repeats"
                by_role[role]+=a.get("upo_acquisition_attempt_count",0)
                by_role_px[role]+=a.get("get_pixel_requests",0)
            full=bool(md.get("scurve_protocol")=="v05")
            physical=int(f["physical_complete"].sum()) if full else int(f["central_complete"].sum())
            strict=int(f["profile_complete"].sum())
            structure=dict(Counter(f["profile_status"].tolist())) if full else dict(
                v04_accepted=strict,v04_anomalous=int((f["signal_state"]==12).sum()),
                v04_rejected_other=int(len(f["profile_complete"])-strict-(f["signal_state"]==12).sum()))
            shot=totals["get_shot"]
            reads=totals["get_pixel"]
            seconds=(20*shot+.25*reads+.25*(3*shot+3*totals["threshold_writes"])+
                     totals["threshold_writes"]+.5*shot)/1000
            payload=db.db.execute("SELECT COALESCE(SUM(length(payload)),0) FROM shots WHERE scan>=? AND scan<?",
                                   (group+"/",group+"/\uffff")).fetchone()[0]
            records.append(dict(name=group,amplitude_mv=round(amp["requested_voltage_step_v"]*1000),
                 n=int(len(f["profile_complete"])),physical=physical,strict_both=strict,states=structure,
                 sides_with_complete_bracket=[int(x) for x in (f["complete"]==1).sum(1)],
                 strict_sides=[int(x) for x in f["levels_reliable"].sum(1)] if full else None,
                 descriptive_sides_only=int(np.sum(np.isfinite(f["descriptive_v50_mv"])&~f["levels_reliable"].astype(bool))) if full else None,
                 profile_both_without_bg=int((f["complete"]==1).all(0).sum()),
                 bg_high=int(f["background_high_at_transition"].sum()),
                 bg_valid=int(f["background_valid"].sum()),
                 missing_plateau_per_side=[int(x) for x in (~np.isfinite(f["plateau"])).sum(1)],
                 plateau_without_crossing_per_side=[int(x) for x in (np.isfinite(f["plateau"])&(f["complete"]!=1)).sum(1)],
                 v04_low_global_coverage=(int(np.min(f["real_signal_points"])),int(np.max(f["real_signal_points"]))) if not full else None,
                 detail_mode=dict(Counter(f["detail_mode"].tolist())) if full else {},
                 reasons=dict(Counter(f["reason"].ravel().tolist())) if full else {},
                 bytes_payload=payload,shot_by_stage=dict(by_role),pixel_by_stage=dict(by_role_px),
                 estimated_s=seconds,cshot_physical=shot/physical if physical else None,
                 cpixel_physical=reads/physical if physical else None,cshot_strict=shot/strict if strict else None,
                 cpixel_strict=reads/strict if strict else None,**totals))
    sessions=[read_json(p) for p in (path/"timing/sessions").glob("*.json")]
    return dict(campaign=path.name,software=read_json(path/"metadata/campaign.json")["software_version"],
                sqlite_bytes=raw.stat().st_size,seconds=duration,rows=records,rss_mib=rss_mib(),
                analysis_and_export_bound_s=max(0.,duration-sum(s["started_elapsed_s"] for s in sessions))
                if duration is not None else None,sessions=sessions)


def export(path,dest):
    voltage=read_json(path/"metadata/voltages.json")
    with Store(path/"raw/campaign.sqlite",read_only=True,frozen=True) as db:
        docs=dict(db.scan_docs())
        for key in db.names("scurve_state/"):
            md,f=db.get(key)
            group=key.removeprefix("scurve_state/")
            out=dict(f)
            names=[]
            for stage in ("search","noise_probe","sig","sig_extension","bg_sparse"):
                name=group+"/"+stage
                if name not in docs:
                    continue
                original=load_profile(db,name,docs[name],voltage[md["mode"][0]]["mv"])
                names.append(stage)
                out.update({stage+"_codes":original.codes,stage+"_voltage":original.voltage,
                           stage+"_counts":original.counts,stage+"_origin":original.origin,stage+"_saturated":original.saturated})
            pulse=db.get(group.split("/q")[0])[0]["pulses"][md["amplitude"]]
            mv=round(pulse["requested_voltage_step_v"]*1000)
            np.savez_compressed(dest/f"emulator_{mv}_mv.npz",**out)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--variants",nargs="*",choices=RUNS,default=list(RUNS))
    args=parser.parse_args()
    root=args.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    MGPDClient.connect=reject
    results={}
    if args.baseline:
        p=args.baseline.resolve()
        report=json.loads((p/"benchmark_v04.json").read_text())
        results["v04_archive_reproduced"]=quantify(Path(report["path"]),report["seconds"])
    limits=replace(Limits(),pixels=Limits().pixels[:32],report_interval_s=200.)
    for variant in args.variants:
        where=root/variant
        where.mkdir(exist_ok=True,parents=True)
        settings=Settings(results_dir=str(where),single_comparator="CMP_B",generate_plots=False,
                          export_analysis_archive=False,enable_live_gui=False,preview_every=0,**RUNS[variant])
        adapter=CleanEmulator(prepare(settings,limits),settings,limits)
        start=perf_counter()
        with (where/"progress.log").open("w") as log,redirect_stdout(log):
            path=run_scurves(config=settings,limits=limits,backend=adapter,currents=(600,))
        elapsed=perf_counter()-start
        results[variant]=quantify(path,elapsed)
        if variant=="v05_auto":
            export(path,root)
        print(variant,[(r["amplitude_mv"],r["physical"],r["strict_both"],r["get_shot"],r["get_pixel"])
                       for r in results[variant]["rows"]],flush=True)
    (root/"scurve_benchmarks.json").write_text(json.dumps(results,indent=2)+"\n")
    flat=[]
    for case,data in results.items():
        for row in data["rows"]:
            flat.append(dict(variant=case,campaign_software=data["software"],**row))
    pd.DataFrame(flat).to_csv(root/"scurve_benchmarks.csv",index=False)


if __name__=="__main__":
    main()
