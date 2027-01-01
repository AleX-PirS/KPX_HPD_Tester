"""Duration budgets scoped to the workload that produced each sample."""

from pathlib import Path
from statistics import mean, median, stdev

from calibration_campaign.duration_v06 import PLANS, estimate as campaign
from calibration_campaign.storage import read_json, utc, write_json

ROOT=Path(__file__).resolve().parents[1]
COUNTS={"QUICK":(2,3),"STANDARD":(6,12),"EXTENDED":(12,30)}


def describe(values):
    return dict(samples=values,median=median(values),mean=mean(values),
                sample_sd=stdev(values) if len(values)>1 else None)


def estimate(profile, *, include_fast=True, observation=None):
    legacy,direct=COUNTS[profile]
    n=dict(LEGACY=legacy*2,DIRECT_COMPAT=direct,DIRECT_FAST=direct if include_fast else 0)
    archived=read_json(ROOT/"docs"/"evidence"/"HARDWARE_QUICK_v07.json",{})
    observation=observation or archived
    defaults={"LEGACY_A1":[900.,3000.],"LEGACY_A2":[900.,3000.],
              "DIRECT_COMPAT":[128.,350.],"DIRECT_FAST":[128.,350.]}
    sample={}
    bases={}
    for key,fallback in defaults.items():
        incoming=observation.get("blocks",{}).get(key,{}).get("elapsed_ms")
        previous=archived.get("blocks",{}).get(key,{}).get("elapsed_ms")
        sample[key]=incoming or previous or fallback
        bases[key]=observation.get("id") if incoming else archived.get("id") if previous else "planning_default"
    amounts={"LEGACY_A1":legacy,"LEGACY_A2":legacy,"DIRECT_COMPAT":n["DIRECT_COMPAT"],"DIRECT_FAST":n["DIRECT_FAST"]}
    quick={k:v for k,v in sample.items() if k!="LEGACY_A2"}
    quick["LEGACY_A2"]=quick["LEGACY_A1"]
    typical=sum(count*median(quick[key])/1000 for key,count in amounts.items())
    low=sum(count*min(quick[key])/1000 for key,count in amounts.items())
    high=sum(count*max(quick[key])/1000 for key,count in amounts.items())
    tail=(max(sample["LEGACY_A2"])-median(quick["LEGACY_A2"]))/1000
    return dict(legacy=n["LEGACY"],direct_compat=n["DIRECT_COMPAT"],direct_fast=n["DIRECT_FAST"],
                exposures=sum(n.values()),seconds_typical=typical,seconds_low=low,seconds_high=high,
                seconds_with_one_a2_tail=typical+max(0.,tail),
                source="fixed_cfg_background_frame_samples_excluding_setup_and_handoffs",
                basis=observation.get("id"),frame_sample_sources=bases,scientific_speedup=None)


def build(quick, comparison=None):
    science={}
    for mode in (*PLANS,"profiling"):
        plan=campaign(mode)
        science[mode]=dict(plan["backend"]["LEGACY"],planned_exposures=plan["frames"],
                           source="historical_science_projection_at_1100_ms_per_group")
    obs=quick
    if comparison and comparison["status"]=="complete":
        blocks={}
        for key,row in comparison["blocks"].items():
            values=[1000*x for x in row["times_s"]]
            if values:
                blocks[key]=dict(describe(values),elapsed_ms=values)
        obs=dict(id=comparison["run_id"],blocks=blocks)
    return dict(scope="fixed_cfg_background_and_separate_legacy_science_projection",
                fixed_cfg_budgets={p:estimate(p,observation=obs) for p in COUNTS},
                archived_quick=quick,latest_fixed_comparison=comparison,
                legacy_science=science,full_direct_compat=None,full_direct_fast=None,
                scientific_speedup=None,physical_duration_fields_pending=[
                "isolated_matrix_commit","isolated_peripheral_dac_writes","isolated_fclk_switch",
                "recovery_on_hardware","full_campaign_with_v07"])


def update(path,report,stages):
    quick=read_json(ROOT/"docs"/"evidence"/"HARDWARE_QUICK_v07.json")
    comparison=dict(run_id=path.name,utc=utc(),status=report["status"],blocks=report["blocks"],
                    wall_seconds=report["elapsed_s"],stages_s={key:describe(values) for key,values in stages.items()})
    model=build(quick,comparison)
    write_json(path/"performance.json",model)
    write_json(path.parent/"performance_latest.json",model)
    return model
