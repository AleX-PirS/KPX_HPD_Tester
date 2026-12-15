"""Recompute the archived v06.6 fixed-CFG QUICK benchmark from raw frames."""

import argparse
import json
from hashlib import sha256
from pathlib import Path
from statistics import median, stdev, mean

import numpy as np

from mgpd_direct.engine import PhysicalFrame
from mgpd_direct.matrix import WINDOWS


def inspect(folder):
    folder=Path(folder)
    report=json.loads((folder/"comparison.json").read_text(encoding="utf-8"))
    active=tuple(map(tuple,report["active_pixels"]))
    rows=[json.loads(line) for line in (folder/"frames.jsonl").read_text(encoding="utf-8").splitlines()]
    result={}
    maps={}
    for label in ("LEGACY_A1","DIRECT_COMPAT","DIRECT_FAST","LEGACY_A2"):
        selected=[row for row in rows if row["block"]==label]
        relative=[Path(row["file"].replace(chr(92),"/")) for row in selected]
        if any(p.is_absolute() or ".." in p.parts or ":" in p.parts[0] for p in relative):
            raise ValueError("invalid frame path")
        frames=[PhysicalFrame.load(folder/p) for p in relative]
        elapsed=[frame.metadata["elapsed_s"]*1000 for frame in frames]
        computed=np.asarray([[f.count(WINDOWS["CD"],r,c)[0] or 0
                              for r,c in active] for f in frames],dtype=float)
        invalid=sum(sum(f.count(ch,r,c)[0] is None for r,c in active)
                    for f in frames for ch in WINDOWS.values())
        for row,frame in zip(selected,frames):
            for name,ch in WINDOWS.items():
                samples=[frame.count(ch,r,c)[0] for r,c in active]
                saved=row["counts"][name]
                if (saved["total"]!=sum(x or 0 for x in samples)
                    or saved["positive"]!=sum(x is not None and x>0 for x in samples)
                    or saved["invalid"]!=sum(x is None for x in samples)):
                    raise ValueError(f"{label}.{name}: data and summary disagree")
        terms={}
        for frame in frames:
            meta=frame.metadata
            for key,seconds in meta.get("timing_s",{}).items():
                terms.setdefault(key,[]).append(seconds*1000)
            for key in ("shot_s","pixel_read_s"):
                if key in meta:
                    terms.setdefault(key,[]).append(meta[key]*1000)
        preparation=folder/label/"preparation.json"
        if preparation.is_file():
            terms["prepare_pixel_image_and_fclk_s"]=[json.loads(preparation.read_text(encoding="utf-8"))["elapsed_s"]*1000]
        if label.startswith("DIRECT"):
            terms["fifo_total_s"]=[sum(f.metadata["timing_s"][k] for k in ("fifo_low_s","fifo_mid_s","fifo_high_s"))*1000
                                  for f in frames]
        stage_ms={key.removesuffix("_s"):dict(samples=samples,median=median(samples),mean=mean(samples),
                  sample_sd=stdev(samples) if len(samples)>1 else None) for key,samples in terms.items()}
        maps[label]=computed.mean(axis=0)
        result[label]=dict(frames=len(frames),elapsed_ms=elapsed,median_ms=median(elapsed),
                           mean_ms=mean(elapsed),sample_sd_ms=stdev(elapsed),
                           mean_cd_total=mean(computed.sum(axis=1)),stage_ms=stage_ms,
                           mean_cd_nonzero_pixels=float((computed>0).sum(axis=1).mean()),invalid=invalid,
                           rearms=sum(f.metadata.get("rearmed",False) for f in frames))
    ref=result["LEGACY_A1"]
    for key in ("DIRECT_COMPAT","DIRECT_FAST","LEGACY_A2"):
        current=result[key]
        current["ratio_vs_legacy_a1"]=ref["median_ms"]/current["median_ms"]
        current["response_delta_pct_vs_legacy_a1"]=100*(current["mean_cd_total"]/ref["mean_cd_total"]-1)
        current["cd_pearson_vs_legacy_a1"]=float(np.corrcoef(maps["LEGACY_A1"],maps[key])[0,1])
    pooled=(maps["LEGACY_A1"]+maps["LEGACY_A2"])/2
    baseline=(ref["mean_cd_total"]+result["LEGACY_A2"]["mean_cd_total"])/2
    for key in ("DIRECT_COMPAT","DIRECT_FAST"):
        q=result[key]
        q["response_delta_pct_vs_pooled_legacy"]=100*(q["mean_cd_total"]/baseline-1)
        q["cd_pearson_vs_pooled_legacy"]=float(np.corrcoef(pooled,maps[key])[0,1])
    traces=list((folder/"direct").glob("*/wire.jsonl"))
    (trace,)=traces
    sticky=0
    for line in trace.read_text(encoding="utf-8").splitlines():
        row=json.loads(line)
        if row["direction"]=="rx" and row["hex"].lower().endswith("0004550b"):
            sticky+=1
    return dict(id=folder.name,frames=sum(q["frames"] for q in result.values()),cfg=report["matrix_sha256"],
                frames_index_sha256=sha256((folder/"frames.jsonl").read_bytes()).hexdigest(),
                active_mifi_coordinates=len(active),blocks=result,sticky_matrix_clear_reads=sticky,
                fast_time_reduction_pct=100*(1-result["DIRECT_FAST"]["median_ms"]/result["DIRECT_COMPAT"]["median_ms"]),
                scope="hardware_fixed_cfg_background_only",speed_reference="LEGACY_A1_median",
                entire_run_s=report.get("elapsed_s"),
                legacy_a2_longest_ms=max(result["LEGACY_A2"]["elapsed_ms"]))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison",type=Path)
    args=parser.parse_args()
    print(json.dumps(inspect(args.comparison),indent=2,ensure_ascii=False,allow_nan=False))
