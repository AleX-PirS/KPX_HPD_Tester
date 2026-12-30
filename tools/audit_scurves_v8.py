"""Audit R0/R1 from a local saved campaign. Read only; no hardware imports/calls.
Run from the root with: python tools/audit_scurves_v8.py CAMPAIGN --out OUTPUT
This isolates paired count repeatability and an upper bound on saved shutters;
it does not certify single-repeat strict V05 transition estimates.
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration_campaign.storage import Store, read_json
from calibration_campaign.observations import read_slots
from calibration_campaign.backend import VALID,SATURATED


def audit(campaign,output):
    campaign=Path(campaign).resolve(); output=Path(output).resolve()
    if output==campaign or campaign in output.parents:
        raise ValueError("Choose destination outside the original campaign")
    meta=read_json(campaign/"metadata"/"campaign.json")
    if not meta: raise FileNotFoundError("Campaign metadata required")
    rows=[]
    with Store(campaign/"raw"/"campaign.sqlite",read_only=True,frozen=True) as db:
        for name,doc in db.scan_docs():
            if doc.get("scurve_protocol")!="v05" and not doc.get("role","").startswith("signal"):
                continue
            if not name.endswith(("/sig","/sig_extension")): continue
            n=len(doc["pixel_indices"])
            pairs=[]; raw_differences=[]; zero_disagrees=0; n0=n1=0
            keys=db.present(name)
            for code in sorted({g for g,r in keys}):
                f0=db.frame(name,code,0); f1=db.frame(name,code,1)
                n0+=int(f0 is not None); n1+=int(f1 is not None)
                if f0 is None or f1 is None: continue
                try:
                    a=read_slots(f0.details,n); b=read_slots(f1.details,n)
                except (KeyError,ValueError):
                    if len(f0.count)!=n or len(f1.count)!=n: continue
                    a=b=np.arange(n)
                _,i,j=np.intersect1d(a,b,return_indices=True)
                valid=((f0.flags[i]&VALID)!=0)&((f1.flags[j]&VALID)!=0)&((f0.flags[i]&SATURATED)==0)&((f1.flags[j]&SATURATED)==0)
                c0=f0.count[i[valid]].astype(float); c1=f1.count[j[valid]].astype(float)
                raw_differences.extend(np.abs(c0-c1))
                pairs.extend(np.abs(c0-c1)/np.sqrt(np.maximum(c0+c1,1)))
                zero_disagrees+=int(np.sum((c0==0)!=(c1==0)))
            z=np.asarray(pairs)
            rows.append(dict(scan=name,comparator=doc["mode"][0],bias_code=doc["mode"][1],
                first_shutters=n0,second_shutters=n1,paired_valid_samples=len(z),
                median_abs_count_delta=np.median(raw_differences) if len(z) else None,
                p95_normalized_difference=np.quantile(z,.95) if len(z) else None,
                fraction_above_3_sigma=np.mean(z>3) if len(z) else None,
                zero_disagreements=zero_disagrees,
                max_theoretical_saved_shutters=n1,conclusion="count_pair_audit_only"))
    output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(output/"scurve_repeat_audit.csv",index=False,encoding="utf-8-sig")
    (output/"README.md").write_text(
        "# Retrospective S-curve repeat audit\n\n"
        "The table uses matched valid nonsaturated raw first/second counts. "
        "A missing repeat is not zero. R1 shutter count is an upper bound on possible savings, "
        "not a validated acceleration. The existing strict estimator requires two readings; "
        "single-repeat threshold, width, plateau, background and completeness equivalence remain unverified.\n",
        encoding="utf-8")
    print(f"Scans analyzed: {len(rows)}; {output}")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("campaign"); p.add_argument("--out",required=True)
    a=p.parse_args(); audit(a.campaign,a.out)
