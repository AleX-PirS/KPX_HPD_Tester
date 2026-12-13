"""Additional labeled waveforms for S-curve regression and figures."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from calibration_campaign.backend import VALID
from calibration_campaign.settings import Limits
from calibration_campaign.storage import Store
from calibration_campaign_tests.test_v05 import SMALL, TestHeads, raw_shape, scan, setup
from calibration_campaign.scans import load_profile


def run(root, label, pixels, shape=None, fault=None, source=True, centers=None, **options):
    cfg,limits,prep=setup(pixels=pixels,**options)
    dev=TestHeads(pixels,shape,fault)
    start=perf_counter()
    with Store(":memory:") as db:
        profile,info=scan(db,cfg,limits,prep,dev,centers,source=source)
        seconds=perf_counter()-start
        meta=db.get("scurve_state/s")[0]
        if label in ("missed_transitions","missed_noise","addressed_repeats","unresolved_overlap"):
            out=dict(info)
            docs=dict(db.scan_docs())
            for k in ("search","noise_probe","sig","sig_extension","bg_sparse"):
                name="s/"+k
                if name in docs:
                    p=load_profile(db,name,docs[name],prep["voltage"]["CMP_B"])
                    out.update({k+"_codes":p.codes,k+"_voltage":p.voltage,k+"_counts":p.counts,k+"_origin":p.origin})
            np.savez_compressed(root/(label+".npz"),**out)
    return dict(name=label,n=len(pixels),seconds=seconds,shutter=len(dev.calls),get_pixel=sum(len(c[1]) for c in dev.calls),
              separated=int(np.count_nonzero(info["detail_mode"]=="SEPARATED")),physical=int(info["physical_complete"].sum()),
              accepted=int(info["profile_complete"].sum()),totals=meta["totals"],
              plan_reason=info["plan_reason"].tolist()[:4],source="declared_test_waveform")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    args=parser.parse_args()
    root=args.root.resolve()
    root.mkdir(exist_ok=True,parents=True)
    result=[]
    px=Limits().pixels
    for label,options in (("wide_auto",{}),("wide_separated",dict(scurve_detail_strategy="separated",scurve_continuous_fallback=False)),
                          ("wide_continuous",dict(scurve_detail_strategy="continuous")),
                          ("wide_full_read",dict(scurve_individual_pixel_completion=False))):
        result.append(run(root,label,px,**options))
    result.append(run(root,"missed_transitions",SMALL[:1],lambda g,j:raw_shape(g,514,84,width=2.),centers=[514.]))
    result.append(run(root,"missed_noise",SMALL[:1],lambda g,j:raw_shape(g,514,83,sigma=.8,peak=880.),
                      source=False,centers=[514.]))
    result.append(run(root,"unresolved_overlap",SMALL[:1],lambda g,j:raw_shape(g,514,8,width=7,peak=860.,sigma=2.),
                      centers=[514.]))
    def fault(g,j,r,s,c):
        if s and g==516:
            return (120,620,370,380)[min(r-1,3)],VALID
        return c,VALID
    result.append(run(root,"addressed_repeats",SMALL[:1],fault=fault,centers=[512.]))
    (root/"synthetic_validation.json").write_text(json.dumps(result,indent=2)+"\n")
    for r in result:
        print(r["name"],r["shutter"],r["get_pixel"],r["physical"],r["accepted"],r["separated"],flush=True)


if __name__=="__main__":
    main()
