"""Read-only comparison of four exposure policies on a recorded fixed reference."""

import argparse
import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

from .reference import assess_frame
from .scans import FIT_OK, Profile, load_profile, noise_features
from .storage import Store, read_json, sha256, write_json


class HistoricalView:
    """Expose the paid repeat only if permitted by the chosen historical view."""

    def __init__(self, store, lower=400, upper=750, adaptive=True):
        self.lower,self.upper,self.adaptive=lower,upper,adaptive
        self.first=lru_cache(maxsize=256)(store.frame)

    def exposed(self, name, trim, code, repeat):
        if not self.lower<=code<=self.upper:
            return False
        if not self.adaptive or repeat==0:
            return True
        if repeat>1:
            return False
        saved=self.first(name,code,0)
        return saved is not None and assess_frame(saved)["reference_frame_status"]!="zero"


def study(source, campaign, output):
    output.mkdir(parents=True,exist_ok=False)
    meta=read_json(campaign/"metadata"/"voltages.json")
    rows=[]
    with Store(source,read_only=True,frozen=True) as db:
        seal=db.get("seal")
        if seal is None or seal[0]["compatibility"].get("reference_protocol",{}).get("policy")=="adaptive_nonzero":
            raise ValueError("Для сравнения четырех политик нужен запечатанный эталон с фиксированными повторами")
        comp=seal[0]["compatibility"]["comparator"]
        voltage=np.asarray(meta[comp]["mv"],dtype=float)
        for name,doc in db.scan_docs():
            if not name.startswith("full/"):
                continue
            num=int(name.split("/")[-1])
            profile=load_profile(db,name,doc,voltage)
            if profile.counts.shape[1]<2:
                raise ValueError("В исходном эталоне требуются сохраненные первые два наблюдения")
            first=profile.counts[:,0]
            accepted=((first>0)|profile.saturated[:,0]).any(1) | ~np.isfinite(first).all(1)
            native=np.ones(len(profile.codes),bool)
            band=(400<=profile.codes)&(profile.codes<=750)
            base=None
            for label,mask,adaptive in (("full_fixed",native,False),("band_fixed",band,False),
                                        ("full_adaptive",native,True),("band_adaptive",band,True)):
                if not mask.any():
                    continue
                count=profile.counts[mask,:2].copy()
                sat=profile.saturated[mask,:2].copy()
                hide = ~accepted[mask] if adaptive else np.zeros(int(mask.sum()),bool)
                count[hide,1]=np.nan
                sat[hide,1]=False
                fit=noise_features(Profile(profile.codes[mask],profile.voltage[mask],count,sat))
                if base is None:
                    base=fit
                diff=fit["center"]-base["center"]
                rows.append(dict(num=num,policy=label,observed_points=int(mask.sum()),
                    simulated_exposures=2*int(mask.sum())-int(hide.sum()),skipped_second=int(hide.sum()),
                    response=int(((count>0)|sat).any(axis=(0,1)).sum()),
                    available=int(np.isfinite(fit["center"]).sum()),strict=int((fit["status"]==FIT_OK).sum()),
                    comparable_centers=int(np.isfinite(diff).sum()),
                    center_median_absolute_error_mv=float(np.nanmedian(abs(diff))) if np.isfinite(diff).any() else None))
    with (output/"coverage.csv").open("w",newline="",encoding="utf-8") as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    write_json(output/"source.json",dict(source_sha256=sha256(source),kind="retrospective",
               input_shots=seal[0]["n_shots"],physical_exposures_from_study=0,comparator=comp))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference",type=Path,required=True)
    parser.add_argument("--campaign",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    study(args.reference,args.campaign,args.output)


if __name__=="__main__":
    main()
