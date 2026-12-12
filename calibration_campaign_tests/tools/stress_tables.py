"""Make synthetic 1/6/18-mode table workloads from the model traces of one campaign."""
import argparse
from pathlib import Path

import numpy as np

from calibration_campaign.settings import FULL, PIXELS
from calibration_campaign.storage import Store, read_json, write_json


def materialize(origin, destination, n_modes):
    metadata = read_json(origin/"metadata"/"campaign.json")
    indices = np.arange(len(PIXELS)) % len(metadata["active_pixels"])
    metadata.update(id=destination.name,pixels=PIXELS,active_pixels=PIXELS,masked=[])
    write_json(destination/"metadata"/"campaign.json",metadata)
    write_json(destination/"metadata"/"voltages.json",read_json(origin/"metadata"/"voltages.json"))
    with Store(origin/"raw"/"campaign.sqlite",read_only=True) as src, Store(destination/"raw"/"campaign.sqlite") as db:
        records = [src.get(name) for name in src.names("trace/")]
        for comparator,current in FULL[:n_modes]:
            for meta,trace in records:
                if "status" not in meta:
                    continue
                arrays = {}
                for key,val in trace.items():
                    axis = 1 if key in ("forecasts","forecast_sd","probability","beta","covariance","choices") else 0
                    arrays[key] = np.take(val,indices,axis=axis)
                db.put(f"trace/{comparator[-1]}{current}/{meta['status']}/{meta['method']}",
                       dict(meta,mode=(comparator,current)),**arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("origin",type=Path)
    parser.add_argument("root",type=Path)
    args = parser.parse_args()
    for n in (1,6,18):
        for version in ("v01","v02"):
            materialize(args.origin,args.root/f"{version}_{n}",n)
