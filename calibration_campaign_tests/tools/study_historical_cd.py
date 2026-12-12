"""Summarize the available CMP_D nominal noise curves and identify reused data."""

import argparse
import csv
import gzip
from hashlib import sha256
import io
import json
from pathlib import Path
from subprocess import check_output
from zipfile import ZipFile

import numpy as np


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("curves",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("archives",type=Path,nargs="+")
    args=parser.parse_args()
    args.output.mkdir(exist_ok=True,parents=True)
    records=[]
    for p in args.archives:
        with ZipFile(p) as z:
            names=z.namelist()
        name=next(n for n in names if n.endswith("/inputs/noise_reference/metadata.json"))
        meta=check_output(["unzip","-p",str(p),name])
        stats=check_output(["unzip","-p",str(p),name.replace("metadata.json","noise_statistics.csv")])
        doc=json.loads(meta)
        records.append(dict(archive=p.name,source=doc.get("experiment_id"),
                            metadata_sha256=sha256(meta).hexdigest(),
                            noise_statistics_sha256=sha256(stats).hexdigest()))
    payload=check_output(["unzip","-p",str(args.curves),"representative_curves.csv.gz"])
    grouped={}
    with gzip.GzipFile(fileobj=io.BytesIO(payload)) as raw:
        for row in csv.DictReader(io.TextIOWrapper(raw)):
            if row["kind"]!="noise" or row["tag"]!="trim16" or row["phase"]!="anchor":
                continue
            key=row["lsb_code"],row["scan_id"],row["column"],row["row"]
            g,y=int(row["threshold_dac_code"]),float(row["mean_count"])
            if np.isfinite(y):
                grouped.setdefault(key,[]).append((g,y))
    totals={}
    for (lsb,scan,x,y),trace in sorted(grouped.items()):
        bucket=totals.setdefault((lsb,scan),dict(lsb_code=int(lsb),scan_id=scan,available_example_curves=0,
                      full_response_examples=0,band_response_examples=0,maxima_in_band=0))
        bucket["available_example_curves"]+=1
        g,top=max(trace,key=lambda p:p[1])
        if top>0:
            bucket["full_response_examples"]+=1
            bucket["maxima_in_band"]+=400<=g<=750
        bucket["band_response_examples"]+=any(400<=g<=750 and count>0 for g,count in trace)
    (args.output/"historical_cd_coverage.json").write_text(json.dumps(
        dict(shared_noise_reference=records,nominal_trim16_aggregate_examples=list(totals.values()),
             separate_repeats_available_in_export=False),indent=2)+"\n")
    print(len(records),len(totals))


if __name__=="__main__":
    main()
