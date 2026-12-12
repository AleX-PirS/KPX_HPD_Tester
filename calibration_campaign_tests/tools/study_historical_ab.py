"""Reproduce the AB study from separate archived shutter CSVs using Info-ZIP."""

import argparse
from collections import defaultdict
import csv
import io
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile

import numpy as np

from calibration_campaign.scans import Profile, FIT_OK, noise_features


def unpack(archive, name):
    return subprocess.check_output(["unzip","-p",str(archive),name])


def load_pair_tensor(archive, dataset=None):
    with ZipFile(archive) as zip_index:
        names=zip_index.namelist()
    source=dataset or next(name.split("/")[0] for name in names if name.endswith("/raw/measurement_index.csv"))
    comparator=json.loads(unpack(archive,source+"/metadata.json"))["comparator_under_test"]
    raw=unpack(archive,source+"/raw/measurement_index.csv")
    grouped=defaultdict(dict)
    for row in csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))):
        stage=row["stage"]
        if (stage.startswith("trim_") and stage.rsplit("_",1)[1].isdigit() and row["status"]=="complete"
                and row["acquisition_type"]=="background" and row["repeat_index"] in ("0","1")):
            key=int(stage.rsplit("_",1)[1]),int(row["threshold_dac_code"]),row["scan_phase"]
            grouped[key][int(row["repeat_index"])]=row
    selected={}
    for (trim,code,phase),rows in sorted(grouped.items()):
        if set(rows)=={0,1}:
            for repeat,row in rows.items():
                selected[trim,code,repeat]=row
    # Match the order of the file directory entries returned by Info-ZIP.
    index={source+"/raw/"+row["relative_path"]:(key,row) for key,row in selected.items()}
    members=[name for name in names if name in index]
    tensor=np.full((32,1024,2,512),np.nan,dtype=np.float32)
    saturated=np.zeros(tensor.shape,bool)
    present=np.zeros((32,1024),bool)
    exposure=set()
    for offset in range(0,len(members),512):
        batch=members[offset:offset+512]
        with subprocess.Popen(["unzip","-p",str(archive),*batch],stdout=subprocess.PIPE) as stream:
            for path in batch:
                (trim,g,r),row=index[path]
                header=stream.stdout.readline()
                if not header.startswith(b"experiment_id,acquisition_id,"):
                    raise ValueError(f"Unexpected record in {path}")
                names_row=header.decode().strip().split(",")
                columns=[names_row.index(c) for c in ("column","row","selected_count","counter_saturated",
                          "counter_decode_valid","measurement_valid")]
                for j in range(int(row["row_count"])):
                    line=stream.stdout.readline()
                    suffix=line.rsplit(b",",15)[1:]
                    if len(suffix)!=15 or suffix[-2] not in (b"True",b"False") or not suffix[0].isdigit():
                        all_fields=next(csv.reader([line.decode("utf-8")]))
                        x,y,v,s,decoded,valid=[all_fields[i].encode() for i in columns]
                    else:
                        x,y,v,s,decoded,valid=(suffix[i] for i in (0,1,8,9,12,13))
                    if j==0:
                        if line.split(b",",2)[1].decode()!=row["acquisition_id"]:
                            raise ValueError(f"Archive acquisition ID mismatch: {path}")
                        exposure.add(float(next(csv.reader([line.decode()]))[names_row.index("shutter_duration_s")]))
                    pix=int(y)*16+int(x)-16
                    if valid==b"True" and decoded==b"True" and v:
                        tensor[trim,g,r,pix]=int(v)
                        saturated[trim,g,r,pix]=s==b"True"
                present[trim,g]=True
            if stream.wait()!=0:
                raise RuntimeError("Info-ZIP could not read selected shutter frames")
        print(f"Read {min(offset+len(batch),len(members))}/{len(members)} frames",flush=True)
    layout=csv.DictReader(io.StringIO(unpack(archive,source+f"/inputs/calibrations/DAC_{comparator}.csv").decode("utf-8-sig")))
    voltage=np.full(1024,np.nan)
    for row in layout:
        key=next(x for x in row if "code" in x.lower() or x.strip().lower()=="dac")
        val=next(x for x in row if "voltage" in x.lower() or "volt" in x.lower())
        voltage[int(row[key])]=float(row[val])*1000
    return tensor,saturated,present,voltage,sorted(exposure)


def compare(tensor,saturated,present,voltage):
    rows=[]
    modes=("full_fixed","band_fixed","full_adaptive","band_adaptive")
    for trim in range(32):
        if not present[trim].any():
            continue
        row={"num":trim}
        one={}
        response=(tensor[trim,:,0]>0) | saturated[trim,:,0]
        keep_second=response.any(axis=1) | ~np.isfinite(tensor[trim,:,0]).all(axis=1)
        for label in modes:
            area=present[trim].copy()
            if "band" in label:
                area[:400]=area[751:]=False
            g=np.flatnonzero(area)
            if not len(g):
                continue
            counts=tensor[trim,g].copy()
            saturated_obs=saturated[trim,g].copy()
            if "adaptive" in label:
                counts[~keep_second[g],1]=np.nan
                saturated_obs[~keep_second[g],1]=False
            fit=noise_features(Profile(g,voltage[g],counts,saturated_obs))
            with np.errstate(invalid="ignore"):
                n=np.isfinite(counts).sum(axis=1)
                mean=np.divide(np.nansum(counts,axis=1),n,out=np.full(n.shape,np.nan),where=n>0)
            peaks=np.argmax(np.where(np.isfinite(mean),mean,-np.inf),axis=0)
            observed=np.any((counts>0)|saturated_obs,axis=(0,1))
            max_codes=np.where(observed,g[peaks],-1)
            one[label]=(fit,observed,max_codes)
            base=one["full_fixed"]
            delta=fit["center"]-base[0]["center"]
            width=fit["width"]-base[0]["width"]
            amp=fit["amplitude"]-base[0]["amplitude"]
            row.update({f"{label}_{key}":value for key,value in dict(
                unique_g=len(g),exposures=len(g)+int(keep_second[g].sum()) if "adaptive" in label else 2*len(g),
                positive_pixels=int(observed.sum()),matched_maximum_pixels=int(((max_codes==base[2])&observed).sum()),
                valid_centers=int(np.isfinite(fit["center"]).sum()),strict_fit=int((fit["status"]==FIT_OK).sum()),
                matched_center_n=int(np.isfinite(delta).sum()),median_abs_center_delta_mv=med(abs(delta)),
                median_width_delta_mv=med(width),median_amplitude_delta_counts=med(amp)).items()})
        rows.append(row)
    return rows


def med(values):
    return float(np.nanmedian(values)) if np.isfinite(values).any() else None


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--dataset",help="Каталог отдельного эксперимента в архиве")
    options=parser.parse_args()
    options.output.mkdir(exist_ok=True,parents=True)
    tensor,saturated,present,voltage,exposures=load_pair_tensor(options.archive,options.dataset)
    rows=compare(tensor,saturated,present,voltage)
    with (options.output/"historical_ab_coverage.csv").open("w",newline="") as file:
        writer=csv.DictWriter(file,list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    totals={key:sum(row.get(key,0) for row in rows) for key in rows[0] if key.endswith(
        ("pixels","centers","unique_g","exposures","strict_fit"))}
    with (options.output/"historical_ab_totals.json").open("w") as file:
        json.dump(dict(exposures_s=exposures,source=options.archive.name,totals=totals,anchor=next((r for r in rows if r["num"]==16),None)),file,indent=2)


if __name__=="__main__":
    main()
