"""Portable derived evidence, optionally sampled raw counts, without changing source.
Every package is independently readable. Oversized files are split with offsets
and hashes in the package manifest; local raw database is never deleted.
"""
import argparse, csv, gzip, hashlib, json, shutil, tempfile
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from calibration_campaign.storage import Store, read_json
from calibration_campaign.observations import read_slots

FOLDERS=("metadata","metrics","features","maps","scurves","timing","diagnostics","joint","figures")
def sha(p):
    h=hashlib.sha256()
    with p.open("rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
    return h.hexdigest()

def sample(src,out):
    path=src/"raw"/"campaign.sqlite"
    if not path.is_file(): return False
    with Store(path,read_only=True,frozen=True) as db, gzip.open(out,"wt",encoding="utf-8",newline="") as g:
        w=csv.writer(g);w.writerow(["scan","global_code","repeat","logical_pixel_index","count","raw","flags"])
        for name,doc in db.scan_docs():
            keys=db.present(name)
            codes=sorted({x for x,r in keys if r==0})
            if not codes: continue
            n=len(doc["pixel_indices"])
            chosen={codes[0],codes[len(codes)//2],codes[-1]}
            for code in sorted(chosen):
                for repeat in range(2):
                    f=db.frame(name,code,repeat)
                    if f is None: continue
                    slots=read_slots(f.details,n) if len(f.count)!=n else range(n)
                    for slot,y,raw,flag in zip(slots,f.count,f.raw,f.flags):
                        w.writerow([name,code,repeat,doc["pixel_indices"][slot],int(y),int(raw),int(flag)])
    return True

def package(src,out,max_mib=480,raw_sample=False):
    src=Path(src).resolve();out=Path(out).resolve()
    if src==out or src in out.parents: raise ValueError("Choose destination outside original campaign")
    if not read_json(src/"metadata"/"campaign.json"): raise FileNotFoundError("Campaign manifest missing")
    if not 8<=max_mib<=480: raise ValueError("max-mib must be 8..480")
    out.mkdir(parents=True,exist_ok=True)
    if list(out.glob("evidence_*.zip")) or (out/"manifest.json").exists():
        raise FileExistsError("Choose an empty export directory")
    capacity=max_mib*1024**2-1024**2  # leave headroom for ZIP metadata
    with tempfile.TemporaryDirectory() as work:
        work=Path(work)
        entries=[(f,f.relative_to(src).as_posix()) for folder in FOLDERS
                 for f in (src/folder).rglob("*") if f.is_file() and not f.is_symlink() and f.suffix not in (".tmp",".sqlite",".wal",".shm")]
        sampled=raw_sample and sample(src,work/"raw_sample.csv.gz")
        if sampled: entries.append((work/"raw_sample.csv.gz","evidence/raw_sample.csv.gz"))
        # Independent ZIP parts and an external single manifest.
        files=[]; part=0; used=0; z=None
        def put(f,name,offset=None,original=None):
            nonlocal part,used,z
            size=f.stat().st_size
            if z is None or used+size>capacity:
                if z: z.close()
                part+=1;used=0
                z=ZipFile(out/f"evidence_{part:03d}.zip","w",ZIP_DEFLATED,compresslevel=5)
            z.write(f,name);used+=size
            files.append(dict(path=name,part=part,bytes=size,sha256=sha(f),original_path=original,offset=offset))
        try:
            for f,name in entries:
                if f.stat().st_size<=capacity: put(f,name)
                else:
                    with f.open("rb") as stream:
                        offset=0
                        while True:
                            temp=work/"chunk";length=0
                            with temp.open("wb") as target:
                                while length<capacity:
                                    block=stream.read(min(8*1024**2,capacity-length))
                                    if not block: break
                                    target.write(block);length+=len(block)
                            if not length: break
                            put(temp,f"chunks/{name}.offset-{offset:012d}",offset,name)
                            offset+=length
        finally:
            if z: z.close()
        manifest=dict(campaign=src.name,raw_database_included=False,raw_sample_included=bool(sampled),
                      raw_exists=(src/"raw"/"campaign.sqlite").is_file(),files=files,
                      packages=[dict(file=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in sorted(out.glob("evidence_*.zip"))],
                      limitations="Derived data and sampled primary observations do not replace the complete SQLite; full reanalysis requires original raw/reference databases.")
        (out/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"{part} ZIP part(s), manifest: {out/'manifest.json'}")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__); p.add_argument("campaign");p.add_argument("--out",required=True)
    p.add_argument("--max-mib",type=int,default=480);p.add_argument("--sample-raw",action="store_true")
    a=p.parse_args();package(a.campaign,a.out,a.max_mib,a.sample_raw)
