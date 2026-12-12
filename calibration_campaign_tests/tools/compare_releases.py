"""Generate genuine v01 campaigns and check v02 compatibility in separate processes."""

import argparse
from dataclasses import replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from calibration_campaign import run_analysis, run_fast, run_full_single, run_neural, run_scurves, run_verification
from calibration_campaign.backend import Emulator
from calibration_campaign.campaign import Campaign, read_campaigns
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import Store
from mgpd import MGPDClient


GRID = Limits(pixels=((16,0),(17,0),(16,4),(17,4)),
    globals=tuple(range(541,611)),trims=(0,8,16,20,24,31),pilot_points=34,query_points=42,
    verify_points=45,signal_points=36,report_interval_s=200)
CASES = ("finished_fast","before_scan","inside_repeats","after_map","inside_control",
         "between_stages","partial_reference","finished_reference","neural","signal")


def stop(fn, *args, **kwargs):
    raise AssertionError("Hardware access is forbidden in compatibility test")


def checksums(path):
    return {str(p.relative_to(path)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in path.rglob("*") if p.is_file()}


def shot_digest(path):
    with Store(path/"raw"/"campaign.sqlite",read_only=True) as db:
        return hashlib.sha256(repr(list(db.db.execute(
            "SELECT scan,global_code,repeat,payload,sample_count FROM shots "
            "ORDER BY scan,global_code,repeat"))).encode()).hexdigest()


def generate(root, case):
    MGPDClient.connect = stop
    cfg = Settings(results_dir=str(root),generate_plots=False,export_analysis_archive=False,
                   single_comparator="CMP_B")
    prep = prepare(cfg,GRID)
    resume = case in ("before_scan","inside_repeats","after_map","inside_control",
                      "between_stages","partial_reference")
    fn = run_fast
    kw = {}
    if case in ("finished_reference","partial_reference"):
        fn = run_full_single
        kw["currents"] = (300,)
    if case in ("neural","signal"):
        fn = run_neural if case == "neural" else run_scurves
        kw["currents"] = (300,)
        if case == "signal":
            kw["source_path"] = root.parent/"finished_fast"/"campaigns"/next(
                (root.parent/"finished_fast"/"campaigns").iterdir()).name
    emulator = Emulator(prep,cfg,GRID,interrupt=4 if case=="inside_repeats" else None)
    if not resume:
        return fn(config=cfg,limits=GRID,backend=emulator,**kw)
    stage, store = Campaign.stage, Store.take
    map_fn = Campaign.store_map
    run_count = 0

    def stage_fault(self, name, *args):
        if (case=="before_scan" and name.startswith("fast/")) or (
                case=="between_stages" and name.startswith("current_selection/")):
            raise ConnectionError(case)
        return stage(self,name,*args)

    def store_fault(self, name, code, r, *args, **kwargs):
        nonlocal run_count
        if (case=="inside_control" and name.startswith("verification/")) or (
                case=="partial_reference" and name.startswith("full/")):
            run_count += 1
            if run_count == 5:
                def interrupted():
                    raise ConnectionError(case)
                args = (args[0],interrupted,args[2])
        return store(self,name,code,r,*args,**kwargs)

    def map_fault(self, *args, **kwargs):
        map_fn(self,*args,**kwargs)
        if case=="after_map":
            raise ConnectionError(case)

    try:
        with patch.object(Campaign,"stage",stage_fault), patch.object(Store,"take",store_fault), patch.object(Campaign,"store_map",map_fault):
            fn(config=cfg,limits=GRID,backend=emulator,**kw)
    except ConnectionError:
        pass
    else:
        raise AssertionError(f"Fault did not interrupt {case}")
    return read_campaigns(root)[0][0]


def validate(baseline, root):
    root.mkdir(exist_ok=True,parents=True)
    entry = Path(__file__).resolve()
    for case in CASES:
        case_root = root/case
        log = root/(case+".log")
        with log.open("w") as out:
            subprocess.run([sys.executable,str(entry),str(case_root),"--generate",case],
                           cwd=baseline,env={**os.environ,"PYTHONPATH":str(baseline)},
                           check=True,stdout=out,stderr=subprocess.STDOUT)
    expected = read_campaigns(root/"finished_fast")[0][0]
    expected_reference = read_campaigns(root/"finished_reference")[0][0]
    scientific = ("maps/trim_maps.csv","metrics/accuracy.csv","metrics/paired.csv",
                  "features/noise_results.csv","diagnostics/maj_targets.csv",
                  "timing/trajectory_actions.csv","features/effective_weights.csv","scurves/parameters.csv")
    cases = {}
    for case in CASES:
        case_root = root/case
        path, meta = read_campaigns(case_root)[0]
        cfg = Settings(results_dir=str(root/"reports"),generate_plots=False,
                       export_analysis_archive=False,single_comparator="CMP_B")
        before = checksums(case_root)
        result = run_analysis(config=cfg,source_path=path)
        assert before == checksums(case_root), case
        if meta["acquisition_status"] == "complete":
            for name in scientific:
                assert (result/name).read_bytes() == (path/name).read_bytes(), (case,name)
        else:
            emu = Emulator(prepare(cfg,GRID),cfg,GRID)
            fn, ref = (run_full_single,expected_reference) if case=="partial_reference" else (run_fast,expected)
            kw = dict(currents=(300,)) if case=="partial_reference" else {}
            with Store(path/"raw"/"campaign.sqlite",read_only=True) as db:
                saved = db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]
            resumed = fn(config=cfg,limits=GRID,backend=emu,resume_from=path,**kw)
            assert resumed == path and shot_digest(resumed)==shot_digest(ref),case
            with Store(resumed/"raw"/"campaign.sqlite",read_only=True) as db:
                final = db.db.execute("SELECT COUNT(*) FROM shots").fetchone()[0]
                unused = db.db.execute("SELECT COUNT(*) FROM attempts WHERE status='started'").fetchone()[0]
            assert unused==0
            if case!="partial_reference":
                assert len(emu.calls)==final-saved,(case,len(emu.calls),final,saved)
            else:
                def refs(parent):
                    return sorted(hashlib.sha256(repr(list(db.db.execute(
                        "SELECT scan,global_code,repeat,payload FROM shots ORDER BY scan,global_code,repeat"
                    ))).encode()).hexdigest() for p in (parent/"references").rglob("*.sqlite")
                                  for db in iter_db(p))
                assert refs(case_root) == refs(root/"finished_reference")
            for name in scientific:
                assert (resumed/name).read_bytes() == (ref/name).read_bytes(), (case,name)
        cases[case] = "passed"
    cfg = Settings(results_dir=str(root/"finished_reference"),generate_plots=False,
                   export_analysis_archive=False,single_comparator="CMP_B",reference_policy="require")
    from calibration_campaign.reference import legacy_settings
    cfg = legacy_settings(cfg)
    emu = Emulator(prepare(cfg,GRID),cfg,GRID)
    run_full_single(config=cfg,limits=GRID,backend=emu,currents=(300,))
    assert not emu.calls
    cases["require_v01"] = "passed"
    cfg = replace(cfg,results_dir=str(root/"verification_v02"),reference_policy="reuse")
    emu = Emulator(prepare(cfg,GRID),cfg,GRID)
    verified = run_verification(config=cfg,limits=GRID,backend=emu,currents=(300,),source_path=expected)
    assert (verified/"maps"/"trim_maps.csv").stat().st_size>100
    cases["import_v01_maps"] = "passed"
    cfg = replace(cfg,results_dir=str(root/"scurves_v02"))
    emu = Emulator(prepare(cfg,GRID),cfg,GRID)
    signal = run_scurves(config=cfg,limits=GRID,backend=emu,currents=(300,),source_path=expected)
    assert (signal/"scurves"/"parameters.csv").stat().st_size>100
    with Store(expected/"raw"/"campaign.sqlite",read_only=True) as original, \
            Store(signal/"raw"/"campaign.sqlite",read_only=True) as imported:
        for name in original.names("map/B300/"):
            _, old_arrays = original.get(name)
            _, new_arrays = imported.get(name)
            assert all(old_arrays[key].tobytes()==new_arrays[key].tobytes() for key in old_arrays)
    cases["scurves_with_v01_maps"] = "passed"
    (root/"summary.json").write_text(json.dumps(cases,indent=2)+"\n")
    print(cases)


def iter_db(path):
    with Store(path,read_only=True) as db:
        yield db


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--generate",choices=CASES)
    parser.add_argument("--clean-readouts",action="store_true",help="Disable deterministic decoder faults in the emulator")
    opt = parser.parse_args()
    if opt.generate:
        if opt.clean_readouts:
            from calibration_campaign.backend import INVALID_DECODE, VALID
            acquire=Emulator.acquire
            def consistent_readout(self,*args,**kwargs):
                frame=acquire(self,*args,**kwargs)
                frame.flags[(frame.flags&INVALID_DECODE)!=0]=VALID
                return frame
            Emulator.acquire=consistent_readout
        generate(opt.root,opt.generate)
    else:
        validate(opt.baseline.resolve(),opt.root.resolve())
