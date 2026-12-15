"""Recompute planning anchors from a stopped, paid SQLite pilot, no device access.
Usage: python tools/replay_pilot_v73c.py PATH_TO_PILOT [--output FILE]
"""
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from backend_benchmark.acquire import read_pilot_samples
from backend_benchmark.plan import analyze_pilot, pilot_grid, preflight, refine_pilot_grid, build, budget, PHYSICAL
from calibration_campaign.storage import sha256, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('pilot',type=Path);p.add_argument('--step',type=int,default=16,choices=(8,16));p.add_argument('--output',type=Path)
    args=p.parse_args();common=preflight()[3];grid=pilot_grid(common,args.step)
    samples,_=read_pilot_samples(args.pilot,grid,common)
    anchors,diagnostics=analyze_pilot(samples,common)
    refinement=refine_pilot_grid(common,grid,samples)
    result=dict(origin='offline_reanalysis_of_existing_hardware_data',raw_sha256=sha256(args.pilot/'raw/campaign.sqlite'),
                coarse_frames=len(grid),anchors=anchors,diagnostics=diagnostics,additional_refinement_frames=len(refinement),
                refinement=refinement,provisional_quick_main_frames=budget(build('QUICK',common,anchors,comparison=PHYSICAL[1:]))['frames'],
                note='Refinement frames are planned, not acquired. No hardware commands were issued.')
    if args.output:write_json(args.output,result)
    else:print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
