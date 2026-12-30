from dataclasses import replace
from pathlib import Path
from calibration_campaign.settings import Settings,Limits,prepare
from calibration_campaign.backend import Emulator
from calibration_campaign.campaign import execute
from calibration_campaign.storage import Store,read_json
cfg=replace(Settings.from_user(),results_dir="/tmp/kpx_v8_resume_check",generate_plots=False,
            export_analysis_archive=False,enable_live_gui=False,
            comparators=("CMP_D",),current_codes=(300,),reference_global_code_min=541,reference_global_code_max=610,
            min_free_mib=0)
l=Limits(pixels=((16,0),(17,0),(16,4),(17,4)),globals=tuple(range(541,611)),trims=tuple(range(32)),
         pilot_points=34,query_points=42,verify_points=45,signal_points=36,report_interval_s=200)
emu=Emulator(prepare(cfg,l),cfg,l,interrupt=40)
try:
 execute("statistical",config=cfg,backend=emu,limits=l)
except ConnectionError: pass
else: raise AssertionError("Expected interruption")
root=Path(cfg.results_dir)
path=next((root/"campaigns").iterdir())
assert read_json(path/"metadata"/"campaign.json")["acquisition_status"]=="interrupted"
ref=next(root.glob("references/**/*.sqlite"))
with Store(ref,read_only=True) as db:
 before={(s,g,r):bytes(f.count) for s,d in db.scan_docs() for g,r,f in db.frames(s)}
assert before
emu2=Emulator(prepare(cfg,l),cfg,l)
result=execute("statistical",config=cfg,backend=emu2,limits=l,resume_from=path)
assert result==path
with Store(ref,read_only=True) as db:
 for (s,g,r),val in before.items():
  assert bytes(db.frame(s,g,r).count)==val
assert read_json(path/"metadata"/"campaign.json")["acquisition_status"]=="complete"
print("PASS resume same campaign, unchanged previously saved logical shots:",len(before))
