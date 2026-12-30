from dataclasses import replace
from pathlib import Path
import tempfile
from calibration_campaign.settings import Settings,Limits,prepare
from calibration_campaign.backend import Emulator
from calibration_campaign.campaign import execute
from calibration_campaign.storage import Store, read_json
base=replace(Settings.from_user(),generate_plots=False,export_analysis_archive=False,enable_live_gui=False,
             model_mode="both",comparators=("CMP_D",),current_codes=(300,),results_dir="/tmp/kpx_v8_synthetic_both",
             reference_global_code_min=541,reference_global_code_max=610,
             reference_trim_code_min=0,reference_trim_code_max=31,min_free_mib=0)
lim=Limits(pixels=((16,0),(17,0),(16,4),(17,4)),globals=tuple(range(541,611)),trims=tuple(range(32)),pilot_points=34,query_points=42,verify_points=45,signal_points=36,report_interval_s=200)
emu=Emulator(prepare(base,lim),base,lim)
p=execute("statistical",config=base,backend=emu,limits=lim)
d=read_json(p/"metadata"/"campaign.json")
print("RESULT",p,d["acquisition_status"],d["analysis_status"],d["progress_stages"])
with Store(p/"raw"/"campaign.sqlite",read_only=True) as db:
 print("TRACES",db.names("trace/"),"MAPS",db.names("map/"))
 assert any("/live/" in n for n in db.names("trace/")) and any("/offline/" in n for n in db.names("trace/"))
 assert any("/replay_" in n for n in db.names("map/"))
 assert any(db.get(n)[0].get("calibration_origin")=="REPLAY" for n in db.names("map/"))
 assert any(db.names("verify_map/"))
assert d["software_version"]=="v8.3" and d["acquisition_status"]=="complete"
