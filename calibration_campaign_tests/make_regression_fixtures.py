"""Generate compact regression artifacts from the unchanged v09 release."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import pandas as pd

import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("v09_directory",type=Path)
parser.add_argument("output_directory",type=Path)
args = parser.parse_args()
REL = args.v09_directory.resolve()
DST = args.output_directory.resolve()
DST.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(REL/"src"))
from threshold_policy import Controller, Posterior, empty, nn_forecast
from ranking import proposals

frame=pd.read_csv(REL/"data/noise.csv.gz").sort_values(["global_code","pixel","trim"])
assert len(frame)==212992
np.savez_compressed(DST/"maj_v09.npz",
    mean=frame.mean_count.to_numpy().reshape(13,512,32).transpose(1,2,0),
    sat=frame.repeat_count_saturated.to_numpy("uint8").reshape(13,512,32).transpose(1,2,0),
    sem=frame.sem_count.to_numpy().reshape(13,512,32).transpose(1,2,0),
    global_codes=np.unique(frame.global_code),volts=frame.drop_duplicates("global_code").voltage_mV,
    noise_sha256=hashlib.sha256((REL/"data/noise.csv.gz").read_bytes()).hexdigest())

r=Controller()
ci=np.repeat(np.arange(6),3)
target=np.tile(np.array([0.,-2.,2.]),6)
z=empty(len(ci),ci,target)
post=Posterior(r.ctx.source,ci,"local_v05")
rng=np.random.default_rng(9542)
m=len(ci)
result={}
idx=np.arange(m)
for step,c in enumerate((16,24,17,5)):
    values=rng.normal(-3,4,(m,))
    values[(idx+step)%5==0]=np.nan
    unc=.15+idx*.02
    status=np.where(np.isfinite(values),1,np.where((idx+step)%3==0,7,5))
    post.update(idx,np.full(m,c),values,status,unc)
    z.y[:,c]=values;z.paid[:,c]=True;z.status[:,c]=status;z.unc[:,c]=unc
    result.update({f"y{step}":values, f"status{step}":status, f"unc{step}":unc})
for tol in (0.5,2.0,5.0):
    for name in ("mlp64_32","physics_res"):
        f=nn_forecast(r.ctx.nets[name,"standard"],z,tol)
        result.update({f"{name}_{tol}_{k}":v for k,v in vars(f).items()})
    for method in ("stat","stat_distance","mlp","physics","direct","pair"):
        for round_id in (2,4):
            result[f"{method}_{tol}_{round_id}"]=r.candidate(method,z,post,tol,round_id)
P=proposals(z,post,r.ctx,idx)
result.update(ci=ci,target=target,proposal=P.code,features=P.features,stats=post.forecast().mu)
# Probe the heads with an explicit paid mask as well. v09's controller passes
# the accepted mask; direct network callers can distinguish an attempted miss.
for name in ("mlp64_32","physics_res"):
    f=r.ctx.nets[name,"standard"].predict(z.y,z.paid,ci,target,2.)
    result.update({f"{name}_explicit_paid_{k}":v for k,v in vars(f).items()})
np.savez_compressed(DST/"inference_v09.npz",**result)
