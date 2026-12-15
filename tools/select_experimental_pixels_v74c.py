import zipfile,json,numpy as np,pandas as pd,hashlib
from pathlib import Path
from mgpd_direct.matrix import unpack_counter,decode_lfsr
import argparse
parser=argparse.ArgumentParser(description='Rebuild the v7.4c experimental pixel reference from the three supplied archives, offline.')
parser.add_argument('archive_directory',type=Path);parser.add_argument('--output',type=Path,default=Path('experimental_pixels_rebuilt.json'))
args=parser.parse_args()
root=args.archive_directory; names=['20261215T172232-86fcd6-v7.2c-cfg.zip','20261215T173033-7a5ea7-v7.2c-cfg.zip'];ps=[];ids=[]
for name in names:
 with zipfile.ZipFile(root/name) as z:
  r=json.loads(z.read('cfg_coordinates/spatial_report.json'));p={};fid={}
  for a in r['pilot']:
   b=z.read(a['frame']+'.frame').split(b'\n',1)[1][:2048];p[a['code']]=np.array([v if v is not None and not s else -1 for v,s in map(decode_lfsr,unpack_counter(b))]).reshape(32,32);fid[a['code']]=a['frame']
  ps.append(p);ids.append(fid)
G=sorted(set(ps[0])&set(ps[1]));a,b=[np.stack([p[g] for g in G]) for p in ps]
with zipfile.ZipFile(root/'analysis_for_chat(3).zip') as z:
 d=pd.read_csv(z.open('features/noise_results.csv'));l=pd.read_csv(z.open('metadata/luts/DAC_CMP_D.csv'))
d=d[(d.comparator=='CMP_D')&(d.bias_code==300)&(d.installed_num==16)&(d.method=='initial')&(d.status_label=='strict_fit')&(d.saturated==0)]
rows=[]
for x in d.itertuples():
 r,c=int(x.row),int(x.column); va,vb=a[:,r,c],b[:,r,c];ia,ib=va.argmax(),vb.argmax();ga,gb=G[ia],G[ib]
 if min(va[ia],vb[ib])<1000 or ga!=gb or not 496<=ga<=524 or min(ia,ib)<1 or max(ia,ib)>=len(G)-1 or min(va.min(),vb.min())<0:continue
 if not all(v[i]>v[i-1] and v[i]>v[i+1] for v,i in [(va,ia),(vb,ib)]):continue
 if max(va[ia],vb[ib])>60000:continue
 old=int(l.iloc[np.argmin(abs(l.voltage_V*1000-x.center_mv))].code)
 rows.append(dict(row=r,column=c,center_code=ga,compat_peak_count=int(va[ia]),fast_peak_count=int(vb[ib]),compat_frame=ids[0][ga],fast_frame=ids[1][gb],historical_center_code=old,historical_center_mv=float(x.center_mv),historical_sigma_mv=float(x.width_mv),historical_r2=float(x.r2)))
sel=[]
for rr in range(4):
 for cc in range(4):
  pool=[x for x in rows if x['row']//8==rr and (x['column']-16)//4==cc]
  if pool:sel.append(max(pool,key=lambda x:(x['historical_r2'],-abs(x['center_code']-509))))
# Fill any empty sector from highest-quality unselected candidates.
for x in sorted(rows,key=lambda x:-x['historical_r2']):
 if len(sel)>=16:break
 if x not in sel:sel.append(x)
sel.sort(key=lambda x:(x['row'],x['column']))
result=dict(source_archives=[dict(name=n,sha256=hashlib.sha256((root/n).read_bytes()).hexdigest()) for n in names],historical_archive='analysis_for_chat(3).zip',historical_archive_sha256=hashlib.sha256((root/'analysis_for_chat(3).zip').read_bytes()).hexdigest(),selection='CMP_D initial strict_fit, NUM=16, bias=300; identical recent sampled maxima, no saturation, spatial stratification; current centers are coarse observed peaks, not exact fits',controls=dict(pol=0,dl=16,exposure_us=10000,bias=300,num=16,gain=4,upper=1023),pixels=sel)
args.output.write_text(json.dumps(result,indent=2)+'\n');print([(x['row'],x['column'],x['center_code']) for x in sel]);print(len(sel),min(x['center_code'] for x in sel)-20,max(x['center_code'] for x in sel)+20)
