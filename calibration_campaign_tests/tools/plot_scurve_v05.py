"""Plot primary observations, planned intervals and identified crossing levels."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration_campaign.adaptive_scurve import side_features
from calibration_campaign.scurve_estimation import observations


COLORS={"search":"#314b67","noise_probe":"#ad6e27","sig":"#00797e","sig_extension":"#00797e","bg_sparse":"#8b4e87"}


def box(axis,data,k,text):
    n=np.load(data,allow_pickle=False) if isinstance(data,Path) else data
    selected=[]
    for key,label,marker in (("search","Грубый поиск","s"),("noise_probe","Поиск шума","^"),
                            ("sig","Подробные отсчеты","."),("sig_extension","Расширение","."),
                            ("bg_sparse","Фон","x")):
        if key+"_codes" not in n:
            continue
        g=n[key+"_codes"]
        y=n[key+"_counts"][:,:,k]
        for r in range(y.shape[1]):
            good=np.isfinite(y[:,r])
            if good.any():
                extra=key in ("sig","sig_extension") and r>=2
                axis.scatter(g[good],y[good,r],marker="D" if extra else marker,
                             color="#be3b21" if extra else COLORS[key],s=22 if extra else 12,alpha=.72,
                             label=("Дополнительный повтор" if r==2 else None) if extra else label if r==0 else None)
                if key in ("sig","sig_extension"):
                    selected.extend(g[good&(y[:,r]>0)])
    for i,(lo,hi) in enumerate(n["intervals"][k]):
        if lo>=0:
            axis.axvspan(lo,hi,color="#8bd2d0",alpha=.15,label="Подробный интервал" if i==0 else None)
    g=n["search_codes"]
    anchors=np.isin(g,n["anchor_codes"][k])&np.isfinite(n["search_counts"][:,0,k])
    if anchors.any():
        axis.scatter(g[anchors],n["search_counts"][anchors,0,k],facecolors="none",edgecolors="#be3b21",s=42,
                     label="Опоры грубой сетки",zorder=4)
    if "sig_voltage" in n:
        for name,style in (("v10_mv",":"),("v50_mv","--"),("v90_mv",":")):
            for i,v in enumerate(n[name][:,k]):
                if not np.isfinite(v):
                    continue
                lo,hi=n["g_transition_lo"][i,k],n["g_transition_hi"][i,k]
                codes=n["sig_codes"]
                lut=n["sig_voltage"]
                local=np.flatnonzero((codes>=lo)&(codes<=hi)&np.isfinite(lut))
                if not len(local):
                    continue
                order=local[np.argsort(lut[local],kind="stable")]
                axis.axvline(np.interp(v,lut[order],codes[order]),ls=style,
                             color="#7e5a1a",lw=.8,label="Интерполяция V10/V50/V90" if name=="v50_mv" and i==0 else None)
    if selected:
        lo,hi=min(selected),max(selected)
        axis.set_xlim(hi+max(8,(hi-lo)*.10),lo-max(8,(hi-lo)*.10))
    axis.set(title=text,xlabel="Глобальный код G",ylabel="Счет, событий")
    axis.grid(alpha=.21)
    axis.legend(loc="best",frameon=False,fontsize=8)
    if isinstance(data,Path):
        n.close()


def estimator_summary(folder):
    result=[]
    for a in (80,40,20):
        with np.load(folder/f"emulator_{a}_mv.npz",allow_pickle=False) as n:
            y=n["sig_counts"].copy()
            sat=n["sig_saturated"].copy()
            if "sig_extension_counts" in n:
                ext=n["sig_extension_counts"]
                y=np.where(np.isfinite(ext),ext,y)
                sat|=n["sig_extension_saturated"]
            mean,counts,_=observations(y,sat)
            v=n["sig_voltage"]
            old=np.zeros(n["v50_mv"].shape)+np.nan
            for j,c in enumerate(n["noise_center"]):
                for i,p in enumerate((-1,1)):
                    old[i,j]=side_features(n["sig_codes"],v,mean[:,j],c,p,counts[:,j])["v50_mv"]
            strict=n["v50_mv"]
            raw=n["raw_v50_mv"]
            p=abs(strict-old)
            delta=abs(strict-raw)
            result.append(dict(amplitude_mv=a,old_estimator_with_same_detail=int(np.isfinite(old).sum()),
                raw_crossing_with_new_brackets=int(np.isfinite(raw).sum()),v05_strict=int(np.isfinite(strict).sum()),
                paired_old_new=int(np.isfinite(p).sum()),old_vs_new_median_mv=float(np.nanmedian(p)) if np.isfinite(p).any() else None,
                old_vs_new_max_mv=float(np.nanmax(p)) if np.isfinite(p).any() else None,
                paired_raw_and_isotonic=int(np.isfinite(delta).sum()),
                raw_vs_isotonic_max_mv=float(np.nanmax(delta)) if np.isfinite(delta).any() else None))
    return result


def save(fig,path):
    fig.savefig(path,dpi=400,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("benchmarks",type=Path)
    p.add_argument("synthetic",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    a.output.mkdir(exist_ok=True,parents=True)
    plt.rcParams.update({"font.family":"serif","font.size":11})
    plt.rcParams["font.serif"]=["Times New Roman","Liberation Serif","DejaVu Serif"]
    fig,ax=plt.subplots(1,3,figsize=(14.5,4.2),layout="constrained")
    for i,mv in enumerate((80,40,20)):
        with np.load(a.benchmarks/f"emulator_{mv}_mv.npz",allow_pickle=False) as n:
            candidates=np.flatnonzero(n["profile_complete"] if mv==80 else n["physical_complete"]&~n["profile_complete"])
            pix=int(candidates[0]) if len(candidates) else 0
            titles={80:"80 мВ, оба перехода подтверждены",40:"40 мВ, узкие плато",20:"20 мВ, перекрытие областей"}
            box(ax[i],n,pix,titles[mv])
    save(fig,a.output/"KPX_Scurve_Amplitudes_v05.png")
    fig,ax=plt.subplots(2,2,figsize=(10.8,7.6),layout="constrained")
    cases=( ("missed_transitions","Грубая сетка пропустила фронт"),
            ("missed_noise","Грубая сетка пропустила максимум"),
            ("addressed_repeats","Адресные третий и четвертый отсчеты"),
            ("unresolved_overlap","Измеренная форма без строгого V50"))
    for area,(tag,title) in zip(ax.ravel(),cases):
        box(area,a.synthetic/(tag+".npz"),0,title)
    save(fig,a.output/"KPX_Scurve_Boundary_Cases_v05.png")
    data=json.loads((a.benchmarks/"scurve_benchmarks.json").read_text())
    x=np.arange(3)
    fig,ax=plt.subplots(1,3,figsize=(12,3.8),layout="constrained")
    for i,tag in enumerate(("v04_archive_reproduced","v05_auto")):
        rows=data[tag]["rows"]
        for axis,key,title in zip(ax,("get_shot","get_pixel","strict_both"),
              ("Экспозиции", "Пиксельные чтения", "Подтверждены обе стороны")):
            axis.bar(x+(-.17 if i==0 else .17),[r[key] for r in rows],.32,
                     color="#5b7088" if i==0 else "#008786",label="v04" if i==0 else "v05")
            axis.set_xticks(x,(80,40,20))
            axis.set(xlabel="Амплитуда, мВ",ylabel=title)
            axis.grid(alpha=.22,axis="y")
    ax[0].legend(frameon=False)
    save(fig,a.output/"KPX_Scurve_Comparison_v05.png")
    (a.output/"estimator_comparison_v05.json").write_text(json.dumps(estimator_summary(a.benchmarks),indent=2)+"\n")


if __name__=="__main__":
    main()
