"""Generate publication-sized charts from archived numeric summaries."""

import argparse
from collections import Counter
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig,path):
    fig.savefig(path,dpi=400,facecolor="white",bbox_inches="tight")
    plt.close(fig)


def study(root,out):
    data=load(root/"ab_replay_v04.json")
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.0),layout="constrained")
    colors=("#1f6482","#267450","#a94d31")
    for color,n in zip(colors,(5,7,10)):
        rows=[r for r in data["rows"] if r["tail"]==n]
        trend=Counter()
        for r in rows:
            trend.update({int(k):v for k,v in r["g_closed"].items()})
        g=np.arange(400,751)
        counts=[trend[x] for x in g]
        ax[0].plot(g,np.cumsum(counts),lw=1.5,color=color,label=f"{n} отсчетов фона")
        ax[1].plot([r["num"] for r in rows],
                   [100*(1-r["reads"]/r["reference_reads"]) for r in rows],
                   "o-",ms=2.8,lw=1.4,color=color,label=f"{n} отсчетов фона")
    ax[0].set(xlabel="Глобальный код G",ylabel="Накопленное число завершений",
              xlim=(460,750),ylim=(0,16400))
    ax[1].set(xlabel="Локальный код NUM",ylabel="Исключенные GET_PIXEL, %",xlim=(0,31))
    ax[0].legend(loc="upper left",frameon=False)
    ax[1].legend(loc="lower right",frameon=False)
    fig.suptitle("Остановка шумового измерения по архиву CMP_B, 1 мс")
    for a in ax:
        a.grid(alpha=.22)
    save(fig,out/"KPX_Adaptive_Study_v04.png")


def comparisons(root,out):
    data=load(root/"benchmarks_v04.json")
    paired={x["scenario"]:x for x in data["paired"]["scenarios"]}
    full=data["fast"]["details"][0]
    fig,ax=plt.subplots(1,2,figsize=(10.5,4.1),layout="constrained")
    x=np.arange(4)
    for counts,ls,offset,label in (([79965,79965,79965,full["get_shot"]],1000,-.17,"Shutter"),
                                  ([40466397,40466397,40466397,full["get_pixel"]],.5e6,.17,
                                   "GET_PIXEL / 500")):
        ax[0].bar(x+offset,np.array(counts)/ls,width=.32,label=label,
                  color="#1f6482" if offset<0 else "#75a065")
    ax[0].set_xticks(x,("v01","v02","v03","v04"))
    ax[0].set_ylabel("Тысячи операций после нормировки")
    ax[0].set_title("Синтетический FAST, 18 режимов")
    ax[0].legend(frameon=False,loc="lower center")
    phases=("all","tile_2x2","tile_4x4","tile_8x8")
    frame=[paired["sig_"+p]["get_shot"] for p in phases]
    read=[paired["sig_"+p]["get_pixel"] for p in phases]
    ax[1].plot(x,frame,"o-",color="#1f6482",lw=2,label="Shutter")
    ax[1].plot(x,read,"s-",color="#75a065",lw=2,label="GET_PIXEL")
    ax[1].set(yscale="log",ylabel="Операции на одну амплитуду",title="Физическая схема инжекции, 128 пикселей")
    ax[1].set_xticks(x,phases)
    ax[1].legend(frameon=False,loc="lower right")
    for a in ax:
        a.grid(alpha=.22,axis="y")
    save(fig,out/"KPX_Performance_v04.png")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("validation",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    matplotlib.rcParams.update({"font.family":"serif","font.serif":["Times New Roman","Liberation Serif","DejaVu Serif"],
                                "font.size":11,"axes.titleweight":"regular"})
    study(args.validation,args.output)
    comparisons(args.validation,args.output)


if __name__=="__main__":
    main()
