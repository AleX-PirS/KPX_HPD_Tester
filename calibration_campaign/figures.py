"""Scientific plots built from the table outputs of the analyzer."""

from pathlib import Path
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator


CATEGORIES = {
    "01_individual":"01_fast_calibration", "02_spatial":"01_fast_calibration",
    "03_current":"02_current_optimization", "03_dac_range":"03_dac_characterization",
    "05a_transfer_curve":"03_dac_characterization", "05_statistics":"04_statistical_models",
    "06_neural":"05_neural_networks", "06a_neural_pareto":"05_neural_networks", "07_noise":"06_noise_characteristics",
    "08_scurves":"07_scurves", "08a_signal_quality":"07_scurves",
    "09_diagnostics":"08_measurement_resources", "04_algorithms":"09_final_comparison",
}


def build_figures(path,doc,tables):
    path = Path(path)
    output = path/"figures"
    output.mkdir(exist_ok=True)
    data = {n:pd.DataFrame(rows) for n,rows in tables.items() if not isinstance(rows, Path)}
    y = data["features/noise_results.csv"]
    m = data["metrics/accuracy.csv"]
    k = data["features/num_characteristics.csv"]
    r = data["features/reconstruction.csv"]
    weight_file = tables["features/effective_weights.csv"]
    if isinstance(weight_file, Path):
        try:
            with pd.read_csv(weight_file, chunksize=16384) as reader:
                selected = [chunk[chunk.method.eq("stat_distance") & chunk.budget.eq(6)] for chunk in reader]
            weights = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
        except pd.errors.EmptyDataError:
            weights = pd.DataFrame()
    else:
        weights = pd.DataFrame(weight_file)
    sig = data["scurves/profile_examples.csv"]
    sc = data["scurves/parameters.csv"]
    gain = data["scurves/gain.csv"]
    notes = data["diagnostics/maj_targets.csv"]
    p = data["features/noise_profile_examples.csv"]
    pairs = data["metrics/paired.csv"]
    staged = data["timing/operation_totals.csv"]
    suffix = "Синтетические данные эмулятора" if doc["source"]=="emulator" else         f"{doc['mode']} / {doc['id']}"
    if doc["acquisition_status"] != "complete":
        suffix += " / незавершенный набор"
    available = {font.name for font in font_manager.fontManager.ttflist}
    family = "Times New Roman" if "Times New Roman" in available else "DejaVu Sans"
    plt.rcParams.update({"font.family":family,"font.size":10,
                         "axes.spines.right":False,"axes.spines.top":False})
    written = set()

    def save(fig,name):
        fig.text(.01,-.025,suffix,ha="left",va="bottom",fontsize=8,color=".35")
        subfolder = output/CATEGORIES[name]
        subfolder.mkdir(exist_ok=True)
        for ext in ("svg","png"):
            temp = subfolder/f"{name}.tmp.{ext}"
            fig.savefig(temp,dpi=180,bbox_inches="tight")
            target = subfolder/f"{name}.{ext}"
            temp.replace(target)
            written.add(target)
        plt.close(fig)

    if not y.empty and y.accepted_mv.notna().any():
        valid = y[y.accepted_mv.notna()]
        pool = valid.groupby(["comparator","bias_code"],sort=False).size().index
        comp,bias = pool[0]
        mm = valid[valid.comparator.eq(comp)&valid.bias_code.eq(bias)]
        wanted = [s for s in ("initial","maj_original","maj_auto","count2_reserve16","stat_distance","direct")
                  if s in set(mm.method)]
        if not wanted:
            wanted = list(mm.method.unique()[:3])
        colors = plt.get_cmap("tab10")
        fig,(a,b) = plt.subplots(1,2,sharey=True,figsize=(10,4.6),
                                 gridspec_kw={"width_ratios":[4,1]},layout="constrained")
        bins = np.histogram_bin_edges(mm.accepted_mv,bins=32)
        for j,method in enumerate(wanted):
            z = mm[mm.method.eq(method)]
            px = z.row*16+z.column-16
            a.scatter(px,z.accepted_mv,s=8,alpha=.72,label=method,color=colors(j))
            b.hist(z.accepted_mv,bins=bins,histtype="step",orientation="horizontal",color=colors(j))
        a.set(xlabel="Номер физического пикселя",ylabel="Эффективный порог, мВ",
              title=f"{comp}, код тока {bias}")
        a.legend(fontsize=8,loc="best")
        b.set_xlabel("Пиксели")
        save(fig,"01_individual")
        fig,(a,b) = plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
        method = wanted[-1]
        z = mm[mm.method.eq(method)]
        arr = np.full((32,16),np.nan)
        arr[z.row.to_numpy(int),z.column.to_numpy(int)-16] = z.accepted_mv-z.nominal_mv
        pcol = a.imshow(arr,extent=(15.5,31.5,-.5,31.5),origin="lower",cmap="coolwarm")
        fig.colorbar(pcol,ax=a,label="Ошибка от номинальной цели, мВ")
        a.set(xlabel="Столбец",ylabel="Строка",title=method)
        den = len(doc["active_pixels"])
        for method in wanted:
            z = mm[mm.method.eq(method)]
            err = np.sort(abs(z.accepted_mv-z.nominal_mv))
            b.step(np.r_[0,err],np.arange(len(err)+1)/den,where="post",label=method)
        b.set(xlabel="Абсолютная ошибка, мВ",ylabel="Доля активных пикселей",ylim=(0,1.02))
        b.legend(fontsize=8)
        save(fig,"02_spatial")

    if not m.empty and "evaluation" in m:
        actual = m[m.evaluation.eq("independent_control")&m.goal.eq("nominal")]
        if not actual.empty:
            fig,axes = plt.subplots(2,4,figsize=(14,6.6),layout="constrained")
            for c,gg in actual.groupby("comparator",sort=True):
                method = "count2_reserve16" if (gg.method=="count2_reserve16").any() else "initial"
                g = gg[gg.method.eq(method)].sort_values("bias_code")
                for ax,col,label in zip(axes.flat[:6],
                      ("rmse_mv","fraction_2_0","edge_fraction","median_sigma_mv",
                       "invalid_or_unknown_fraction","fraction_pixels_saturated"),
                      ("RMSE, мВ","Доля в 2 мВ","Доля крайних NUM","Медиана σ, мВ",
                       "Доля без результата","Насыщенные пиксели")):
                    if col in g:
                        ax.plot(g.bias_code,g[col],"o-",label=c)
                        ax.set_ylabel(label)
            if not k.empty:
                for c,d in k.groupby("comparator"):
                    g = d.groupby("bias_code")
                    for ax,col,label in zip(axes.flat[6:],
                       ("observed_span_mv","median_neighbor_step_mv"),("Диапазон, мВ","Соседний шаг, мВ")):
                        ag = g[col].agg(["median",lambda x:x.quantile(.25),lambda x:x.quantile(.75)])
                        ax.errorbar(ag.index,ag.iloc[:,0],
                                    [ag.iloc[:,0]-ag.iloc[:,1],ag.iloc[:,2]-ag.iloc[:,0]],
                                    fmt="o-",capsize=3,label=c)
                        ax.set_ylabel(label)
            for ax in axes.flat:
                ax.set_xlabel("Код тока")
                ax.grid(alpha=.22)
            h,l=axes[0,0].get_legend_handles_labels()
            if h:
                axes[0,0].legend(h,l,fontsize=8)
            save(fig,"03_current")
            comp = actual.comparator.iloc[0]
            g = actual[actual.comparator.eq(comp)]
            fig,(a,b,c) = plt.subplots(1,3,figsize=(14,5.2),layout="constrained")
            pivot = g.pivot_table(index="method",columns="bias_code",values="fraction_2_0")
            if len(pivot):
                im = a.imshow(pivot,aspect="auto",cmap="viridis",vmin=0,vmax=1)
                a.set_xticks(np.arange(len(pivot.columns)),pivot.columns)
                a.set_yticks(np.arange(len(pivot.index)),pivot.index,fontsize=8)
                a.set(xlabel="Код тока",title=f"{comp}, доля в 2 мВ")
                fig.colorbar(im,ax=a,label="Доля")
            costs = data["timing/standalone_costs.csv"]
            q = g.merge(costs,on=["comparator","bias_code","method"],how="inner",suffixes=("","_cost"))
            q = q[q.scope.eq("standalone_protocol")]
            qx = q.count_group_exposures if "count_group_exposures" in q else np.zeros(len(q))
            pb = b.scatter(qx,q.rmse_mv,c=q.coverage,vmin=0,vmax=1,cmap="viridis",s=27)
            fig.colorbar(pb,ax=b,label="Покрытие")
            b.set(xlabel="Групповые экспозиции счетного этапа",ylabel="RMSE, мВ")
            if not notes.empty:
                z = notes[notes.comparator.eq(comp)&notes.bias_code.eq(g.bias_code.iloc[0])]
                c.plot(z.voltage_mv,z.positive,"o-")
                win=z[z.chosen]
                c.scatter(win.voltage_mv,win.positive,c="tab:red",marker="s")
            c.set(xlabel="Целевое напряжение, мВ",ylabel="Положительный отклик, пиксели")
            save(fig,"04_algorithms")
        if not r.empty or not k.empty:
            fig,axs = plt.subplots(1,3,figsize=(13,4.6),layout="constrained")
            a,b,c = axs
            if not r.empty:
                mask=r.criterion.eq("common_unqueried")&r.trajectory.eq("offline")
                for method,g in r[mask].groupby("method"):
                    if method in ("mlp","direct","pair","physics"):
                        continue
                    s = g.groupby("budget").rmse_mv.median()
                    a.plot(s.index,s.values,"o-",label=method)
                if a.lines:
                    a.legend(fontsize=7)
            a.set(xlabel="Бюджет запросов",ylabel="RMSE прогноза, мВ")
            if not weights.empty:
                g=weights[(weights.method=="stat_distance")&(weights.budget==6)]
                if not g.empty:
                    b.boxplot([g[f"posterior_b{i}_mv"] for i in range(6)],showfliers=False)
                    b.set_xticks(range(1,7),["b0","b1","b2","b3","b4","b5"])
            b.set(ylabel="Апостериорные коэффициенты, мВ")
            if not k.empty:
                for comp,g in k.groupby("comparator"):
                    counts=g.groupby("bias_code").reversals.median()
                    c.plot(counts.index,counts.values,"o-",label=comp)
                c.legend(fontsize=8)
            c.set(xlabel="Код тока",ylabel="Медиана числа смен знака шага")
            save(fig,"05_statistics")
        if "trajectory" in m and (m.evaluation=="reference_prefix").any():
            h=m[m.evaluation.eq("reference_prefix")&m.trajectory.eq("offline")]
            fig,axs=plt.subplots(1,3,figsize=(14,4.6),layout="constrained")
            for method in ("mlp","physics","direct","pair","stat_distance","binary"):
                zz=h[h.method.eq(method)]
                if zz.empty:
                    continue
                z=zz.groupby("budget")[["rmse_mv","fraction_2_0","coverage","mean_actions"]].median()
                for ax,col,yl in zip(axs,("rmse_mv","fraction_2_0","coverage"),
                                     ("RMSE к цели, мВ","Доля в 2 мВ","Покрытие")):
                    ax.plot(z.index,z[col],"o-",label=method)
                    ax.set(xlabel="Бюджет запросов",ylabel=yl)
                    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            if axs[0].lines:
                axs[0].legend(fontsize=8)
            save(fig,"06_neural")
            if not h.empty:
                fig,(a,b)=plt.subplots(1,2,figsize=(11,4.6),layout="constrained")
                first=h.iloc[0]
                z=h[h.comparator.eq(first.comparator)&h.bias_code.eq(first.bias_code)]
                for method,g in z.groupby("method"):
                    if method not in ("mlp","physics","direct","pair","stat_distance","binary"):
                        continue
                    a.plot(g.mean_actions,g.rmse_mv,"o-",label=method)
                    b.plot(g.mean_actions,g.fraction_2_0,"o-",label=method)
                for ax,column,direction in ((a,"rmse_mv",1),(b,"fraction_2_0",-1)):
                    xy=z[["mean_actions",column]].to_numpy()
                    valid=np.isfinite(xy).all(1)
                    xx,yy=xy[valid].T
                    j=np.lexsort((direction*yy,xx))
                    xx, yy = xx[j], yy[j]
                    if len(xx):
                        before = np.r_[np.inf,np.minimum.accumulate(direction*yy)[:-1]]
                        front = direction*yy < before
                        ax.plot(xx[front],yy[front],":",c="k",alpha=.7,label="Граница Парето")
                    ax.set_xlabel("В среднем оплаченных запросов порога на пиксель")
                a.set_ylabel("RMSE на рабочем покрытии, мВ")
                b.set_ylabel("Доля всех пикселей в 2 мВ")
                b.set_ylim(max(0.,min(z.fraction_2_0)-.05),min(1.02,max(z.fraction_2_0)+.05))
                a.legend(fontsize=8,loc="best")
                fig.suptitle(f"{first.comparator}, код {first.bias_code}, офлайн")
                save(fig,"06a_neural_pareto")
    if not k.empty:
        fig,(a,b)=plt.subplots(1,2,figsize=(10,4.2),layout="constrained")
        for ax,col,yl in zip((a,b),("observed_span_mv","median_neighbor_step_mv"),
                            ("Размах рабочих NUM, мВ","Соседний шаг, мВ")):
            for comp,g in k.groupby("comparator"):
                ag=g.groupby("bias_code")[col]
                median=ag.median()
                ax.errorbar(median.index,median.values,[median-ag.quantile(.25),
                            ag.quantile(.75)-median],fmt="o-",capsize=3,label=comp)
            ax.set(xlabel="Код тока",ylabel=yl)
            ax.legend(fontsize=8)
        save(fig,"03_dac_range")
        first=k.sort_values("reversals",ascending=False,kind="stable").iloc[0]
        slug=first.comparator[-1]+str(first.bias_code)
        ref=path/"features"/f"reference_{slug}.npz"
        idx=doc["active_pixels"].index([int(first.column),int(first.row)])
        with np.load(ref,allow_pickle=False) as t:
            y_full=t["center"][idx]
        fig,ax=plt.subplots(figsize=(8,4.5),layout="constrained")
        ax.plot(np.arange(32),y_full,"o-",label="Полный эталон",c="k")
        for method in ("stat_distance","binary","full","mlp","direct"):
            file=path/"features"/f"trace_{slug}_offline_{method}.npz"
            if file.is_file():
                with np.load(file,allow_pickle=False) as t:
                    if t["forecasts"].size:
                        ax.plot(np.arange(32),t["forecasts"][-1,idx],"--",label=method)
            if method=="stat_distance" and file.is_file():
                with np.load(file,allow_pickle=False) as t:
                    paid=t["paid"][idx]
                    centers=t["center"][idx]
                    ax.scatter(paid[paid>=0],centers[paid>=0],s=32,facecolors="none",
                               edgecolors="tab:blue",label="Оплаченные пороги")
        ax.set(xlabel="Локальный код NUM",ylabel="Эффективный порог, мВ",
               title=f"{first.comparator}, {first.bias_code} / ({first.column}, {first.row})")
        ax.legend(fontsize=8)
        save(fig,"05a_transfer_curve")
    if not p.empty:
        fig,(a,b,c)=plt.subplots(1,3,figsize=(13,4.5),layout="constrained")
        for (cmp,code,j,i),g in p.groupby(["comparator","bias_code","column","row"]):
            if code!=doc.get("nominal_bias_lsb", doc.get("config", {}).get("nominal_bias_lsb", 600)):
                continue
            z=g.sort_values("voltage_mv").dropna(subset=["mean_count"])
            if len(z):
                a.plot(z.voltage_mv,z.mean_count,".-",label=f"{cmp}, ({j},{i})",alpha=.7)
        a.set(xlabel="Измеренные пороговые точки, мВ",ylabel="Шумовой счет")
        if a.lines:
            a.legend(fontsize=7)
        if not y.empty:
            for comp,g in y[y.method.eq("initial")].groupby("comparator"):
                b.hist(g.center_mv.dropna(),bins=20,histtype="step",label=comp)
                c.hist(g.width_mv.dropna(),bins=20,histtype="step",label=comp)
            if b.patches:
                b.legend(fontsize=8)
        b.set(xlabel="Центр, мВ",ylabel="Пиксели")
        c.set(xlabel="Ширина σ, мВ",ylabel="Пиксели")
        save(fig,"07_noise")
    if not sig.empty:
        fig,(a,b,c)=plt.subplots(1,3,figsize=(13.5,4.6),layout="constrained")
        j=sig.iloc[0]
        z=sig[sig.comparator.eq(j.comparator)&sig.bias_code.eq(j.bias_code)&sig.map_key.eq(j.map_key)]
        for amp,g in z.groupby("amplitude_mv"):
            g=g.sort_values("voltage_mv")
            draw=a.plot(g.voltage_mv,g.signal_count.where(g.signal_count>0),".-",label=f"{amp:.1f} мВ")[0]
            a.plot(g.voltage_mv,g.background_count.where(g.background_count>0),":",color=draw.get_color())
            for col in ("signal_count","background_count"):
                zero=g[col].eq(0)
                a.scatter(g.voltage_mv[zero],np.full(int(zero.sum()),.5),marker="v",s=9,color=draw.get_color())
        a.set_yscale("log",nonpositive="mask")
        a.set_ylim(bottom=.4)
        a.text(.02,.02,"▽ = 0 отсчетов",transform=a.transAxes,fontsize=8)
        a.set(xlabel="Глобальный порог, мВ",ylabel="Счет",title="Тестовый сигнал и фон")
        a.legend(fontsize=8)
        if not sc.empty and sc.v50_mv.notna().any():
            for side,g in sc[sc.map_key.eq(j.map_key)].groupby("side"):
                h=g.groupby("applied_mv").v50_mv.median()
                b.plot(h.index,h.values,"o-",label=str(side))
            if b.lines:
                b.legend(title="Сторона пика")
        b.set(xlabel="Тестовое воздействие, мВ",ylabel="Порог 50%, мВ")
        if not gain.empty:
            for side,g in gain.groupby("side"):
                c.hist(g.gain_mv_per_mv.dropna(),bins=24,histtype="step",label=str(side))
            if c.patches:
                c.legend(title="Сторона пика")
        c.set(xlabel="Коэффициент передачи, мВ/мВ",ylabel="Пиксели")
        save(fig,"08_scurves")
        if not sc.empty and sc.width_10_90_mv.notna().any():
            fig,(a,b)=plt.subplots(1,2,figsize=(10,4.4),layout="constrained")
            for amp,g in sc.groupby("nominal_mv"):
                a.hist(g.width_10_90_mv.dropna(),bins=20,histtype="step",label=f"{amp:g} мВ")
                b.hist(g.plateau_to_nominal.dropna(),bins=20,histtype="step",label=f"{amp:g} мВ")
            a.set(xlabel="Ширина перехода 10-90%, мВ",ylabel="Пиксели")
            b.set(xlabel="Наблюдаемое плато / номинальное число импульсов",ylabel="Пиксели")
            a.legend(fontsize=8)
            b.legend(fontsize=8)
            save(fig,"08a_signal_quality")
    if not staged.empty:
        fig,(a,b)=plt.subplots(1,2,figsize=(10,4.3),layout="constrained")
        ok=staged[staged.source.eq(doc["source"])]
        grouping=ok.groupby("stage").successful_exposures.sum()
        a.barh(grouping.index,grouping.values)
        a.set(xlabel="Сохраненные групповые экспозиции")
        if not pairs.empty:
            first=pairs.iloc[0]
            q=pairs[pairs.comparator.eq(first.comparator)&pairs.bias_code.eq(first.bias_code)
                    &pairs.baseline.eq(first.baseline)&pairs.hit_ci_low.notna()].head(10)
            x=q.paired_hit_fraction_delta
            b.hlines(q.method,100*q.hit_ci_low,100*q.hit_ci_high)
            b.scatter(100*x,q.method,c="k")
        b.axvline(0,color=".6")
        b.set(xlabel="Парная разность долей, п.п.")
        save(fig,"09_diagnostics")
    for file in output.rglob("*"):
        if file.is_file() and file.suffix in (".png",".svg") and file not in written:
            file.unlink()
