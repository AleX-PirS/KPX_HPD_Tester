"""Generate offline technical and anonymized engineering reports."""

from collections import Counter, defaultdict
from datetime import datetime
from html import escape
from pathlib import Path
from time import perf_counter
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from calibration_campaign.storage import write_json
from .analysis import (classification, combined, elapsed_summary, median, nullable, paired, reduced)


def csv_file(path, rows):
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w",encoding="utf-8-sig",newline="") as file:
        if fields:
            writer=csv.DictWriter(file,fieldnames=fields)
            writer.writeheader()
            writer.writerows(nullable(rows))


def compare_metrics(a,b,pixels,stimuli):
    result={}
    for key in ("center","width","center_code","peak_code","peak","integral",
                "left","right","left_width","right_width"):
        source=stimuli if key.startswith(("left","right")) else None
        result[key]=paired(a[key],b[key],pixels,coverage_base=source)[0]
    value=np.asarray(a["plateau"])
    relative=np.divide(np.asarray(b["plateau"])-value,value,out=np.full_like(value,np.nan),
                       where=np.isfinite(value)&(value>10))
    result["plateau_relative"]=paired(np.zeros(len(value)),relative,pixels,coverage_base=stimuli)[0]
    return result


def map_effects(group,n):
    rows=combined(group,"T06")
    base={}
    for code in sorted({p["code"] for p in rows}):
        repeats=[r["values"] for r in rows if r["map"]=="16" and r["code"]==code]
        if repeats:
            base[code]=median(repeats,axis=0)
    effects={}
    for name in ("small","large","pattern"):
        data=[r["values"]-base[r["code"]] for r in rows if r["map"]==name and r["code"] in base]
        effects[name]=median(data,axis=0) if data else np.full(n,np.nan)
    return effects


def correlation(a,b):
    observed=np.isfinite(a)&np.isfinite(b)
    if observed.sum()<4 or np.ptp(a[observed])==0 or np.ptp(b[observed])==0:
        return None
    return float(np.corrcoef(a[observed],b[observed])[0,1])


def merge(row):
    return dict(row["noise"],**row["signal"])


def repeat_difference(first,second,pixels,stimuli):
    return compare_metrics(first,second,pixels,stimuli)


def main_analysis(study):
    blocks,variants,opt,data,repeats,display=reduced(study)
    pixels=study.common["pixels"]
    stimuli=len(study.common["injection"])
    base=data["LEGACY"]
    b=merge(base)
    repeat={}
    effects={}
    for name,row in data.items():
        first,second=repeats[name]
        repeat[name]=repeat_difference(first,second,pixels,stimuli)
        effects[name]=map_effects(variants[name],len(pixels))
    comparisons={}
    criteria=study.plan["criteria"]
    kit={}
    for name,row in data.items():
        current=merge(row)
        values={}
        for test,key in (("T01","signal"),("T01","noise"),("T01","zero_before"),
                         ("T01","zero_after_signal"),("T04","noise")):
            for bias in (100,300,600) if test=="T04" else (300,):
                records=combined(variants[name],test,arm=key,bias=bias)
                for code in sorted({x["code"] for x in records}):
                    paid=[x["values"] for x in records if x["code"]==code]
                    if not paid:
                        continue
                    a=np.asarray(paid)
                    n=np.isfinite(a).sum(0)
                    sums=np.nansum(a,axis=0)
                    mean=np.divide(sums,n,out=np.full(a.shape[1],np.nan),where=n>0)
                    sd=np.sqrt(np.divide(np.nansum((a-mean)**2,axis=0),n-1,
                                         out=np.full(a.shape[1],np.nan),where=n>1))
                    values[test,key,bias,code]=(mean,sd)
        kit[name]=values
        if name=="LEGACY":
            continue
        metrics=compare_metrics(b,current,pixels,stimuli)
        for key in ("num0","num31"):
            metrics[key+"_center"]=paired(base[key]["center"],row[key]["center"],pixels)[0]
        metrics["trim_excursion"]=paired(base["num31"]["center"]-base["num0"]["center"],
            row["num31"]["center"]-row["num0"]["center"],pixels)[0]
        for field in ("small","large","pattern"):
            metrics["map_"+field]=paired(effects["LEGACY"][field],effects[name][field],pixels)[0]
            metrics["map_"+field]["spatial_correlation"]=correlation(effects["LEGACY"][field],effects[name][field])
            reference_ranges=[map_effects([b],len(pixels))[field] for b in variants["LEGACY"]]
            metrics["map_"+field]["legacy_spatial_correlation"]=correlation(*reference_ranges)
        paired_counts={}
        for key,(a,_) in kit["LEGACY"].items():
            if key in values:
                paired_counts["/".join(map(str,key))]=paired(a,values[key][0],pixels)[0]
        issues=[]
        incomplete=False
        for arm in (*variants["LEGACY"],*variants[name]):
            incomplete |= arm["status"]!="complete"
            for issue,count in arm["issues"].items():
                if issue=="missing_frame" and arm["status"] in ("pending","running"):
                    continue
                if count:
                    issues.append(dict(block=arm["block"]["id"],kind=issue,n=count))
        technical=[i for i in issues if i["kind"]!="saturated_pixels"]
        status,reason=classification(metrics,repeat["LEGACY"],technical,criteria,
                                     quick=study.plan["profile"]=="QUICK")
        if criteria["accepted"] and not incomplete and not technical:
            pattern=metrics["map_pattern"]
            spatial=pattern["spatial_correlation"]
            control=pattern["legacy_spatial_correlation"]
            if (spatial is not None and control is not None and pattern["coverage"]>=criteria["coverage"]
                    and control>=criteria["legacy_map_correlation"] and spatial<criteria["map_correlation"]):
                status,reason="FAIL","asymmetric_map_response_mismatch"
            elif status=="PASS" and (spatial is None or control is None or control<criteria["legacy_map_correlation"]):
                status,reason="INCONCLUSIVE","insufficient_asymmetric_map_support"
        if incomplete and not technical:
            status,reason="INCONCLUSIVE","pending_blocks"
        if study.plan["profile"]=="QUICK" and status=="PASS":
            reason="passed_limited_quick_scope"
        per_a,per_b=base["performance"],row["performance"]
        speed=(per_a["mean_s"]/per_b["mean_s"]) if per_a.get("mean_s") and per_b.get("mean_s") else None
        saving=(per_a["mean_s"]-per_b["mean_s"]) if speed else None
        baseline_clocks=next((x["profile"]["clocks"] for x in variants["LEGACY"] if x["profile"]),None)
        used_clocks=next((x["profile"]["clocks"] for x in variants[name] if x["profile"]),None)
        clocks_match=(baseline_clocks==used_clocks) if baseline_clocks and used_clocks else None
        comparisons[name]=dict(status=status,reason=reason,metrics=metrics,issues=issues,
            speedup_cycle=speed,seconds_saved_per_cycle=saving,same_clocks=clocks_match,
            paired_counts=paired_counts,
            temporal_sensitivity=[compare_metrics(repeats["LEGACY"][i],current,pixels,stimuli)
                                  for i in range(len(repeats["LEGACY"]))])
    optimization=[]
    for feature in study.plan["blocks"]:
        if feature.get("arm")!="candidate":
            continue
        pair=[b for b in opt if b["block"]["feature"]==feature["feature"]]
        ref,trial=(elapsed_summary([b]) for b in pair)
        ref_sig=combined([pair[0]],"T01",arm="signal")
        trial_sig=combined([pair[1]],"T01",arm="signal")
        rx=median([r["values"] for r in ref_sig],axis=0) if ref_sig else np.full(len(pixels),np.nan)
        tx=median([r["values"] for r in trial_sig],axis=0) if trial_sig else np.full(len(pixels),np.nan)
        a,btime=ref.get("mean_s"),trial.get("mean_s")
        optimization.append(dict(feature=feature["feature"],baseline_s=a,candidate_s=btime,
             saved_s=a-btime if a and btime else None,ratio=a/btime if a and btime else None,
             response=paired(rx,tx,pixels,coverage_base=stimuli)[0],issues=[x["issues"] for x in pair]))
    return dict(blocks=blocks,data=data,display=display,variants=variants,repeats=repeat,
                comparatives=comparisons,opt=optimization,effects=effects,points=kit)


def figures(out, study, analysis):
    data,display=analysis["data"],analysis["display"]
    names=list(data)
    blocks=analysis["blocks"]
    comparisons=analysis["comparatives"]
    source=next((n for n in names if n!="LEGACY" and data[n]["performance"]["n"]),None)
    base=data["LEGACY"]
    delta=(data[source]["noise"]["center"]-base["noise"]["center"]) if source else np.array([])
    finite=np.flatnonzero(np.isfinite(delta))
    chosen=[]
    if len(finite):
        order=finite[np.argsort(abs(delta[finite]),kind="stable")]
        chosen=list(dict.fromkeys([int(order[len(order)//2]),int(order[-1]),int(order[0])]))
    elif study.common["pixels"]:
        chosen=[0,len(study.common["pixels"])//2,len(study.common["pixels"])-1]
    out.mkdir(parents=True,exist_ok=True)
    titles=("Средняя длительность кадра","Распределение длительности и квантили",
        "Время вызова аппаратных операций","Команды и сохраненные кадры","Разбиение измерительного цикла",
        "Скорость полного шумового прохода","Шумовые характеристики выбранных пикселей",
        "Соответствие эффективных порогов","Распределение разности порогов",
        "Пространственная карта разности порогов","Внутренняя повторяемость и межрежимная разность",
        "Сигнальные характеристики выбранных пикселей","Соответствие счета на плато",
        "Изолированные ускорения DIRECT_FAST")
    done=[]
    for index,title in enumerate(titles,1):
        if study.plan.get("scope")=="legacy_reference" and index in (8,9,10,13,14):
            continue
        fig,ax=plt.subplots(figsize=(8,4.7),layout="constrained")
        fig.suptitle("СИНТЕТИЧЕСКИЕ ДАННЫЕ" if study.plan["origin"]=="synthetic" else study.manifest["id"],
                     fontsize=9,color="#46617a")
        ax.set_title(title,fontsize=12)
        drawn=True
        if index==1:
            ax.bar(names,[data[n]["performance"].get("mean_s",0)*1000 for n in names])
            ax.set_ylabel("Среднее, мс")
        elif index==2:
            for name in names:
                x=sorted(r["seconds"]*1000 for arm in analysis["variants"][name] for r in arm["records"]
                         if np.isfinite(r["seconds"]))
                if x:
                    ax.step(x,np.arange(1,len(x)+1)/len(x),label=name)
                    q=np.quantile(x,[.5,.95,.99])
                    ax.scatter(q,[.5,.95,.99],s=15)
            ax.set(xlabel="Длительность, мс",ylabel="Накопленная доля")
        elif index==3:
            ops=defaultdict(list)
            for block in blocks:
                for r in block["timings"]:
                    if r["operation"].startswith(("wire:","upo:")):
                        ops[r["operation"]].append(r["mean_s"]*1000)
            shown=sorted(ops,key=lambda k:np.mean(ops[k]),reverse=True)[:12]
            ax.barh([k.replace("wire:","").replace("upo:","") for k in shown][::-1],
                    [np.mean(ops[k]) for k in shown][::-1])
            ax.set_xlabel("Среднее по сеансам, мс")
            drawn=bool(shown)
        elif index==4:
            x=np.arange(len(names))
            ax.bar(x-.2,[data[n]["performance"]["commands"] for n in names],.4,label="Команды")
            ax.bar(x+.2,[data[n]["performance"]["n"] for n in names],.4,label="Кадры")
            ax.set_xticks(x,names)
            ax.set_ylabel("Количество")
        elif index==5:
            keys=sorted({k for n in names for k in data[n]["performance"]["parts"]})
            bottom=np.zeros(len(names))
            labels={
                "upo_get_shot_opaque":"GET_SHOT целиком","upo_pixel_reads":"Чтение пикселей",
                "upo_other_commands":"Прочие команды УПО","fifo_wire":"FIFO с обменом",
                "cfg_wire":"CFG с обменом","i2c_wire":"I2C с обменом","other_wire":"Прочий обмен",
                "shutter_wait":"Ожидание затвора","fixed_programmed_wait":"Штатные выдержки",
                "scientific_settling":"Установление","host_other":"Остаток измерительного цикла",
                "host_save_raw_frame":"Сохранение FIFO","host_counter_decode":"Декодирование",
                "host_counter_arrays":"Укладка счетчиков","host_direct_decode":"Декодирование",
            }
            for key in keys:
                v=np.array([data[n]["performance"]["parts"].get(key,0)*1000/max(1,data[n]["performance"]["n"])
                            for n in names])
                ax.bar(names,v,bottom=bottom,label=labels.get(key,key))
                bottom+=v
            ax.set_ylabel("Среднее время цикла, мс")
        elif index==6:
            values=[]
            for name in names:
                rows=combined(analysis["variants"][name],"T02")
                values.append(len(rows)/sum(r["seconds"] for r in rows) if rows else 0)
            ax.bar(names,values)
            ax.set_ylabel("Кадры шумового скана в секунду")
        elif index in (7,12):
            idx=0 if index==7 else 1
            for name in names:
                p=display[name][idx]
                y=p.aggregate()[0]
                for j,selected in enumerate(chosen):
                    if len(p.codes):
                        order=np.argsort(p.voltage)
                        c,r=study.common["pixels"][selected]
                        ax.plot(p.voltage[order],y[order,selected],marker=".",ms=2,
                                alpha=.85 if j==0 else .5,label=f"{name} ({c}, {r})")
            ax.set(xlabel="Порог, мВ",ylabel="Средний счет")
        elif index in (8,13):
            for name in names:
                if name=="LEGACY":
                    continue
                a,b=(base["noise"]["center"],data[name]["noise"]["center"]) if index==8 else (
                     base["signal"]["plateau"],data[name]["signal"]["plateau"])
                valid=np.isfinite(a)&np.isfinite(b)
                if valid.any():
                    ax.scatter(a[valid],b[valid],s=10,alpha=.5,label=name)
                    limits=[min(a[valid].min(),b[valid].min()),max(a[valid].max(),b[valid].max())]
                    ax.plot(limits,limits,":",color="black")
            units="мВ" if index==8 else "счет"
            ax.set(xlabel=f"LEGACY, {units}",ylabel=f"DIRECT, {units}")
        elif index==9:
            for name in names:
                if name=="LEGACY":
                    continue
                d=data[name]["noise"]["center"]-base["noise"]["center"]
                if np.isfinite(d).any():
                    ax.hist(d[np.isfinite(d)],bins=20,histtype="step",label=name)
            ax.set(xlabel="DIRECT - LEGACY, мВ",ylabel="Пиксели")
        elif index==10:
            drawn=bool(len(finite))
            if drawn:
                values=np.full((32,16),np.nan)
                for (column,row),right in zip(study.common["pixels"],delta):
                    values[row,column-16]=right
                bound=max(.1,np.max(abs(delta[finite])))
                view=ax.imshow(values,origin="lower",extent=[15.5,31.5,-.5,31.5],
                               vmin=-bound,vmax=bound,cmap="coolwarm",aspect="auto")
                fig.colorbar(view,ax=ax,label="DIRECT - LEGACY, мВ")
                ax.set(xlabel="Столбец",ylabel="Строка")
        elif index==11:
            values={f"{n} внутри":analysis["repeats"][n]["center"].get("q95_abs") for n in names}
            values.update({f"{n} к LEGACY":c["metrics"]["center"].get("q95_abs") for n,c in comparisons.items()})
            values={k:v for k,v in values.items() if v is not None}
            ax.barh(list(values),list(values.values()))
            ax.set_xlabel("P95 абсолютной разности, мВ")
            drawn=bool(values)
        else:
            opt=[row for row in analysis["opt"] if row["saved_s"] is not None]
            dictionary={"skip_reload":"Повторная CFG","omit_500ms":"Пауза 500 мс","omit_50ms":"Пауза 50 мс",
                        "sclk_5":"SCLK 5 МГц","hold_fclk":"Удержание FCLK","group_i2c":"Группирование I2C"}
            ax.barh([dictionary[x["feature"]] for x in opt],[x["saved_s"]*1000 for x in opt])
            ax.set_xlabel("Разность среднего времени пары, мс")
            drawn=bool(opt)
        if not drawn or (index in (2,7,8,9,12,13) and not ax.has_data()):
            ax.text(.5,.5,"Данные отсутствуют либо измерение не идентифицировано",
                    transform=ax.transAxes,ha="center",va="center",fontsize=10,color="#637083")
        handles,labels=ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc="best",fontsize=7)
        if index!=10:
            ax.grid(alpha=.22,axis="x" if index in (3,11,14) else "y")
        name=f"{index:02d}"
        for suffix in ("png","svg","pdf"):
            fig.savefig(out/f"{name}.{suffix}",dpi=155)
        plt.close(fig)
        done.append((name,title))
    return done,chosen


def scaling(which, blocks, perf, clocks):
    """Fixed cycle + pixel-dependent account. Opaque transfer stays in the fixed scenario term."""
    frames=perf["n"]
    if not frames:
        return None
    dt=perf["mean_s"]
    per_frame={k:v/frames for k,v in perf["parts"].items()}
    cfg_records=[r for b in blocks for r in b["timings"] if r["operation"]=="wire:SPI_WRITE_CFG"]
    cfg_calls=sum(row["n"] for row in cfg_records)/frames
    physical=1024
    active=perf["valid_pixels"]/frames
    if which=="LEGACY":
        scaleable=per_frame.get("upo_pixel_reads",0.)
        note="Время внешнего чтения учтено пропорционально активной выборке. Внутренний цикл устройства учтен в фиксированном остатке."
    else:
        sclk=clocks.get("sclk",{"config":1,"fifo":1})
        ideal_cfg=physical*32*cfg_calls/(sclk["config"]*1e6)
        ideal_fifo=physical*3*16/(sclk["fifo"]*1e6)
        scaleable=min(ideal_cfg,per_frame.get("cfg_wire",0.))+min(ideal_fifo,per_frame.get("fifo_wire",0.))
        note="Учет полезных битов SPI ограничен измеренным временем соответствующего обмена."
    fixed=max(0,dt-scaleable)
    return [{"matrix":f"{side}×{side}","cells":side*side,"fixed_s":fixed,
             "pixel_s":scaleable*side*side/physical,"forecast_cycle_s":fixed+scaleable*side*side/physical,
             "active_pixel_ratio_measured":active/physical,"cfg_bits_per_pixel":32,
             "counter_bits_per_pixel_per_buffer":16,"n_buffers":3,
             "spi_config_mhz":clocks.get("sclk",{}).get("config"),"spi_fifo_mhz":clocks.get("sclk",{}).get("fifo"),
             "planned_frames":frames,"forecast_series_s":frames*(fixed+scaleable*side*side/physical),
             "assumption":note} for side in (32,256)]


def table(rows,fields):
    def as_cell(v):
        if v is None:
            return "Н/Д"
        if isinstance(v,float):
            return f"{v:.5g}"
        return str(v)
    return "<table><thead><tr>"+"".join("<th>"+escape(title)+"</th>" for _,title in fields)+(
        "</tr></thead><tbody>"+"".join("<tr>"+"".join("<td>"+escape(as_cell(row.get(key)))+"</td>"
        for key,_ in fields)+"</tr>" for row in rows)+"</tbody></table>")


CSS="""<meta charset="utf-8"><style>body{font:16px/1.5 system-ui,sans-serif;max-width:1060px;
margin:40px auto;padding:0 20px;color:#21374e}h1,h2{color:#152f4a}table{border-collapse:collapse;font-size:14px}
th,td{border-bottom:1px solid #d5e0e9;padding:.45em .7em;text-align:left}th{background:#e8f0f7}
figure{margin:28px 0}img{max-width:100%;height:auto}a{color:#07558a}.notice{padding:10px;background:#edf3f7}</style>"""


def render(study, destination=None):
    out=Path(destination) if destination else study.path/"report"
    out.mkdir(parents=True,exist_ok=True)
    start=perf_counter()
    analysis=main_analysis(study)
    fit_elapsed=perf_counter()-start
    data=analysis["data"]
    rows=[dict(backend=name,**value["performance"]) for name,value in data.items()]
    times=[dict(block=b["block"]["id"],backend=b["block"]["backend"],**item)
           for b in analysis["blocks"] for item in b["timings"]]
    cmp=analysis["comparatives"]
    legacy_reference=study.plan.get("scope")=="legacy_reference"
    paired_rows=[dict(backend=name,metric=metric,**stat) for name,v in cmp.items()
                 for metric,stat in v["metrics"].items()]
    csv_file(out/"performance.csv",rows)
    csv_file(out/"operations.csv",times)
    csv_file(out/"paired.csv",paired_rows)
    csv_file(out/"optimizations.csv",analysis["opt"])
    csv_file(out/"response_points.csv",[
        dict(backend=backend,test=test,arm=arm,bias=bias,global_code=code,column=p[0],row=p[1],mean_count=mean[i],
             sd_count=sd[i]) for backend,points in analysis["points"].items()
        for (test,arm,bias,code),(mean,sd) in points.items() for i,p in enumerate(study.common["pixels"])
    ])
    sources=[dict(id=b["block"]["id"],backend=b["block"]["backend"],frames=len(b["records"]),
                  wall_s=b["wall_s"],state=b["status"],issues=b["issues"],hardware=b["profile"])
             for b in analysis["blocks"]]
    starts=[b["started"] for b in analysis["blocks"] if b["started"]]
    ends=[b["finished"] for b in analysis["blocks"] if b["finished"]]
    elapsed=(datetime.fromisoformat(max(ends))-datetime.fromisoformat(min(starts))).total_seconds() if starts and ends else None
    pixels=study.common["pixels"]
    csv_file(out/"pixels.csv",[
        dict(backend=name,column=column,row=row,center_mv=value["noise"]["center"][i],
             peak_code=value["noise"]["peak_code"][i],width_mv=value["noise"]["width"][i],
             peak=value["noise"]["peak"][i],integral_count_mv=value["noise"]["integral"][i],
             num0_mv=value["num0"]["center"][i],num31_mv=value["num31"]["center"][i],
             left_v50_mv=value["signal"]["left"][i],right_v50_mv=value["signal"]["right"][i],
             left_width_mv=value["signal"]["left_width"][i],right_width_mv=value["signal"]["right_width"][i],
             plateau=value["signal"]["plateau"][i],background=value["signal"]["background"][i],
             **{k+"_delta":a[i] for k,a in analysis["effects"][name].items()})
        for name,value in data.items() for i,(column,row) in enumerate(pixels)
    ])
    charts,representative=figures(out/"figures",study,analysis)
    write_json(out/"summary.json",nullable(dict(
        version=study.plan["version"],origin=study.plan["origin"],plan_sha256=study.manifest["plan_sha256"],
        profile=study.plan["profile"],scope=study.plan.get("scope","comparison"),criteria=study.plan["criteria"],blocks=sources,performance=rows,
        calendar_elapsed_s=elapsed,active_blocks_s=sum(b["wall_s"] for b in analysis["blocks"]),
        comparatives=cmp,repeatability=analysis["repeats"],optimizations=analysis["opt"],
        representative_pixels=[pixels[i] for i in representative],nominal_exe_delays_ms=[500,50]
    )))
    if legacy_reference:
        marker="Научный эталон. Оба блока получены через LEGACY."
        title="Повторяемость измерений LEGACY"
        description=("Рассчитаны парные разности между двумя измерениями через штатное УПО. "
                     "Сокращенная калибровка описана в каталоге calibration.")
    else:
        marker=("Синтетические данные для проверки программы." if study.plan["origin"]=="synthetic"
                else "Зафиксированы результаты сравнительного исследования.")
        title="Сравнение аппаратных интерфейсов KPX"
        description=("Парные разности рассчитаны в координатах ASIC. Интервалы медианы оценены "
                     "пространственным бутстрэпом блоков 8×8. Системный временной дрейф оценивается по LEGACY "
                     "до и после DIRECT. Два плеча позволяют оценить чувствительность к дрейфу.")
    conclusions=[dict(backend=name,**v) for name,v in cmp.items()]
    content=[CSS,f"<h1>{title}</h1>",
             f"<p class=notice>{marker} Профиль {escape(study.plan['profile'])}.</p>",
             f"<p>{description}</p>",
             table(conclusions,[("backend","Интерфейс"),("status","Итог"),("reason","Критерий"),
                                ("same_clocks","Одинаковые частоты"),("speedup_cycle","Отношение времен"),
                                ("seconds_saved_per_cycle","Экономия на кадр, с")]),
             "<p>Смена частот образует отдельные условия сравнения. 1000 периодов CTRL при 10000 мкс "
             "являются номинальной оценкой. Время GET_SHOT включает непрозрачный интервал УПО. "
             "Выдержки 500 и 50 мс указаны по статическому анализу. Объем технических нарушений "
             "приведен по блокам. Отсутствие данных по оптимизации оставляет ее статус открытым.</p>",
             "<h2>Блоки и технические нарушения</h2>",
             table(sources,[("id","Блок"),("backend","Интерфейс"),("state","Состояние"),("frames","Кадры"),
                            ("wall_s","Полное время, с"),("issues","Технический журнал")]),
             "<h2>Длительность</h2>",
             f"<p>Сумма времени блоков {sum(b['wall_s'] for b in analysis['blocks']):.2f} с. "
             + (f"Календарный интервал с паузами и передачей стенда {elapsed:.2f} с.</p>" if elapsed is not None
                else "Календарный интервал пока не определен.</p>"),
             table(rows,[("backend","Интерфейс"),("cycle_s","Циклы, с"),("elapsed_s","Блоки, с"),
                         ("mean_s","Среднее, с"),("p50_s","P50, с"),("p95_s","P95, с"),("p99_s","P99, с"),
                         ("frames_per_second","Кадры/с"),("pixels_per_second","Пиксели/с")]),
             "<p>Вложенные операции раскрываются отдельно. На графике состава цикла сумма непересекающихся "
             "компонентов равна измеренному циклу. В таблицах профилирования представлены отдельные сеансы.</p>",
             '<p><a href="operations.csv">Операции</a> · <a href="pixels.csv">Пиксели</a> · '
             '<a href="response_points.csv">Контрольные отклики</a> · <a href="paired.csv">Парные метрики</a> · '
             '<a href="summary.json">Сводка и повторяемость</a> · <a href="customer/index.html">Инженерный отчет</a></p>']
    for name,title in charts:
        content.append(f'<figure><img src="figures/{name}.png" alt="{escape(title)}"><figcaption>{escape(title)}. '
                       f'<a href="figures/{name}.svg">SVG</a> · <a href="figures/{name}.pdf">PDF</a></figcaption></figure>')
    (out/"index.html").write_text("<!doctype html>"+"".join(content),encoding="utf-8")
    customer(out/"customer",study,analysis,marker)
    write_json(out/"report_timing.json",dict(reduction_s=fit_elapsed,report_total_s=perf_counter()-start))
    return out/"index.html"


def customer(out,study,analysis,marker):
    out.mkdir(exist_ok=True)
    names=[n for n in analysis["data"] if n!="LEGACY" and analysis["data"][n]["performance"]["n"]]
    ways=["LEGACY"]+names[-1:]
    labels=("Исходная организация измерительного цикла","Оптимизированная организация измерительного цикла")
    rows=[]
    for name,label in zip(ways,labels):
        group=analysis["variants"][name]
        clock=next((b["profile"]["clocks"] for b in group if b["profile"]),{})
        for point in scaling(name,group,analysis["data"][name]["performance"],clock) or []:
            rows.append(dict(interface=label,**point))
    csv_file(out/"scaling.csv",rows)
    labels_short=("Исходный цикл","Оптимизированный цикл")
    measures=[]
    for name,label in zip(ways,labels_short):
        for test,title in (("T02","Шумовое сканирование"),("T06","Изменение карты пикселей"),
                           ("T05","Сигнальные измерения"),("T01","Регистрация счетчиков")):
            selections=combined(analysis["variants"][name],test)
            if selections:
                measures.append(dict(setup=label,operation=title,n=len(selections),
                                     mean_ms=1000*np.mean([row["seconds"] for row in selections])))
    csv_file(out/"operations.csv",measures)
    fig,ax=plt.subplots(figsize=(8,4.7),layout="constrained")
    for j,label in enumerate(labels):
        values=[r for r in rows if r["interface"]==label]
        if values:
            ax.plot([x["cells"] for x in values],[x["forecast_cycle_s"]*1000 for x in values],
                    marker="o",label=labels_short[j])
    ax.set(xscale="log",xlabel="Число пикселей матрицы",ylabel="Прогноз среднего цикла, мс",
           title="Условное масштабирование длительности измерительного цикла")
    ax.grid(alpha=.25)
    if rows:
        ax.legend()
    else:
        ax.text(.5,.5,"Ожидаются исходные измерения",ha="center",transform=ax.transAxes)
    if study.plan["origin"]=="synthetic":
        fig.suptitle("СИНТЕТИЧЕСКИЕ ДАННЫЕ",fontsize=9)
    for suffix in ("png","svg","pdf"):
        fig.savefig(out/f"scaling.{suffix}",dpi=155)
    plt.close(fig)
    content=[CSS,"<h1>Организация измерительного цикла матричной ASIC</h1>",f"<p class=notice>{marker}</p>",
             "<p>Для будущей установки целесообразно разделить постоянные накладные расходы "
             "и перенос полезных данных. Расчет использует 32 бита настройки на пиксель, три 16-битных счетчика, "
             "долю активных пикселей и частоту SPI из зафиксированного профиля. Число кадров считается постоянным. "
             "Множитель площади применяется лишь к пиксельно-зависимому члену. Фиксированный остаток "
             "содержит непрозрачные этапы, которые предстоит отдельно измерить при переносе методики.</p>",
             table(measures,[("setup","Цикл"),("operation","Операция"),("n","Кадры"),("mean_ms","Среднее, мс")]),
             table(rows,[("interface","Организация"),("matrix","Матрица"),("fixed_s","Постоянная часть, с"),
                         ("pixel_s","Пиксельно-зависимая часть, с"),("forecast_cycle_s","Прогноз цикла, с")]),
             '<img src="scaling.png" alt="Масштабирование"><p><a href="scaling.csv">Расчет</a> · '
             '<a href="scaling.svg">SVG</a> · <a href="scaling.pdf">PDF</a></p>']
    (out/"index.html").write_text("<!doctype html>"+"".join(content),encoding="utf-8")
