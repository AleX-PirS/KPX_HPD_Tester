"""Deterministic read-only smart report, usable without Qt or the stand."""
from pathlib import Path
from collections import defaultdict
from html import escape
import json
import numpy as np
import pandas as pd

from .storage import read_json


def load(path):
    if not path.is_file():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, low_memory=False)
    except pd.errors.EmptyDataError:
        return pd.DataFrame()


def accuracy_frontier(data):
    """Compare within identical objective, source, evaluation and budget only."""
    group = ["comparator", "bias_code", "source", "calibration_origin",
             "goal", "target_mv", "evaluation", "population", "budget"]
    need = ["method", "rmse_mv", "coverage", "fraction_2_0"]
    if data.empty or not set(group[:-1]+need) <= set(data.columns):
        return pd.DataFrame()
    d = data.copy()
    if "budget" not in d:
        d["budget"] = np.nan
    d = d.dropna(subset=need)
    d["pareto_accuracy_coverage"] = False
    for _, g in d.groupby(group, dropna=False, sort=False):
        a = g[["rmse_mv", "coverage", "fraction_2_0"]].to_numpy(float)
        for pos, index in enumerate(g.index):
            v = a[pos]
            dominates = ((a[:,0] <= v[0]) & (a[:,1] >= v[1]) & (a[:,2] >= v[2]) &
                         ((a[:,0] < v[0]) | (a[:,1] > v[1]) | (a[:,2] > v[2])))
            d.loc[index,"pareto_accuracy_coverage"] = not dominates.any()
    return d[group[:2]+["method"]+group[2:]+need[1:]+["pareto_accuracy_coverage"]]


def table(data, limit=None):
    if data.empty:
        return "<p>Нет опубликованных данных.</p>"
    body = data if limit is None else data.head(limit)
    prefix = f"<p>Записей: {len(data)}" + (f"; показано {len(body)}" if len(body)<len(data) else "") + "</p>"
    return prefix + '<div class="scroll">' + body.to_html(index=False,escape=True,na_rep="н/д",float_format=lambda x:f"{x:.5g}") + '</div>'


def stage_times(meta):
    rows = []
    for name, info in meta.get("stages",{}).items():
        rows.append(dict(stage=name, kind=name.split("/",1)[0], status=info.get("status"),
                         latest_attempt_s=info.get("elapsed_s")))
    return pd.DataFrame(rows)


def report_html(paths):
    parts = ['<!doctype html><meta charset="utf-8"><title>KPX V8.2: научный анализ</title>',
             '<style>body{font:15px system-ui,sans-serif;color:#142235;max-width:1450px;margin:2em auto;padding:0 16px} h2{border-top:2px solid #d5e0e9;padding-top:1em} table{border-collapse:collapse;font-size:12px;width:100%}td,th{border:1px solid #d5e0e9;padding:5px;text-align:right}th{background:#edf3f7}.scroll{overflow-x:auto} .note{background:#edf3f7;padding:12px}</style>',
             '<h1>Научный анализ измерительных кампаний</h1>',
             '<p class="note">Отчет построен по опубликованным данным. Отсутствующие измерения не считаются нулями. '
             'Прямой контроль, эмуляция по первичным отсчетам и расчет по максимуму эталона не смешиваются. '
             'Рейтинг не заменяет проверку по парным измерениям. Синтетические данные не являются аппаратными.</p>']
    for path in map(Path,paths):
        meta=read_json(path/"metadata"/"campaign.json",{})
        if not meta:
            parts.append("<h2>"+escape(path.name)+"</h2><p>Нет метаданных.</p>")
            continue
        cfg=meta.get("config",{})
        key_values = {k:meta.get(k) for k in ("mode","source","software_version","acquisition_status","analysis_status")}
        key_values.update({k:cfg.get(k) for k in ("chip_id","sample_id","sensor_material","sensor_bias_v","temperature_c",
                            "clock_sclk_mhz","clock_fclk_mhz","current_codes","comparators","model_mode","noise_exposure_s","exposure_s")})
        if meta.get("current_model_context"):
            key_values["current_model_context"]=meta["current_model_context"]
            key_values["effective_target_bias_code"]=meta.get("effective_target_bias_code")
        parts += ["<h2>"+escape(path.name)+"</h2>",
                  table(pd.DataFrame([{"Параметр":k,"Значение":str(v)} for k,v in key_values.items()])),
                  "<h3>Длительность и ресурсная стоимость</h3>",
                  "<p>Для этапа показана длительность последней зарегистрированной попытки. "
                  "После продолжения кампании она не равна полной длительности этапа. Сводка сеансов учитывает отдельные сеансы, без времени последующей аналитики.</p>"]
        st=stage_times(meta)
        if not st.empty:
            totals=st.groupby(["kind","status"],dropna=False).agg(stages=("stage","count"),
                         latest_attempt_s=("latest_attempt_s",lambda x:x.sum(min_count=1))).reset_index()
            parts += [table(totals), "<details><summary>По каждому этапу</summary>", table(st), "</details>"]
        sessions=[]
        for f in sorted((path/"timing"/"sessions").glob("*.json")):
            s=read_json(f,{})
            if not s: continue
            row={k:s.get(k) for k in ("backend","started_elapsed_s","saved_exposures","logical_observations","reused_observations","retained_physical_frames","saved_pixel_samples","physical_group_wall_s_including_commit","logical_reuse_save_s","direct_control_requests",
                    "native_or_emulated_exposures_known","sqlite_save_s","rejected_frames")}
            row["session"]=f.stem
            writer=s.get("progress_writer") or {}
            row.update(progress_written=writer.get("written"),progress_coalesced=writer.get("coalesced"),
                       progress_failed=writer.get("failed"),progress_writer_wall_s=writer.get("wall_s"))
            sessions.append(row)
        parts += [table(pd.DataFrame(sessions)),
                  "<h3>Точность и охват по сопоставимым условиям</h3>",
                  "<p>Парето по трем критериям: RMSE ниже, охват выше и доля всей популяции в пределах 2 мВ выше. "
                  "Группы имеют одинаковые компаратор, ток, источник, способ калибровки, цель, оценку, численность и бюджет. "
                  "Это не доказательство статистической значимости; цена методов приведена отдельно. Данные разных кампаний не объединяются в рейтинг.</p>",
                  table(accuracy_frontier(load(path/"metrics"/"accuracy.csv"))),
                  "<h3>Стоимость методов</h3><p>Физические и виртуальные запросы разделены. Общие операции не суммируются повторно.</p>",
                  table(load(path/"timing"/"standalone_costs.csv")),
                  "<h3>Попарные сравнения</h3>", table(load(path/"metrics"/"paired.csv")),
                  "<h3>Внутрипиксельные связи и пространственные градиенты</h3>",
                  "<p>Корреляции центров одного адреса могут быть связаны с общей составляющей ЗЧУ, "
                  "но сами по себе не доказывают ее физическую причину.</p>",
                  table(load(path/"joint"/"within_cell_correlations.csv")),
                  table(load(path/"joint"/"spatial_gradients.csv")),
                  "<h3>Совместная цель калибровки</h3><p>Расчет по сохраненному эталону; физическая проверка совмещенной карты не выполнена автоматически.</p>",
                  table(load(path/"joint"/"summary.csv")),
                  "<h3>Рекомендации по аномальным каналам</h3><p>Кандидаты на дополнительную проверку и возможную маскировку; "
                  "автоматически конфигурация не изменяется.</p>"]
        anomalies=load(path/"joint"/"anomaly_candidates.csv")
        if "classification" in anomalies:
            flagged=anomalies[anomalies.classification.notna() & anomalies.classification.ne("none")]
            parts += [table(flagged),"<p>Всего адресов в выборке: "+str(len(anomalies))+"</p>"]
        else:
            parts.append(table(anomalies))
        for title,filename,limit in (("Операции","timing/operation_totals.csv",None),
                                    ("Параметры S-кривых","scurves/parameters.csv",200),
                                    ("Коэффициент передачи","scurves/gain.csv",200)):
            parts += ["<h3>"+title+"</h3>",table(load(path/filename),limit)]
    return "\n".join(parts)


def write_report(paths, output):
    Path(output).write_text(report_html(paths),encoding="utf-8")


if __name__ == "__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaigns",nargs="+",type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    write_report(args.campaigns,args.out)
