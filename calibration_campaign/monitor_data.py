"""Small bounded read-only snapshots for the detached campaign monitor."""

from collections import OrderedDict, defaultdict
from contextlib import contextmanager
import csv
from datetime import datetime, timezone
from pathlib import Path
import io
import json
import math
import socket
import sqlite3

import numpy as np

from .backend import INVALID_DECODE, READ_ERROR, SATURATED, VALID
from .adaptive_noise import STATE_NAMES as NOISE_STATES
from .adaptive_scurve import SIGNAL_STATES
from .observations import Origin, read_slots
from .scans import FIT_OK, STATUS_LABELS
from .settings import CURRENTS, PIXELS, SPECS, V8_CURRENT_CODES
from .storage import Store, read_json


LAYERS = {
    "count": ("Шумовой счет", "событий", None),
    "response": ("Отклик", "", (0,1)),
    "threshold": ("Эффективный порог", "мВ", None),
    "forecast": ("Прогноз порога", "мВ", None),
    "active_num": ("Текущий NUM", "код", (0,31)),
    "recommended": ("Рекомендованный NUM", "код", (0,31)),
    "error": ("Отклонение от цели", "мВ", (-5,5)),
    "width": ("Шумовая ширина", "мВ", None),
    "amplitude": ("Шумовой максимум", "событий", None),
    "fit": ("Качество оценки Q_fit", "", (0,1)),
    "coverage": ("Полнота Q_data", "", (0,1)),
    "saturation": ("Насыщение", "", (0,1)),
    "trim_count": ("Доступные NUM", "кодов", (0,32)),
    "calibration": ("Качество цели Q_cal", "", (0,1)),
    "state": ("Диагностика", "", (0,7)),
    "trim_quality": ("Доступность NUM Q_trim", "", (0,1)),
    "repeat": ("Воспроизводимость Q_repeat", "", (0,1)),
    "automaton": ("Состояние измерения", "", (0,12)),
    "noise_complete": ("Полнота шумового профиля", "", (0,1)),
    "real_reads": ("Реальные отсчеты", "", None),
    "excluded_reads": ("Исключенные чтения", "", None),
    "g_end": ("G завершения пикселя", "код", (0,1023)),
    "g_first": ("G первого шумового отклика", "код", (0,1023)),
    "g_peak": ("G измеренного максимума", "код", (0,1023)),
    "peak_center": ("Описательный центр по максимуму", "мВ", None),
    "centroid_center": ("Центроид шумового пика", "мВ", None),
    "strict_fit": ("Строгая оценка центра", "мВ", None),
    "fit_status": ("Статус аппроксимации", "", (1,6)),
    "anomaly": ("Аномальный профиль", "", (0,1)),
    "origin": ("Происхождение отсчета", "", (0,7)),
    "signal_positive": ("Полнота сигнального перехода V+", "", (0,1)),
    "signal_negative": ("Полнота сигнального перехода V-", "", (0,1)),
    "width_positive": ("Ширина сигнального перехода V+", "мВ", None),
    "width_negative": ("Ширина сигнального перехода V-", "мВ", None),
    "asymmetry": ("Асимметрия S-кривой", "", (-1,1)),
}
PIXEL_INDEX = {p:i for i,p in enumerate(PIXELS)}
MISSING = np.full(len(PIXELS), np.nan)
PHASE_CAP = 128
SOURCE_CAP = 4
ITEM_CAP = 18
SCAN_CAP = 768
STATE_TEXT = {0:"ноль",1:"отклик",2:"насыщение",3:"ошибка чтения",
              4:"порог доступен",5:"профиль обрезан",6:"калибровка",7:"маска"}
ORIGIN_TEXT = dict(enumerate(("не измерен","измерен","измеренный ноль","расчетный ноль",
                              "пропуск повтора","вне диапазона","ошибка","недоступен")))
NOISE_STATE_TEXT = dict(enumerate(("поиск","нарастающий склон","максимум","спадающий склон","подтверждение фона",
   "характеристика завершена","расширение","аномалия","отклик не обнаружен","неполный профиль","ошибка чтения","недоступен")))
SIGNAL_STATE_TEXT = dict(enumerate(("поиск","начальный ноль","первый переход","первое плато","шумовая область",
   "второе плато","второй переход","конечный ноль","проверка","профиль завершен","расширение","неполный профиль","аномалия")))


def layer_label(data, name, value):
    states=SIGNAL_STATE_TEXT if data.get("automaton_role")=="signal" else NOISE_STATE_TEXT
    labels={"state":STATE_TEXT,"automaton":states,"origin":ORIGIN_TEXT,"fit_status":STATUS_LABELS}
    return labels.get(name,{}).get(value,value)


def since(value):
    if not value:
        return None
    try:
        stamp = datetime.fromisoformat(value)
    except ValueError:
        return None
    return (datetime.now(timezone.utc)-stamp).total_seconds()


def status(meta, progress):
    if not meta:
        return "источник недоступен"
    state = meta.get("acquisition_status")
    if state=="complete" and meta.get("analysis_status")=="complete":
        return "завершено"
    if state=="complete" and meta.get("analysis_status")=="interrupted":
        return "ошибка анализа"
    if state=="complete":
        return "обработка результатов"
    if state=="interrupted":
        return "прервано"
    if state=="pending":
        return "запуск"
    age = since(progress.get("utc"))
    pid = meta.get("process_id")
    if pid and meta.get("process_host")==socket.gethostname():
        import psutil
        try:
            process=psutil.Process(pid)
            launch=datetime.fromisoformat(meta["process_started_utc"]).timestamp()
            if not process.is_running() or process.create_time()>launch+2:
                return "процесс завершился"
        except (psutil.NoSuchProcess,ValueError,KeyError):
            return "процесс завершился"
        except psutil.AccessDenied:
            pass
    if age is None:
        return "ожидание данных"
    if age>45:
        return "данные устарели"
    return "выполнение"


def campaign_scope(meta):
    """Use the saved campaign scope, not the current local configuration.
    Historical campaigns without a configurable scope retain their known plan.
    """
    if not meta:
        return (), ()
    cfg = meta.get("config") or {}
    if cfg.get("version8") or cfg.get("comparators") or cfg.get("current_codes"):
        comps = tuple(dict.fromkeys(c for c in cfg.get("comparators",()) if c in SPECS))
        codes = tuple(dict.fromkeys(c for c in cfg.get("current_codes",())
                                   if type(c) is int and c in V8_CURRENT_CODES))
        return comps, codes
    # In earlier releases, multi-comparator and single-comparator plans
    # used the same six fixed current codes.
    mode = meta.get("mode") or cfg.get("mode")
    if mode in ("full_single", "statistical", "neural", "verification", "scurves"):
        comp = cfg.get("single_comparator")
        if comp in SPECS:
            return (comp,), CURRENTS
    return tuple(SPECS), CURRENTS


def monitor_mode(meta, progress, wanted=None):
    comps,codes = campaign_scope(meta)
    for candidate in (wanted, (progress.get("comparator"), progress.get("bias_code"))):
        if candidate and candidate[0] in comps and candidate[1] in codes:
            return tuple(candidate)
    return (comps[0],codes[0]) if comps and codes else None


def campaign_list(root):
    choices = []
    for doc in sorted((root/"campaigns").glob("*/metadata/campaign.json"),reverse=True):
        try:
            meta = read_json(doc)
            if meta:
                choices.append((doc.parent.parent,meta))
        except (OSError,ValueError):
            continue
    return choices


@contextmanager
def readonly(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    conn = sqlite3.connect(path.resolve().as_uri()+"?mode=ro",uri=True,timeout=.035)
    try:
        conn.execute("PRAGMA query_only=ON")
        yield conn
    finally:
        conn.close()


def safe_reference(path, root, entry):
    relative = Path(entry["path"])
    if relative.is_absolute() or ".." in relative.parts:
        return None
    for target in (path/"raw"/"refs"/relative,root/"references"/relative):
        if target.is_file():
            return target
    return None


def slots(meta, scan):
    active = meta.get("active_pixels",[])
    return np.array([PIXEL_INDEX.get(tuple(active[i]),-1) for i in scan.get("pixel_indices",[])],dtype=int)


def plot_value(doc, name):
    return float(doc[name]) if doc.get(name) is not None else math.nan


class Reader:
    def __init__(self):
        self.items = OrderedDict()
        self.plan = OrderedDict()
        self.profiles = OrderedDict()
        self.reference_features = None
        self.last_frame = None

    def item(self, db, source, name):
        row = db.execute("SELECT rowid,metadata FROM items WHERE id=?",(name,)).fetchone()
        if row is None:
            return {},{}
        rowid, doc = row
        key = source,name,rowid
        if key in self.items:
            self.items.move_to_end(key)
            return self.items[key]
        payload = db.execute("SELECT arrays FROM items WHERE rowid=?", (rowid,)).fetchone()
        if payload and payload[0] is not None:
            with np.load(io.BytesIO(payload[0]),allow_pickle=False) as data:
                arrays = dict(data)
        else:
            arrays = {}
        value = json.loads(doc),arrays
        self.items[key] = value
        while len(self.items)>ITEM_CAP:
            self.items.popitem(last=False)
        return value

    def plans(self, db, source):
        if source not in self.plan:
            self.plan[source] = [0,{}]
        self.plan.move_to_end(source)
        while len(self.plan)>SOURCE_CAP:
            self.plan.popitem(last=False)
        cursor,docs = self.plan[source]
        for rowid,name,meta in db.execute(
                "SELECT rowid,id,metadata FROM scans WHERE rowid>? ORDER BY rowid LIMIT 384",(cursor,)):
            cursor = rowid
            docs[name] = json.loads(meta)
        while len(docs)>SCAN_CAP:
            del docs[next(iter(docs))]
        self.plan[source][0] = cursor
        return docs

    def read(self, source, root, wanted_mode=None, method=None, pix=None, *, status_only=False,
             heavy=False, prefer_signal=False, signal_amplitude=None):
        meta = read_json(source/"metadata"/"campaign.json",{})
        progress = read_json(source/"metadata"/"progress.json",{})
        state = status(meta,progress)
        mode = monitor_mode(meta,progress,wanted_mode)
        fresh = dict(meta=meta,progress=progress,status=state,mode=mode)
        if status_only or mode is None:
            return fresh
        slug = f"{mode[0][-1]}{mode[1]}"
        raw = source/"raw"/"campaign.sqlite"
        if not raw.is_file():
            return dict(fresh,warning="Ожидание файла первичных данных")
        references = {}
        with readonly(raw) as db:
            methods = [row[0].rsplit("/",1)[1] for row in db.execute(
                "SELECT id FROM items WHERE id>=? AND id<? ORDER BY id",
                (f"map/{slug}/",f"map/{slug}/\uffff"))]
            selected = method if method in methods else ("initial" if "initial" in methods
                                                          else methods[0] if methods else None)
            md,mapped = self.item(db,raw,f"map/{slug}/{selected}") if selected else ({},{})
            alias,_ = self.item(db,raw,f"verify_map/{slug}/{selected}") if selected else ({},{})
            signal,_ = self.item(db,raw,f"signal_map/{slug}/{selected}") if selected and prefer_signal else ({},{})
            signal_run,_=self.item(db,raw,signal["ref"]) if signal else ({},{})
            pilots={name.split("/")[1] for (name,) in db.execute(
                "SELECT id FROM items WHERE id>='pilot/' AND id<'pilot0'")}
            _,fit = self.item(db,raw,alias["ref"]) if alias else ({},{})
            entry,_ = self.item(db,raw,f"reference/{slug}")
            pending,_ = self.item(db,raw,f"pending/{slug}")
            trace_md,trace = self.item(db,raw,f"trace/{slug}/live/{selected}") if selected else ({},{})
            for name,details in db.execute(
                    "SELECT id,metadata FROM items WHERE id>= 'reference/' AND id< 'reference0'"):
                references[name.split("/")[-1]] = str(bool(json.loads(details).get("coverage",{}).get("warnings")))
        reference = safe_reference(source,root,entry or pending) if entry or pending else None
        target = reference if reference and not signal and (
            progress.get("phase","").startswith(("full/","anchor/")) or wanted_mode) else raw
        voltage = read_json(source/"metadata"/"voltages.json",{}).get(mode[0],{}).get("mv",[])
        with readonly(target) as db:
            docs = self.plans(db,target)
            candidates = [(name,plan) for name,plan in docs.items() if tuple(plan.get("mode",()))==mode]
            selected_scan = progress.get("phase")
            if selected_scan and progress.get("comparator")==mode[0] and progress.get("bias_code")==mode[1]:
                matching = db.execute("SELECT metadata FROM scans WHERE id=?", (selected_scan,)).fetchone()
                if matching:
                    docs[selected_scan]=json.loads(matching[0])
            if selected_scan not in docs or tuple(docs[selected_scan].get("mode",()))!=mode:
                selected_scan = candidates[-1][0] if candidates else None
                if selected_scan is None:
                    for template in (f"verification/{slug}/*",f"pilot/{slug}/*noise16*",f"fast/{slug}/*"):
                        match = db.execute("SELECT id,metadata FROM scans WHERE id GLOB ? ORDER BY id LIMIT 1",
                                           (template,)).fetchone()
                        if match and tuple(json.loads(match[1]).get("mode",()))==mode:
                            selected_scan=match[0]
                            docs[selected_scan]=json.loads(match[1])
                            break
            if signal and pix in (active := [tuple(p) for p in meta.get("active_pixels",[])]):
                index=active.index(pix)
                amps=signal_run.get("pulses",[])
                a=next((i for i,p in enumerate(amps) if round(p["requested_voltage_step_v"]*1000)==signal_amplitude),None)
                match=f"/q{a}/*/" if a is not None else "/q*/*/"
                for name,doc in db.execute("SELECT id,metadata FROM scans WHERE id GLOB ? ORDER BY id",
                                           (signal["ref"]+match+"sig",)):
                    plan=json.loads(doc)
                    if index in plan["pixel_indices"]:
                        docs[name]=plan
                        selected_scan=name
                        break
            adapt,adapt_arrays,signal_md,signal_arrays={},{},{},{}
            prior=None
            extras=[]
            if selected_scan:
                scan = docs[selected_scan]
                frame = db.execute("SELECT rowid,global_code,repeat,payload,sample_count,metadata FROM shots "
                                   "WHERE scan=? ORDER BY rowid DESC LIMIT 1",
                                   (selected_scan,)).fetchone()
                if progress.get("global_code") is not None and progress.get("phase")==selected_scan:
                    recent = db.execute("SELECT rowid,global_code,repeat,payload,sample_count,metadata FROM shots "
                                        "WHERE scan=? AND global_code=? ORDER BY repeat DESC LIMIT 1",
                                        (selected_scan,progress["global_code"])).fetchone()
                    if recent:
                        frame = recent
                profile = self.profile_rows(db,target,selected_scan,scan,progress)
                adapt,adapt_arrays=self.item(db,target,"noise_state/"+selected_scan)
                if not adapt:
                    adapt,adapt_arrays=self.item(db,target,"adaptive_state/"+selected_scan)
                if scan.get("role","").startswith("signal"):
                    base=selected_scan.rsplit("/",1)[0]
                    signal_md,signal_arrays=self.item(db,target,"scurve_state/"+base)
                    for suffix in ("search","sig","sig_extension","sig_quality_rescue","noise_probe","bg_sparse"):
                        other=base+"/"+suffix
                        lookup=docs.get(other)
                        if lookup and other!=selected_scan:
                            extra=self.profile_rows(db,target,other,lookup,progress)
                            extras.append((suffix,extra))
                    origin=signal_md.get("noise_prior_source") or (alias.get("ref") if scan.get("scurve_protocol")=="v05" else None)
                    if origin in docs and pix in (active := [tuple(p) for p in meta.get("active_pixels",[])]):
                        lookup=docs[origin]
                        index=active.index(pix)
                        if index in lookup["pixel_indices"]:
                            prior=(self.profile_rows(db,target,origin,lookup,progress),
                                   lookup["pixel_indices"].index(index),len(lookup["pixel_indices"]))
            else:
                scan,frame,profile = {},None,None
        if reference is not None and not voltage:
            voltage = []
        frame_data = None
        if frame:
            row,g,r,blob,size,details = frame
            token = target,row,g,r
            if self.last_frame is not None and self.last_frame[0]==token:
                frame_data = self.last_frame[1]
            else:
                frame_data = Store._decode(blob,size,details)
                self.last_frame = token,frame_data
        table = self.features(source,slug)
        return dict(fresh,methods=methods,method=selected,map_meta=md,map_arrays=mapped,fit=fit,trace=trace,
                    frame=frame_data,scan=scan,scan_name=selected_scan,profile=profile,voltage=voltage,
                    reference=entry,reference_table=table,references=references,pilots=pilots,heavy=heavy,pixel=pix,
                    adaptive_meta=adapt,adaptive_arrays=adapt_arrays,signal_meta=signal_md,
                    signal_arrays=signal_arrays,extra_profiles=extras,noise_prior_profile=prior,
                    global_code=frame[1] if frame else None)

    def profile_rows(self, db, target, name, scan, progress):
        key = target,name
        if key not in self.profiles:
            self.profiles[key] = [0,{}]
        self.profiles.move_to_end(key)
        while len(self.profiles)>6:
            self.profiles.popitem(last=False)
        cursor, rows = self.profiles[key]
        # Never hold a cursor while decoding or fitting arrays.
        query = list(db.execute("SELECT rowid,global_code,repeat,payload,sample_count,metadata FROM shots "
                                "WHERE scan=? AND rowid>? ORDER BY global_code,repeat LIMIT ?",
                                (name,cursor,PHASE_CAP)))
        # A scan may visit unsorted global codes. Advancing by max rowid is safe
        # only for a prefix in insertion order, so fetch in that order.
        if len(query)==PHASE_CAP:
            query = list(db.execute("SELECT rowid,global_code,repeat,payload,sample_count,metadata FROM shots "
                                    "WHERE scan=? AND rowid>? ORDER BY rowid LIMIT ?",
                                    (name,cursor,PHASE_CAP)))
        for row,g,r,blob,count,details in query:
            cursor = max(cursor,row)
            rows[g,r] = (blob,count,details)
        self.profiles[key][0] = cursor
        # A few thousands of compressed frames at most within one named scan.
        return cursor,tuple(rows.items())

    def features(self, source, slug):
        path = source/"features"/f"reference_{slug}.npz"
        if not path.is_file():
            return {}
        version = path,path.stat().st_mtime_ns
        if self.reference_features is None or self.reference_features[0]!=version:
            with np.load(path,allow_pickle=False) as table:
                self.reference_features = (version,{k:table[k] for k in ("center","status","width","r2","amplitude") if k in table})
        return self.reference_features[1]


def interpret(data, epsilon, profile_cache):
    """Project physical pixels, cached profile and independent results onto monitor layers."""
    if "scan" not in data:
        return data
    layers = {name:MISSING.copy() for name in LAYERS}
    meta, scan = data["meta"],data["scan"]
    locations = np.array([PIXEL_INDEX[tuple(p)] for p in meta.get("active_pixels",[])],dtype=int)
    indices = slots(meta,scan)
    measured = data["frame"]
    if measured is not None:
        read_indices=indices[read_slots(measured.details,len(indices))]
        layers["origin"][indices]=Origin.NOT_MEASURED
        valid = (measured.flags & VALID)!=0
        saturated = (measured.flags & SATURATED)!=0
        positive = (measured.count>0) | saturated
        layers["count"][read_indices[valid]] = measured.count[valid]
        layers["response"][read_indices[valid]] = positive[valid]
        layers["saturation"][read_indices[valid]] = saturated[valid]
        layers["state"][read_indices] = np.where(valid,np.where(saturated,2,positive),3)
        layers["origin"][read_indices]=np.where(valid,np.where(positive,Origin.MEASURED,Origin.MEASURED_ZERO),Origin.INVALID)
    trim = np.asarray(scan.get("trim",[]))
    if len(trim)==len(locations):
        layers["active_num"][locations] = trim
    for p in meta.get("masked",[]):
        layers["state"][PIXEL_INDEX[tuple(p)]] = 7
    fit = data["fit"]
    fit_source = "сохраненный независимый контроль" if fit else "N/A"
    if fit:
        for layer,key in (("threshold","center"),("width","width"),("amplitude","amplitude"),("fit","r2")):
            if key in fit:
                values = np.asarray(fit[key],float)
                layers[layer][locations] = np.clip(values,0,1) if layer=="fit" else values
        # OUTSIDE is the established status for unbracketed/under-resolved profiles.
        layers["state"][locations[np.asarray(fit["status"])==3]] = 5
        layers["state"][locations[np.isfinite(fit["center"])]] = 4
    mapped, map_meta = data["map_arrays"],data["map_meta"]
    target = plot_value(map_meta,"target")
    chosen = None
    if mapped:
        chosen = np.asarray(mapped["codes"],int)
        layers["recommended"][locations] = np.where(chosen>=0,chosen,np.nan)
        calibrated = np.isfinite(layers["threshold"][locations]) & (chosen>=0)
        layers["state"][locations[calibrated]] = 6
        if np.isfinite(target):
            layers["error"] = layers["threshold"]-target
            layers["calibration"] = np.exp(-.5*(layers["error"]/epsilon)**2)
    trace = data["trace"]
    predicted = None
    if trace and trace["forecasts"].size:
        predicted = trace["forecasts"][-1]
        decision = chosen if chosen is not None else trace["choices"][-1]
        good = decision>=0
        layers["forecast"][locations[good]] = predicted[np.flatnonzero(good),decision[good]]
    centers = data["reference_table"].get("center")
    trim_denominator = len(data["reference"].get("compatibility",{}).get("grid_local",[]))
    if centers is not None and trim_denominator:
        counts = np.isfinite(centers).sum(axis=1)
        layers["trim_count"][locations] = counts
        layers["trim_quality"][locations] = counts/trim_denominator
        if not fit:
            current=np.unique(trim)
            if len(current)==1:
                k=int(current[0])
                for field,quantity in (("threshold","center"),("width","width"),
                                       ("amplitude","amplitude"),("fit","r2")):
                    if quantity in data["reference_table"]:
                        vals=data["reference_table"][quantity][:,k]
                        layers[field][locations]=np.clip(vals,0,1) if field=="fit" else vals
                fit_source="сохраненный эталон"
                finite=np.isfinite(layers["threshold"][locations])
                layers["state"][locations[finite]]=4

    adaptive=data.get("adaptive_arrays",{})
    adaptive_md=data.get("adaptive_meta",{})
    role=adaptive_md.get("role")
    if adaptive:
        for field,k in (("automaton","state"),("real_reads","reads"),("excluded_reads","skipped_reads"),
                        ("g_end","end"),("g_first","first"),("g_peak","peak"),("noise_complete","complete"),
                        ("anomaly","anomalous"),("fit_status","fit_status"),("peak_center","peak_center"),
                        ("centroid_center","centroid_center")):
            if k in adaptive:
                v=adaptive[k]
                layers[field][indices]=np.where(v>=0,v,np.nan)
        if "fit_status" in adaptive:
            layers["strict_fit"][indices]=np.where(adaptive["fit_status"]==FIT_OK,adaptive["fit_center"],np.nan)
            if not fit:
                for layer,k in (("threshold","center"),("width","width"),("fit","fit_r2")):
                    layers[layer][indices]=adaptive[k]
                fit_source="сохраненная оценка v04"
        g=data.get("global_code")
        cuts=adaptive.get("inferred_end")
        if g is not None and cuts is not None and g in adaptive_md.get("base_grid",()):
            inferred=(cuts>=0)&(g>cuts)&~np.isfinite(layers["count"][indices])
            layers["origin"][indices[inferred]]=Origin.INFERRED_ZERO
    signal=data.get("signal_arrays",{})
    if signal:
        role="signal"
        layers["automaton"][indices]=signal["signal_state"]
        for j,suffix in enumerate(("negative","positive")):
            layers["signal_"+suffix][indices]=signal["complete"][j]
            layers["width_"+suffix][indices]=signal["width_mv"][j]
        layers["asymmetry"][indices]=signal["asymmetry"]

    series = []
    pixel = data["pixel"]
    selected = PIXEL_INDEX.get(pixel,-1)
    local = np.flatnonzero(indices==selected)
    counts, opportunities = None,None
    profile = data["profile"]
    if profile is not None and len(indices):
        counts, opportunities, repeat_quality, series, estimates = profile_values(data, indices, local, profile_cache)
        layers["coverage"][indices] = np.divide(counts,opportunities,out=np.full(len(indices),np.nan),
                                                         where=opportunities>0)
        layers["repeat"][indices] = repeat_quality
        if estimates is not None and fit_source=="N/A":
            fit_source="предварительная оценка монитора"
            for layer,key in (("threshold","center"),("fit","r2"),("width","width"),("amplitude","amplitude")):
                layers[layer][indices] = estimates[key]
            if np.isfinite(target):
                layers["error"] = layers["threshold"]-target
                layers["calibration"] = np.exp(-.5*(layers["error"]/epsilon)**2)
    stats = summary(layers,locations)
    p = int(np.flatnonzero(locations==selected)[0]) if np.any(locations==selected) else None
    curve = dict(samples=series,measured=centers[p] if centers is not None and p is not None else None,
                 forecast=predicted[p] if predicted is not None and p is not None else None,target=target,
                 active_num=layers["active_num"][selected] if selected>=0 else np.nan,
                 recommended=layers["recommended"][selected] if selected>=0 else np.nan)
    if local.size and data.get("signal_meta",{}).get("scurve_protocol")=="v05" and signal:
        j=local[0]
        curve["signal_detail"]=dict(intervals=signal["intervals"][j],anchor_codes=signal["anchor_codes"][j],
            detail_mode=signal["detail_mode"][j],plan_reason=signal["plan_reason"][j],
            side_status=signal["status"][:,j],side_reason=signal["reason"][:,j],
            v10=signal["v10_mv"][:,j],v50=signal["v50_mv"][:,j],v90=signal["v90_mv"][:,j],
            profile_status=signal["profile_status"][j],physical=bool(signal["physical_complete"][j]))
    return dict(data,layers=layers,stats=stats,curve=curve,target=target,trim_denominator=trim_denominator,
                automaton_role=role,
                fit_source=fit_source,
                samples=int(counts[local[0]]) if counts is not None and local.size else None)


def profile_values(data, indices, local, cache):
    _, rows = data["profile"]
    scan = data["scan"]
    key = data["meta"].get("id"),data["scan_name"],data["mode"]
    if cache.get("key") != key:
        cache.clear()
        cache.update(key=key,frames={})
    frames = cache["frames"]
    for shot,(payload,n,metadata) in rows:
        if shot not in frames:
            frames[shot] = Store._decode(payload,n,metadata)
    counts = np.zeros(len(indices))
    opportunities = np.zeros(len(indices))
    repeats = np.zeros(len(indices))
    repeat_sum = np.zeros(len(indices))
    fit_ready = data["heavy"] and len(frames)>=5 and not data["fit"] and scan.get("measurement_kernel")!="v04"
    repeats_n = scan.get("repeats",1)
    codes = scan.get("grid",[])
    v05=scan.get("scurve_protocol")=="v05"
    if fit_ready:
        from .scans import Profile, noise_features
        fit_values = np.full((len(codes),repeats_n,len(indices)),np.nan)
        saturated = np.zeros(fit_values.shape,bool)
    series = []
    velocity = data["voltage"]
    for i, g in enumerate(codes):
        first = frames.get((g,0))
        if first is None:
            if scan.get("role")=="signal_quality_rescue" and (rescue:=frames.get((g,1))) is not None:
                observed=read_slots(rescue.details,len(indices))
                valid=(rescue.flags & VALID)!=0
                counts[observed]+=valid
                opportunities[observed]+=1
                if local.size and (at:=np.flatnonzero(observed==local[0])).size and valid[at[0]]:
                    series.append((g,velocity[g] if len(velocity)>g else None,1,int(rescue.count[at[0]])))
            continue
        required = (1 if first.details.get("reference_frame_status")=="zero" else
                    repeats_n) if scan.get("repeat_policy")=="adaptive_nonzero" else repeats_n
        first_slots=read_slots(first.details,len(indices))
        opportunities[first_slots]+=2 if v05 and scan.get("role") in ("signal_fine","signal_extension") else required
        state=data.get("signal_arrays",{})
        if scan.get("detail_policy")=="guarded_flat_regions_v9" and scan.get("role") in ("signal_fine","signal_extension"):
            grid=np.asarray(state.get("quality_grid_codes",[]))
            at=np.flatnonzero(grid==g)
            if len(at) and "quality_omitted_mask" in state:
                omitted=state["quality_omitted_mask"][at[0],first_slots]
                opportunities[first_slots[omitted]]-=1
        for r in range(repeats_n):
            frame = frames.get((g,r))
            if frame is None:
                continue
            valid = (frame.flags & VALID)!=0
            observed=read_slots(frame.details,len(indices))
            counts[observed]+=valid
            if local.size and (at:=np.flatnonzero(observed==local[0])).size and valid[at[0]]:
                label=({"signal_search":-3,"signal_noise_probe":-4,"signal_background":-2}.get(scan.get("role"),r)
                       if v05 else r)
                series.append((g,velocity[g] if len(velocity)>g else None,label,int(frame.count[at[0]])))
            if v05 and r>=2:
                opportunities[observed]+=1
            if fit_ready:
                fit_values[i,r] = frame.mean_input(allow_saturation=True)
                saturated[i,r] = (frame.flags & SATURATED)!=0
        second = frames.get((g,1))
        if second is not None:
            second_slots=read_slots(second.details,len(indices))
            pair,x,y=np.intersect1d(first_slots,second_slots,assume_unique=True,return_indices=True)
            both=((first.flags[x]&VALID)!=0)&((second.flags[y]&VALID)!=0)
            both&=((first.flags[x]|second.flags[y])&SATURATED)==0
            a,b=first.count[x[both]].astype(float),second.count[y[both]].astype(float)
            repeat_sum[pair[both]]+=1-abs(a-b)/(a+b+1)
            repeats[pair[both]]+=1
    if local.size:
        cut=data.get("adaptive_arrays",{}).get("inferred_end")
        if cut is not None and cut[local[0]]>=0:
            actual={g for g,v,r,c in series if r==0}
            doc=data.get("adaptive_meta",{})
            for g in doc.get("base_grid",()):
                if g>cut[local[0]] and g not in actual and (doc.get("phase")!="primary" or g<=doc["code"]):
                    series.append((g,velocity[g] if len(velocity)>g else None,-1,0))
        seen={(g,r) for g,v,r,c in series}
        for phase,(_,rows) in data.get("extra_profiles",()):
            extra=cache.setdefault("extra",{}).setdefault(phase,{})
            for shot,(payload,n,metadata) in rows:
                if shot not in extra:
                    extra[shot]=Store._decode(payload,n,metadata)
            for (g,r),frame in extra.items():
                r=({"bg_sparse":-2,"search":-3,"noise_probe":-4}.get(phase,r)
                   if v05 else -2 if phase=="bg_sparse" else r)
                if (g,r) not in seen:
                    observed=read_slots(frame.details,len(indices))
                    at=np.flatnonzero(observed==local[0])
                    if at.size and frame.flags[at[0]]&VALID:
                        series.append((g,velocity[g] if len(velocity)>g else None,r,int(frame.count[at[0]])))
                        seen.add((g,r))
        prior=data.get("noise_prior_profile")
        if prior:
            (_,raw),index,size=prior
            known=cache.setdefault("prior_frames",{})
            for (g,r),(payload,n,metadata) in raw:
                if r:
                    continue
                if (g,r) not in known:
                    known[g,r]=Store._decode(payload,n,metadata)
                frame=known[g,r]
                at=np.flatnonzero(read_slots(frame.details,size)==index)
                if at.size and frame.flags[at[0]]&VALID:
                    series.append((g,velocity[g] if len(velocity)>g else None,-5,int(frame.count[at[0]])))
    quality = np.divide(repeat_sum,repeats,out=np.full(len(indices),np.nan),where=repeats>0)
    estimates = cache.get("fits")
    if fit_ready and len(velocity) and len(frames) >= max(5,len(codes)):
        generation = len(frames)
        if cache.get("fit_generation") != generation:
            vv = np.array([np.nan if velocity[g] is None else velocity[g] for g in codes])
            cache["fits"] = noise_features(Profile(np.asarray(codes),vv,fit_values,saturated))
            cache["fit_generation"] = generation
        estimates = cache.get("fits")
    return counts, opportunities, quality, series, estimates


def summary(layers, locations):
    values = layers["threshold"][locations]
    values = values[np.isfinite(values)]
    residual = layers["error"][locations]
    residual = residual[np.isfinite(residual)]
    width = layers["width"][locations]
    width = width[np.isfinite(width)]
    states = layers["state"][locations]
    return dict(n=len(locations),threshold_n=len(values),error_n=len(residual),width_n=len(width),
                response=int(np.sum(layers["response"][locations]==1)),
                saturated=int(np.sum(layers["saturation"][locations]==1)),
                read_errors=int(np.sum(states==3)),fit_good=int(np.sum(layers["fit"][locations]>=.85)),
                mean=float(values.mean()) if len(values) else None,
                median=float(np.median(values)) if len(values) else None,
                rms=float(np.sqrt(np.mean(values**2))) if len(values) else None,
                std=float(np.std(values)) if len(values) else None,
                width=float(np.median(width)) if len(width) else None,
                tolerances=[int(np.sum(abs(residual)<=e)) for e in (.5,1,2,5)])
