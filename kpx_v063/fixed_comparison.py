"""Drift-controlled background comparison with the same operator-selected matrix."""

from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter

import numpy as np

from calibration_campaign.hardware_owner import physical_owner
from calibration_campaign.interfaces import StopRequested
from calibration_campaign.storage import digest, fresh_id, utc, write_json
from mgpd import MGPDClient
from mgpd_direct.engine import Journal, PhysicalFrame
from mgpd_direct.matrix import COUNTERS, WINDOWS, pack_counter
from mgpd_direct.protocol import SafetyError
from .legacy import compare_registers, legacy_marker, read_profile, stage_matrix, verify_cfg_ready
from .diagnostics import attach, current, note
from .preconfigured import capture_series
from .session import QuickOwner


from .timing import COUNTS, estimate, update as update_forecast


class LegacyFixed:
    def __init__(self, path, working, ipv4, stop, *, marker_dir=None):
        self.path,self.working,self.ipv4,self.stop=Path(path),working,ipv4,stop
        self.marker=(Path(marker_dir) if marker_dir is not None else
                     Path.home()/".mgpd-direct-r02")/f"{ipv4}.unverified.json"

    @contextmanager
    def open(self, target=None):
        run=current()
        with physical_owner(legacy=True), MGPDClient(timeout=10.0,auto_enable_kipix=False,
                                                     auto_retry_commands=False,
                                                     command_observer=None if run is None else run.command) as client:
            registers=read_profile(client)
            if target:
                compare_registers(client,target)
            reference=registers|dict(ipv4=self.ipv4,matrix_sha256=self.working.matrix.digest,
                                   source="local_mgpdlab_registers")
            reference["profile"]=digest(reference)
            if self.stop.is_set():
                raise StopRequested("Остановка до подготовки LEGACY")
            write_json(self.marker,legacy_marker(reference))
            note("LEGACY · установка FCLK и рабочего CFG")
            start=perf_counter()
            if not client.set_fclk(25) or not client.set_ctrl(0):
                raise SafetyError("MGPDLab не подтвердил FCLK 25 МГц или CTRL=0")
            stage_matrix(client,self.working.matrix)
            write_json(self.path/"preparation.json",dict(elapsed_s=perf_counter()-start,
                       matrix_sha256=self.working.matrix.digest,reference=reference))
            try:
                yield client,reference
            except StopRequested:
                compare_registers(client,reference)
                self.marker.unlink()
                raise
            else:
                compare_registers(client,reference)
                self.marker.unlink()

    def prepare_direct(self,client,reference):
        note("LEGACY · подготовка рабочего CFG для DIRECT")
        started=perf_counter()
        if not client.write_pixel_cfg_to_chip():
            raise SafetyError("MGPDLab не подтвердил штатную запись рабочего CFG")
        icr=verify_cfg_ready(client,reference)
        write_json(self.path/"handoff_profile.json",dict(utc=utc(),elapsed_s=perf_counter()-started,status=icr.describe(),
                                                       matrix_sha256=reference["matrix_sha256"]))

    def frame(self,client,reference):
        if self.stop.is_set():
            raise StopRequested("Остановка до следующего кадра LEGACY")
        start=perf_counter()
        if not client.get_shot(configure_omr=False):
            raise SafetyError("MGPDLab не подтвердил GET_SHOT. Повтор не выполнялся")
        shot_s=perf_counter()-start
        channels=[[],[],[]]
        for i in range(1024):
            r,c=divmod(i,32)
            value=client.get_pixel_word(r,c,retry_safe=False,discard_on_malformed=True)
            if value is None:
                raise ConnectionError(f"Потерян кадр LEGACY на пикселе ({r},{c})")
            for j in range(3):
                channels[j].append(value>>(16*j)&0xffff)
        read_s=perf_counter()-start-shot_s
        compare_registers(client,reference)
        buffers=tuple(pack_counter(row) for row in channels)
        frame=PhysicalFrame.from_buffers(buffers,dict(attempt_id=fresh_id(),utc=utc(),
                    source="LEGACY_FIXED_CFG",buffer_origin="reconstructed_from_GET_PIXEL",
                    counter_order=[c.name for c in COUNTERS],buffer_sha256=[sha256(b).hexdigest() for b in buffers],
                    elapsed_s=perf_counter()-start,shot_s=shot_s,pixel_read_s=read_s,
                    fclk_command_mhz=25,requested_sclk_mhz=5,sclk_source="operator",
                    cfg_reference=reference["matrix_sha256"],pol=reference["pol"],dac_code_dl=16,
                    exposure_command_us=10000,stimulus=False))
        return frame,frame.save(self.path)


def summarize(frame,active):
    result={}
    for channel,counter in WINDOWS.items():
        values=[frame.count(counter,r,c)[0] for r,c in active]
        valid=[x for x in values if x is not None]
        result[channel]=dict(active_count=len(valid),invalid=len(values)-len(valid),
                             positive=sum(x>0 for x in valid),total=sum(valid))
    return result


def spatial_statistics(frames,active):
    result={}
    for tag,counter in WINDOWS.items():
        values=np.asarray([[np.nan if (value:=frame.count(counter,r,c)[0]) is None else value
                            for r,c in active] for frame in frames],dtype=float)
        if values.size==0:
            continue
        valid=np.isfinite(values)
        means=np.divide(np.nansum(values,axis=1),valid.sum(axis=1),
                        out=np.full(len(values),np.nan),where=valid.sum(axis=1)>0)
        symbols=means[np.isfinite(means)]
        pixels=np.divide(np.nansum(values,axis=0),valid.sum(axis=0),
                         out=np.full(values.shape[1],np.nan),where=valid.sum(axis=0)>0)
        result[tag]=dict(mean=float(symbols.mean()) if symbols.size else None,
                         sample_sd=float(symbols.std(ddof=1)) if symbols.size>1 else None,
                         per_frame=[None if not np.isfinite(x) else float(x) for x in means],
                         positive_fraction=float((values>0).sum()/valid.sum()) if valid.any() else None,
                         invalid=int((~valid).sum()),pixel_mean=[None if not np.isfinite(x) else float(x) for x in pixels])
    return result


def write_summary(path,report):
    def value(x,scale=1):
        return "н/д" if x is None else f"{scale*x:.4g}"
    status={"complete":"Завершено","stopped":"Остановлено","failed":"Прервано"}.get(report["status"],report["status"])
    lines=["# Сравнение фона при фиксированном CFG","",
           f"**{status}.** Вывод о научной эквивалентности требует отдельного эксперимента "
           "с изменением настроек и инжекцией.",""]
    if report.get("reason"):
        lines.extend([report["reason"],""])
    lines.extend(["| Блок | Кадры | Медиана, мс | CD, среднее | BC, среднее | AB, среднее |",
                  "|---|---:|---:|---:|---:|---:|"])
    for label,q in report["blocks"].items():
        cols=[value(q["channels"].get(name,{}).get("mean")) for name in WINDOWS]
        lines.append("| "+" | ".join([label,str(q["frames"]),value(q["median_frame_s"],1000),*cols])+" |")
    lines.extend(["","Сырые данные описаны в `frames.jsonl`. Статистика по пикселям, дрейф LEGACY "
                  "и относительная длительность подтвержденных фоновых блоков приведены в `comparison.json`.",""])
    (path/"summary.md").write_text("\n".join(lines),encoding="utf-8")


def compare_fixed(path, *, ipv4, working, stop, handoff, profile="QUICK", include_fast=True,
                  progress=None, owner_factory=QuickOwner, legacy_factory=LegacyFixed):
    """Run A1/B/C/A2 sequentially. Protect incomplete evidence from relabeling."""
    path=Path(path)
    path.mkdir(parents=True,exist_ok=False)
    attach(path)
    plan=estimate(profile,include_fast=include_fast)
    active=tuple(divmod(i,32) for i,w in enumerate(working.matrix.words) if i%32>=16 and w&(1<<8))
    if not active:
        raise SafetyError("В выбранном образе нет активных пикселей МИФИ")
    report=dict(profile=profile,origin="fixed_cfg_background_only",status="running",
                equivalence="not_established",matrix_sha256=working.matrix.digest,
                fclk_mhz=25,fclk_source="operator_and_legacy_command",sclk_mhz=5,shutter_us=10000,
                pol=0,dac_code_dl=16,ctrl=0,active_pixels=active,plan=plan,blocks={})
    write_json(path/"comparison.json",report)
    matrix=path/"adopted_matrix.json"
    write_json(matrix,working.matrix.document())
    accum={}
    timings={}
    stages=defaultdict(list)
    reference=None

    def transfer(name):
        start=perf_counter()
        try:
            return handoff(name)
        finally:
            stages[f"handoff_{name.lower()}"].append(perf_counter()-start)

    started=perf_counter()

    def record(label,frame,raw,cycle_s=None):
        stamp=perf_counter()
        rel=str(raw.relative_to(path))
        if cycle_s is not None:
            stages[f"{label}.cycle_through_raw_s"].append(cycle_s)
        for key,value in frame.metadata.get("timing_s",{}).items():
            stages[f"{label}.{key}"].append(value)
        for key in ("shot_s","pixel_read_s"):
            if key in frame.metadata:
                stages[f"{label}.{key}"].append(frame.metadata[key])
        Journal(path/"frames.jsonl").append(dict(block=label,file=rel,utc=utc(),
                    elapsed_s=frame.metadata["elapsed_s"],counts=summarize(frame,active)))
        accum[label].append(frame)
        timings[label].append(frame.metadata["elapsed_s"])
        stages[f"{label}.frame_index_and_summary_s"].append(perf_counter()-stamp)
        if progress:
            progress(label,sum(len(a) for a in accum.values()),plan["exposures"])

    def legacy(label,n,expected=None):
        if not transfer("LEGACY_FIXED"):
            raise StopRequested("Передача LEGACY отменена")
        block=path/label
        block.mkdir()
        accum[label],timings[label]=[],[]
        source=legacy_factory(block,working,ipv4,stop)
        stamp=perf_counter()
        with source.open(expected) as (client,stock):
            stages[f"{label}.configuration_and_registers_s"].append(perf_counter()-stamp)
            for _ in range(n):
                if stop.is_set():
                    break
                stamp=perf_counter()
                frame,raw=source.frame(client,stock)
                record(label,frame,raw,perf_counter()-stamp)
            if label=="LEGACY_A1" and not stop.is_set():
                stamp=perf_counter()
                source.prepare_direct(client,stock)
                stages["legacy_cfg_commit_and_verify_s"].append(perf_counter()-stamp)
        if stop.is_set():
            raise StopRequested("Сравнение остановлено на границе кадра")
        return stock

    legacy_n,direct_n=COUNTS[profile]
    try:
        reference=legacy("LEGACY_A1",legacy_n)
        if not transfer("DIRECT_FIXED"):
            raise StopRequested("Передача DIRECT отменена")
        owner=owner_factory(ipv4=ipv4,working=working,stop=stop,logs=path/"direct")
        try:
            note("DIRECT · подключение и чтение регистров")
            stamp=perf_counter()
            state=owner.connect()
            stages["direct_connect_s"].append(perf_counter()-stamp)
            check=owner.stock_reference()
            for field in ("pol","dac_code_dl","dcr_sha256","kipix_image","matrix_sha256"):
                if check[field]!=reference[field]:
                    raise SafetyError(f"DIRECT и LEGACY отличаются по параметру {field}")
            if not state["status_icr"]["init_complete"]:
                raise SafetyError("После восстановления CFG через MGPDLab требуется INIT_COMPLETE=1")
            modes=[("DIRECT_COMPAT",False)]
            if include_fast:
                modes.append(("DIRECT_FAST",True))
            for label,flag in modes:
                accum[label],timings[label]=[],[]
                result=capture_series(owner,direct_n,5,fast_poll=flag,
                    on_frame=lambda meta,raw:record(label,PhysicalFrame.load(raw),raw,meta.get("cycle_through_raw_s")))
                if result["stopped"]:
                    raise StopRequested("Сравнение остановлено на границе кадра")
        finally:
            if owner._thread:
                if owner.failed:
                    owner._thread.join()
                else:
                    owner.close()
        legacy("LEGACY_A2",legacy_n,reference)
        report["status"]="complete"
    except StopRequested as error:
        report.update(status="stopped",reason=str(error))
    except BaseException as error:
        report.update(status="failed",reason=str(error))
        raise
    finally:
        for label,frames in accum.items():
            series=timings[label]
            report["blocks"][label]=dict(frames=len(frames),median_frame_s=median(series) if series else None,
                                         mean_frame_s=mean(series) if series else None,
                                         sd_frame_s=stdev(series) if len(series)>1 else None,
                                         times_s=series,channels=spatial_statistics(frames,active))
        a,b=[report["blocks"].get(tag,{}) for tag in ("LEGACY_A1","LEGACY_A2")]
        base=[q["median_frame_s"] for q in (a,b) if q.get("median_frame_s") is not None]
        report["within_profile_relative_speed"]={}
        if report["status"]=="complete" and len(base)==2:
            for label,q in report["blocks"].items():
                if label.startswith("DIRECT") and q["median_frame_s"]>0:
                    report["within_profile_relative_speed"][label]=a["median_frame_s"]/q["median_frame_s"]
            report["timing_reference"]="LEGACY_A1_median; LEGACY_A2 retained for drift and diagnostics"
            for label in ("DIRECT_COMPAT","DIRECT_FAST"):
                if label not in report["blocks"]:
                    continue
                q=report["blocks"][label]
                for channel in WINDOWS:
                    first,last=[d["channels"][channel]["pixel_mean"] for d in (a,b)]
                    x=(np.asarray(first,dtype=float)+np.asarray(last,dtype=float))/2
                    y=np.asarray(q["channels"][channel]["pixel_mean"],dtype=float)
                    mask=np.isfinite(x)&np.isfinite(y)
                    corr=(float(np.corrcoef(x[mask],y[mask])[0,1])
                          if mask.sum()>1 and np.std(x[mask])>0 and np.std(y[mask])>0 else None)
                    q["channels"][channel]["correlation_vs_pooled_legacy_map"]=corr
            drift={}
            for channel in WINDOWS:
                x,y=[q["channels"][channel]["mean"] for q in (a,b)]
                drift[channel]=None if x is None or y is None else y-x
            report["legacy_endpoint_mean_drift"]=drift
        report["elapsed_s"]=perf_counter()-started
        if reference:
            report["register_reference_sha256"]=digest(reference)
        write_json(path/"comparison.json",report)
        write_summary(path,report)
    if report["status"]=="complete":
        update_forecast(path,report,stages)
    return path
