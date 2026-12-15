"""Operation diagnostics with explicit attachment of transport and result sources."""

from contextlib import contextmanager, closing
from contextvars import ContextVar
from gzip import GzipFile
from hashlib import sha256
import json
from pathlib import Path
import re
from shutil import copyfileobj
import sqlite3
from tempfile import TemporaryDirectory
from threading import RLock
import traceback
from zipfile import ZipFile, ZIP_DEFLATED, ZIP_STORED

from calibration_campaign.storage import fresh_id, read_json, utc, write_json


_CURRENT=ContextVar("kpx_diagnostic",default=None)
_TRACE_NAMES={"before.json","stand_diagnostic.json","profile.json","result.json","recovery.json","timing.json",
              "preparation.json","handoff_profile.json","preconfigured_background.json","comparison.json","adopted_matrix.json",
              "summary.md","report.md","manifest.json","plan.json","performance.json","frames.jsonl","preconfigured_series.jsonl","campaign.json","progress.json",
              "frame.json","frame.npz","partial_frame.npz","error.json","wire.jsonl","events.jsonl","icr.jsonl",
              "study.json","block.json","pilot.json","pilot_request.json","pilot_analysis.json","pilot_timing.json","reference.json","calibration.json",
              "standard_profile.json","previous_uncertain.json","operation_result.json","voltages.json","protocol.json","plan.sha256","budget.json","spatial_report.json","cfg_echo.jsonl","after.json","points.jsonl"}


def redact(message):
    text=str(message)
    for home in {str(Path.home()),str(Path.home()).replace("\\","/")}:
        text=text.replace(home,"~")
    text=re.sub(r"(?i)(https?://)[^/\s@]+@",r"\1[redacted]@",text)
    return re.sub(r"""(?i)(\b(?:password|passwd|secret|access_token|api_key|authorization)\b["']?\s*[:=]\s*)
                        (?:(?:bearer|basic)\s+[^\s,;}]+|"[^"]*"|'[^']*'|[^\s,;}]+)""",
                  r"\1[redacted]",text,flags=re.X)


class WireJournal:
    """Keep immutable compressed segments plus the live, directly readable tail."""
    def __init__(self,path,profiler=None,*,limit=4*1024*1024):
        self.path=Path(path)
        self.profiler=profiler
        self.limit=limit
        self.lock=RLock()
        self.segment=0
        self.size=0

    def _seal(self):
        self.segment+=1
        segment=self.path.with_name(f"{self.path.name}.{self.segment:08d}")
        self.path.replace(segment)
        self.size=0
        compressed=segment.with_suffix(segment.suffix+".gz")
        temp=compressed.with_suffix(".tmp")
        try:
            with segment.open("rb") as source, temp.open("xb") as target:
                with GzipFile(fileobj=target,mode="wb",compresslevel=1,mtime=0) as writer:
                    copyfileobj(source,writer)
            temp.replace(compressed)
            segment.unlink()
        except OSError:
            # The sealed uncompressed segment remains available for diagnostics.
            temp.unlink(missing_ok=True)

    def append(self,event):
        raw=(json.dumps(event,ensure_ascii=False,allow_nan=False)+"\n").encode()
        with self.lock:
            self.path.parent.mkdir(parents=True,exist_ok=True)
            if self.size and self.size+len(raw)>self.limit:
                self._seal()
            with self.path.open("ab") as stream:
                stream.write(raw)
            self.size+=len(raw)


def current():
    return _CURRENT.get()


def attach(path):
    if (run:=current()) is not None:
        run.attach(path)


def observe_owner(owner):
    if (run:=current()) is not None:
        run.owners.append(owner)


def note(text):
    if (run:=current()) is not None:
        run.note(text)


class DiagnosticRun:
    def __init__(self,home,*,profile,working,progress=None,marker=None):
        self.id=fresh_id()
        self.path=Path(home)/"operations"/self.id
        self.exports=Path(home)/"diagnostics"
        self.profile=profile
        self.working=working
        self.roots=[]
        self.owners=[]
        self.progress=progress
        self.marker=marker
        self.stage="Подготовка"
        self.last_exchange={}
        self.point=None
        self.last_legacy_registers={}
        self.counts={}
        self.last_matrix_positions={}
        self.last_matrix_delta={}
        self.timings={}
        self.wire=WireJournal(self.path/"wire.jsonl")
        self.events=WireJournal(self.path/"events.jsonl",limit=1024*1024)

    @contextmanager
    def scope(self):
        token=_CURRENT.set(self)
        try:
            yield
        finally:
            _CURRENT.reset(token)

    def attach(self,path):
        if path is not None:
            p=Path(path).resolve()
            if p not in self.roots:
                self.roots.append(p)

    def note(self,stage):
        self.stage=stage
        self.events.append(dict(utc=utc(),stage=stage))
        if self.progress:
            self.progress(stage)

    def interval(self,name,seconds):
        count,total,low,high=self.timings.get(name,(0,0.,seconds,seconds))
        self.timings[name]=(count+1,total+seconds,min(low,seconds),max(high,seconds))

    def command(self,cmd,seconds,sent,response,retry_count):
        # The local MGPDLab interface has a fixed binary/ASCII register protocol.
        head=cmd.split(None,1)[0].decode("ascii",errors="replace")
        text=cmd.decode("ascii",errors="backslashreplace").strip()
        match=re.fullmatch(r"SET_PIXEL_CFG ROW=(\d+) COL=(\d+) (0x[0-9A-Fa-f]{8})",text)
        if match and response is not None and response.strip()==b"OK":
            row,col=int(match[1]),int(match[2])
            i=row*32+col
            prior=self.last_matrix_positions.get(i)
            new=int(match[3],16)
            if prior!=new:
                self.last_matrix_delta[i]=[prior,new]
            self.last_matrix_positions[i]=new
        if head in ("SET_PIXEL_CFG","GET_SHOT","GET_PIXEL"):
            n=self.counts.get(head,0)+1
            self.counts[head]=n
            if head=="GET_SHOT":
                self.stage="LEGACY · экспозиция и чтение ASIC"
                if self.progress:
                    self.progress(f"{self.stage} · {n}")
            elif n%64==0:
                label="LEGACY · запись слов конфигурации" if head=="SET_PIXEL_CFG" else "LEGACY · чтение пикселей"
                self.stage=label
                if self.progress:
                    self.progress(f"{label} · {n}")
        self.interval("legacy."+head,seconds)
        # Exclude arbitrary text operations and never attach environment or vendor executable.
        if head not in {"READ_BYTE","WRITE_BYTE","SET_PIXEL_CFG","GET_SHOT","GET_PIXEL","SET_FCLK","SET_CTRL_PIN","WRITE_PIXEL_CFG_TO_CHIP","ENABLE_KIPIX_CONTROL"}:
            return
        entry=dict(command=text,payload_bytes=len(cmd),response=repr(response),response_bytes=len(response or b""),
                   sent=sent,accepted=None,retries=retry_count,utc=utc())
        self.last_exchange=entry
        self.wire.append(dict(entry,elapsed_s=seconds,tx_hex=cmd.hex(),rx_hex=(response or b"").hex()))

    def measurement_point(self,mode,upper,trim,code,pixels,options):
        self.point=dict(comparator=mode[0],bias=mode[1],upper=upper,global_code=code,
                        trim=list(trim),pixels=[list(p) for p in pixels],
                        signal=bool(options.get("signal")),amplitude=options.get("amplitude"),
                        tile=[list(p) for p in options.get("tile",())],settle_s=options.get("settle"))
        self.events.append(dict(utc=utc(),stage=self.stage,point=self.point))

    def legacy_registers(self,registers):
        self.last_legacy_registers=dict(registers)
        self.events.append(dict(utc=utc(),stage=self.stage,registers=registers))

    def details(self,error):
        result=dict(getattr(error,"check_diagnostics",None) or {})
        for owner in reversed(self.owners):
            if getattr(owner,"_out",None):
                self.attach(owner._out)
            if not result and owner.diagnostics and owner.failed:
                result=dict(owner.diagnostics)
                break
        if not result.get("exchange"):
            direct=next((owner for owner in reversed(self.owners)
                         if owner._link is not None and owner._link.last_exchange),None)
            if direct and direct._link.last_exchange["utc"]>=self.last_exchange.get("utc",""):
                result.update(direct.failure_details(error,self.stage))
            elif self.last_exchange:
                result["exchange"]=self.last_exchange
                result.update({k:v for k,v in self.last_legacy_registers.items()
                               if k in {"icr","fsm","fifo","buffers","omr","dcr","init_complete"}})
        if self.marker and self.marker.is_file():
            try:
                result["recovery_marker"]=read_json(self.marker)
            except (OSError,ValueError) as marker_error:
                result["recovery_marker_error"]=redact(marker_error)
        reason=redact(error)
        result.setdefault("operation",self.stage)
        result.update(version=self.profile["version"],interface=self.profile["interface"],mode=self.profile["mode"],
                      failed_condition=reason,traceback=redact("".join(traceback.format_exception(error))),
                      recorded_utc=utc(),measurement_point=self.point,legacy_registers=self.last_legacy_registers,legacy_counts=self.counts,
                      timing_distributions=self.timings,legacy_matrix_delta=self.last_matrix_delta)
        for key in ("campaign_operations","campaign_lost_shot","campaign_transport","campaign_recovery_events"):
            if hasattr(error,key):
                result[key]=getattr(error,key)
        result.setdefault("expected","Штатное завершение текущего этапа")
        result.setdefault("next_action","Изучите этап и журнал операции. При неопределенном состоянии используйте восстановление.")
        return result

    def archive(self,error,root):
        self.attach(self.path)
        for owner in self.owners:
            self.attach(getattr(owner,"_out",None))
        report=self.details(error) if error is not None else dict(state="complete",version=self.profile["version"],interface=self.profile["interface"],mode=self.profile["mode"],operation=self.stage,recorded_utc=utc())
        self.path.mkdir(parents=True,exist_ok=True)
        if self.working is not None:
            self.working.store(self.path/"adopted_matrix.json")
        write_json(self.path/("error.json" if error is not None else "operation_result.json"),report)
        self.exports.mkdir(parents=True,exist_ok=True)
        destination=self.exports/f"{self.id}.zip"
        tmp=destination.with_suffix(".tmp")
        omitted=[]
        try:
            with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=5) as z, TemporaryDirectory() as snapshots:
                manifest=root/"SHA256SUMS.txt"
                if manifest.is_file():
                    z.write(manifest,"source/SHA256SUMS.txt")
                z.writestr("source/runtime_files_sha256.json",json.dumps({
                    p.relative_to(root).as_posix():sha256(p.read_bytes()).hexdigest()
                    for prefix in ("kpx_v063","mgpd_direct","calibration_campaign","backend_benchmark")
                    for p in (root/prefix).glob("*.py")
                },indent=2))
                seen=set()
                for n,folder in enumerate(self.roots):
                    if not folder.is_dir():
                        continue
                    for p in sorted(folder.rglob("*")):
                        if not p.is_file() or p.is_symlink() or p.resolve() in seen:
                            continue
                        rel=p.relative_to(folder)
                        target=f"operation_{n:02d}/{rel.as_posix()}"
                        if p.name=="campaign.sqlite" and rel.parent.name=="raw":
                            try:
                                snapshot=Path(snapshots)/fresh_id()
                                with closing(sqlite3.connect(p.resolve().as_uri()+"?mode=ro",uri=True)) as src, \
                                     closing(sqlite3.connect(snapshot)) as dst:
                                    src.backup(dst)
                                z.write(snapshot,target)
                                seen.add(p.resolve())
                            except (OSError,sqlite3.Error) as e:
                                omitted.append(dict(file=target,reason=redact(e)))
                        elif (p.name in _TRACE_NAMES or p.suffix==".frame" or p.name.startswith("series_") and p.suffix==".jsonl"
                              or (p.parent.name=="cfg_coordinates" and p.suffix in (".payload",".json",".npz",".png"))
                              or ("temporary_experiments" in rel.parts and p.suffix in (".json",".csv",".npz",".png"))
                              or re.fullmatch(r"(?:wire|events|icr)\.jsonl\.(?:first|\d+)(?:\.gz)?",p.name)):
                            if p.suffix!=".gz" and p.with_suffix(p.suffix+".gz").exists():
                                continue
                            try:
                                z.write(p,target,compress_type=ZIP_STORED if p.suffix==".gz" else ZIP_DEFLATED)
                                seen.add(p.resolve())
                            except OSError as e:
                                omitted.append(dict(file=target,reason=redact(e)))
                z.writestr("incident.json",json.dumps(dict(report,omitted=omitted),ensure_ascii=False,indent=2))
            tmp.replace(destination)
        finally:
            tmp.unlink(missing_ok=True)
        return destination,report
