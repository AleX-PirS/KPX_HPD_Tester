"""Execute a frozen study using the existing v06 stand and protection gates."""

from contextlib import contextmanager
from dataclasses import asdict, replace
from hashlib import sha256 as sha_hash
from pathlib import Path
from threading import Event
from time import perf_counter
import shutil

import numpy as np

import EO_cfg
from calibration_campaign.backend import INVALID_DECODE, RAW_PRESENT, READ_ERROR, SATURATED, VALID, open_stand
from calibration_campaign.hardware_owner import physical_owner
from calibration_campaign.interfaces import LegacyBackend, StopRequested
from calibration_campaign.storage import Store, digest, fresh_id, lock, read_json, sha256, utc, write_json
from mgpd_direct.commission import Commission
from mgpd_direct.kpx import Controls, DirectOwner
from mgpd_direct.matrix import OWNED_COLUMN, MatrixSnapshot, decode_lfsr
from mgpd_direct.probes import probe_options
from mgpd_direct.registers import DCR, DL_MASK, DL_OFFSET
from mgpd_direct.sequence_plan import REFERENCE_CLOCKS, RunOptions
from comparator_characterization.hardware import PIXEL_CODEC

from . import VERSION
from .plan import EXPOSURE_US, PHYSICAL, WINDOW, budget, analyze_pilot, maps, pilot_grid, preflight, refine_pilot_grid, PILOT_METHOD
from .timing import Timing, meter


class Study:
    def __init__(self,path):
        self.path = Path(path).expanduser().resolve()
        manifest=read_json(self.path/"study.json")
        source=self.path/"plan.json"
        if not manifest or sha256(source)!=manifest["plan_sha256"] or (
                (self.path/"plan.sha256").read_text(encoding="ascii").split()[0]!=manifest["plan_sha256"]):
            raise ValueError("Нарушена контрольная сумма плана исследования")
        self.manifest=manifest
        self.plan=read_json(source)
        if self.plan["version"]!=VERSION or self.plan["revision"]!="fixed-plan-1":
            raise ValueError("Неизвестный формат плана сравнительной верификации")
        self.common=self.plan["common"]
        if not self.plan["blocks"] or len({b["id"] for b in self.plan["blocks"]})!=len(self.plan["blocks"]):
            raise ValueError("Некорректное расписание блоков")

    @classmethod
    def create(cls,path,plan,prep):
        path=Path(path).expanduser().resolve()
        path.mkdir(parents=True,exist_ok=False)
        write_json(path/"plan.json",plan)
        code=sha256(path/"plan.json")
        (path/"plan.sha256").write_text(f"{code}  plan.json\n",encoding="ascii")
        write_json(path/"study.json",dict(version=VERSION,id=path.name,plan_sha256=code,created=utc()))
        write_json(path/"budget.json",budget(plan))
        inputs=path/"inputs"
        inputs.mkdir()
        for name,lut in {**prep["thresholds"],**prep["references"]}.items():
            shutil.copyfile(lut.source_path,inputs/(name+".csv"))
        np.save(inputs/"voltage_mv.npy",prep["voltage"]["CMP_B"],allow_pickle=False)
        write_json(inputs/"files.json",{
            p.name:sha256(p) for p in inputs.iterdir() if p.is_file()
        })
        return cls(path)

    def voltage(self):
        files=read_json(self.path/"inputs/files.json")
        if (any(sha256(self.path/"inputs"/key)!=expected for key,expected in files.items())
                or any(files.get(name+".csv")!=value for name,value in self.common["lut_sha256"].items())):
            raise ValueError("Локальная копия калибровок повреждена")
        data=np.load(self.path/"inputs/voltage_mv.npy",allow_pickle=False)
        if (data.shape!=(1024,) or sha_hash(np.asarray(data,dtype="<f8").tobytes()).hexdigest()!=
                self.common["calibrated_axis_sha256"]):
            raise ValueError("Неверная ось калибровки")
        return data

    def folder(self,block):
        return self.path/"blocks"/block["id"]

    def status(self, block):
        return read_json(self.folder(block)/"block.json",{})

    def next_block(self):
        return next((b for b in self.plan["blocks"] if self.status(b).get("state")!="complete"),None)

    def points(self,block):
        return self.plan["rounds"][block["round"]]

    def prepare(self):
        cfg,limits,prep,current=preflight(pattern=self.common["pattern"],group=self.common["group"],
                         pixels=tuple(map(tuple,self.common["pixels"])) if self.plan["origin"]=="synthetic" else None)
        if digest(current)!=digest(self.common) or not np.array_equal(
                self.voltage(),prep["voltage"]["CMP_B"],equal_nan=True):
            raise ValueError("Текущая конфигурация, калибровка или активная маска расходятся с планом")
        return cfg,limits,prep


def expected_registers():
    data=dict(EO_cfg.DEFAULT_REGISTERS)
    for name,value in (("DAC_CMP_VB5",700),("DAC_CMP_BIAS_LSB_TR",3)):
        EO_cfg._pack_field(data,name,value)
    return bytes(data[i] for i in range(0x8000,0x803c))


def stock_profile(work):
    if work is None:
        raise ValueError("Для сравнения нужен каталог с подтвержденным штатным снимком приемки")
    commission=Commission(work)
    status=commission.status()
    if status.get("recovery_required"):
        raise ValueError("Приемка требует подтвержденного восстановления стенда")
    snapshot=MatrixSnapshot.from_json(commission.map_path)
    if snapshot.synthetic or any(w for i,w in enumerate(snapshot.words) if i%32<OWNED_COLUMN):
        raise ValueError("Сравнение с LEGACY доступно только для подтвержденной нулевой половины НИИСИ")
    kipix,_,receipt=commission._baseline()
    doc=read_json(receipt/"result.json")
    pins=doc["pins"]
    dcr=bytes.fromhex(doc["dcr_hex"])
    if (doc.get("snapshot_sha256")!=snapshot.digest or len(dcr)!=DCR.size or
            dcr[DL_OFFSET]&DL_MASK!=16 or pins.get("POL")!=0
            or doc.get("chip_id")!="C0FFEE02" or doc.get("server_version")!="2.00"):
        raise ValueError("Штатная передача требует C0FFEE02, Багет v2.00, POL=0 и DL=16")
    expected=expected_registers()
    # BIAS and the four global thresholds are overwritten; TR/reserved bits stay protected.
    programmable={0x14,0x18,0x1A,0x1C,0x1E}
    for i,(real,wanted) in enumerate(zip(kipix,expected)):
        mask=0 if i in programmable else 0xCF if i-1 in programmable else 0xFF
        if (real^wanted)&mask:
            raise ValueError(f"Защищенный KIPIX 0x{0x8000+i:04X} отличается от инициализации LEGACY")
    return dict(matrix_sha256=snapshot.digest,dcr_sha256=sha_hash(dcr).hexdigest(),
                kipix_image=kipix.hex(),server_version=doc["server_version"],
                adapter_revision=doc["adapter_revision"],niisi_zero_confirmed=True)


def validate_handoff(text, block):
    if not isinstance(text,str) or not text.strip():
        raise ValueError("Внесите наблюдение о завершенном сеансе, SHUTTER, ASIC и передаче управления")
    return dict(reference=text.strip(),expected_backend=block["backend"],confirmed_at=utc(),
                shutter_idle=True,asic_profile_restored=True,exclusive_owner_confirmed=True)


def chosen_options(block, setup):
    if "feature" in block:
        target=probe_options(block["feature"])
        if block["arm"]=="reference":
            return RunOptions()
        return replace(target,mode="DIRECT_FAST")
    if block["backend"]=="DIRECT_COMPAT":
        return RunOptions()
    return setup.options if setup else RunOptions(mode="DIRECT_FAST")


def intended_profile(block,setup,synthetic):
    if synthetic:
        return {"source":"synthetic"}
    if block["backend"]=="LEGACY":
        return {"source":"LEGACY","clocks":asdict(REFERENCE_CLOCKS),"controls":asdict(Controls())}
    return {"source":block["backend"],"options":asdict(chosen_options(block,setup)),
            "controls":asdict(Controls())}


def observe_native(native,timing):
    """Time the original operations and audit the acknowledged pixel cache."""
    for method in ("initialize_standard_configuration","configure_window","set_threshold","program_trim_map",
                   "program_scurve_pixel_configuration","program_noise_pixel_configuration",
                   "configure_test_pulse_amplitude"):
        call=getattr(native,method)
        def timed(*args,_call=call,_method=method,**kwargs):
            with meter(timing,_method):
                return _call(*args,**kwargs)
        setattr(native,method,timed)


class AuditedStand:
    def __init__(self,stand,native,prep,limits,timing):
        self.stand,self.native,self.timing=stand,native,timing
        self.active=tuple(p for p in limits.pixels if p not in prep["masked"])
        self.prior=None
        self.current_hash=None

    def acquire(self,mode,upper,trim,code,pixels,**options):
        frame=self.stand.acquire(mode,upper,trim,code,pixels,**options)
        tile=options.get("tile",())
        key=(mode,trim,tile,frame.details.get("configuration_sha256"))
        with meter(self.timing,"configuration_cache_audit"):
            if self.prior!=key:
                enable=set(tile)
                try:
                    image=tuple(self.native._current_pixel_configs[p] for p in self.active)
                    for pixel,raw,num in zip(self.active,image,trim):
                        fields=PIXEL_CODEC.unpack(raw)
                        if (fields["PX_CMPB_TR"]!=num or fields["PX_GAIN"]!=4 or
                                fields["PX_TST_EN"]!=int(pixel in enable) or
                                fields["PX_MASK"]!=int(not enable or pixel in enable)):
                            frame.details["config_mismatch"]=True
                            break
                    self.current_hash=digest(image)
                except (KeyError,ValueError):
                    frame.details["config_mismatch"]=True
                self.prior=key
            frame.details["owned_acknowledged_config_sha256"]=self.current_hash
        return frame


@contextmanager
def open_fixture(block, cfg, limits, prep, timing, *, fixture=None, direct=None, work=None,
                 setup=None, stock=None, handoff=None, stop=None):
    if fixture is not None:
        with fixture.open(prep,cfg,limits) as stand:
            yield stand,{"backend":block["backend"],"origin":"synthetic","clocks":asdict(REFERENCE_CLOCKS)}
        return
    if not stock or not handoff:
        raise ValueError("Для физического блока нужны подтвержденный снимок и передача управления")
    if block["backend"]=="LEGACY":
        backend=LegacyBackend(EXPOSURE_US,0,16,True,stop)
        timing.group="setup"
        with physical_owner(legacy=True), open_stand(prep,cfg,limits,profiler=timing) as stand:
            observe_native(stand.native,timing)
            yield AuditedStand(stand,stand.native,prep,limits,timing),dict(
                             backend.hardware_profile,clocks=asdict(REFERENCE_CLOCKS),
                             frequency_evidence=handoff["reference"],counter_setup_source="operator",
                             payload_evidence=stock)
        return
    options=chosen_options(block,setup)
    if options.mode!=block["backend"]:
        raise ValueError("В профиле задан другой аппаратный интерфейс")
    if options.mode=="DIRECT_FAST" and not (
            options.optimizations or options.clocks!=REFERENCE_CLOCKS or options.kipix_latch):
        raise ValueError("Для DIRECT_FAST выберите профиль хотя бы с одним проверенным ускорением")
    if setup is not None and asdict(setup.controls)!=asdict(Controls()):
        raise ValueError("Для сравнения нужны POL=0, DL=16 и SHUTTER=10000 мкс")
    has_owner=direct is not None
    owner=direct or DirectOwner(work=work,mode=block["backend"],authorized=True,stop=stop)
    try:
        if not has_owner:
            with meter(timing,"connection_and_diagnose"):
                owner.connect()
        def verify(engine):
            if (engine.snapshot.digest!=stock["matrix_sha256"] or
                    engine.expected_kipix.hex()!=stock["kipix_image"] or
                    sha_hash(engine.dcr).hexdigest()!=stock["dcr_sha256"]):
                raise ValueError("Живой профиль DIRECT отличается от штатного снимка")
            return engine.profiler
        profiler=owner._call(verify)
        old_record=profiler.record
        def record(name,seconds,sent=0,received=0,ok=True):
            old_record(name,seconds,sent,received,ok)
            timing.add(name,seconds,tx=sent,rx=received,error=not ok)
        owner._call(lambda _:setattr(profiler,"record",record))
        try:
            with meter(timing,"apply_checked_profile"):
                owner.apply(Controls(),options)
            bound=owner.backend()
            with bound.open(prep,cfg,limits) as stand:
                native=stand.adapter.native
                owner._call(lambda _:observe_native(native,timing))
                yield AuditedStand(stand,native,prep,limits,timing),dict(
                    bound.hardware_profile,profile_digest=bound.hardware_signature)
        finally:
            if not owner.failed:
                timing.group="shutdown"
                owner._call(lambda _:setattr(profiler,"record",old_record))
    finally:
        if not has_owner:
            with meter(timing,"restore_and_disconnect"):
                owner.close()


def profile_check(frame,common,test_point,n,synthetic):
    flags=np.asarray(frame.flags)
    valid=(flags&VALID)!=0
    evidence={}
    report=[]
    for label,mask in (
        ("missing_pixel", (flags&READ_ERROR)!=0),
        ("invalid_lfsr",(flags&INVALID_DECODE)!=0),
        ("saturated",(flags&SATURATED)!=0),
    ):
        count=int(np.count_nonzero(mask))
        if count:
            evidence[label]=count
            if label!="saturated":
                report.append(label)
    if evidence.get("missing_pixel",0)+evidence.get("invalid_lfsr",0)==0 and not valid.all():
        report.append("invalid_observation")
    if frame.details.get("exposure_s")!=common["shutter_us"]/1e6 or (
            "exposure_command_us" in frame.details and frame.details["exposure_command_us"]!=common["shutter_us"]):
        report.append("exposure_mismatch")
    if frame.details.get("counter")!=common["counter"]:
        report.append("counter_mismatch")
    if frame.details.get("config_mismatch") or (not synthetic and "configuration_sha256" in frame.details and
            not frame.details.get("configuration_sha256")):
        report.append("configuration_mismatch")
    if not synthetic or (flags & RAW_PRESENT).any():
        raw=np.asarray(frame.raw)
        mismatch=sum(decode_lfsr(int(word))[0]!=int(count)
                    for word,count in zip(raw[valid],np.asarray(frame.count)[valid]))
        if mismatch:
            evidence["raw_decode_mismatch"]=mismatch
            report.append("raw_decode_mismatch")
    if test_point["signal"] and frame.details.get("nominal_injections")!=common["nominal_pulses"]:
        report.append("stimulus_mismatch")
    if frame.details.get("adapter_recovery_events") or frame.details.get("upo_acquisition_attempt_count",1)>1:
        report.append("retry")
    evidence.update(technical=report,point_id=test_point["id"],signal=test_point["signal"],expected_pixels=n)
    return evidence


def metadata(path, common, block, study_id):
    return dict(id=path.name,mode="backend_benchmark",software_version=VERSION,source=block["backend"],
                acquisition_status="running",analysis_status="pending",active_pixels=common["pixels"],
                pixels=common["pixels"],masked=common["masked"],stages={},study_id=study_id,
                created=utc(),window=common["window"])


def point_document(p,common,trim_maps,backend):
    pixels=tuple(map(tuple,common["injection"] if p["injection"] else common["pixels"]))
    return dict(p,grid=[p["code"]],repeats=1,mode=("CMP_B",p["bias"]),
                pixel_indices=list(range(len(pixels))),physical_pixels=pixels,
                trim=trim_maps[p["map"]],upper=common["upper"],window=common["window"],
                exposure_us=common["shutter_us"],source=backend)


def measure(path, points, common, trim_maps, stand, profile, timing, stop, *, progress=None):
    n=len(common["pixels"])
    active=tuple(map(tuple,common["pixels"]))
    tile=tuple(map(tuple,common["injection"]))
    synthetic=profile.get("origin")=="synthetic"
    completed=0
    with Store(path/"raw/campaign.sqlite",profiler=timing) as db:
        for index,p in enumerate(points):
            name=p["id"]
            read_pixels=tile if p["injection"] else active
            if stop.is_set():
                raise StopRequested("Остановка перед следующим кадром")
            show=dict(phase=p["test"],comparator="CMP_B",bias_code=p["bias"],global_code=p["code"],
                      repeat=p["repeat"],num=int(p["map"]) if p["map"].isdigit() else None,
                      planned_stages=len(points),saved_stages=index,utc=utc())
            doc=point_document(p,common,trim_maps,profile["backend"])
            db.scan(name,doc)
            if (p["code"],0) in db.present(name):
                completed+=1
                if progress and (completed%10==0 or completed==len(points)):
                    progress(completed,len(points),p["test"])
                continue
            def shot():
                timing.start_frame(p["test"])
                start=perf_counter()
                try:
                    frame=stand.acquire(("CMP_B",p["bias"]),common["upper"],tuple(trim_maps[p["map"]]),
                        p["code"],read_pixels,amplitude=common["amplitude_index"] if p["injection"] else None,
                        signal=p["signal"],tile=tile if p["injection"] else ())
                finally:
                    span=perf_counter()-start
                    parts=timing.finish_frame(span)
                frame.details.update(benchmark_cycle_s=span,benchmark_parts_s=parts,benchmark_point=name)
                return frame
            frame=db.take(name,p["code"],0,len(read_pixels),shot,profile["backend"],
                assess=lambda frame:profile_check(frame,common,p,len(read_pixels),synthetic))
            completed+=1
            if index%10==0 or completed==len(points):
                with meter(timing,"progress_output"):
                    write_json(path/"metadata/progress.json",dict(show,group_shots_session=completed,
                               recent_frame_s=frame.details["benchmark_cycle_s"],pixel_samples_session=db.samples_saved))
                if progress:
                    progress(completed,len(points),p["test"])
            issues=frame.details["technical"]
            if any(issue in issues for issue in ("exposure_mismatch","counter_mismatch","configuration_mismatch",
                                                 "stimulus_mismatch")):
                raise RuntimeError("Параметры подтвержденного кадра расходятся с планом: "+", ".join(issues))
    return completed


def run_next(study, *, handoff=None, work=None, setup=None, stop=None, fixture=None,
             owner=None, progress=None, monitor=None, provider=None):
    stop=stop or Event()
    with lock(study.path/".owner.lock"):
        block=study.next_block()
        if block is None:
            raise ValueError("Все блоки завершены")
        synthetic=study.plan["origin"]=="synthetic"
        if synthetic!=(fixture is not None):
            raise ValueError("Источник кадров не соответствует типу исследования")
        if owner and block["backend"]!=owner.mode:
            raise ValueError("Активный владелец принадлежит другому интерфейсу")
        accepted=None if synthetic or provider else validate_handoff(handoff,block)
        stock=provider.stock if provider else None if synthetic else stock_profile(work)
        if not synthetic and stock!=study.plan["evidence"]["stock"]:
            raise ValueError("Штатный снимок отличается от зафиксированного в плане")
        cfg,limits,prep=study.prepare()
        path=study.folder(block)
        session=fresh_id()
        evidence=path/"sessions"/(session+".json")
        prior=study.status(block)
        intent=provider.intent(block) if provider else intended_profile(block,setup,synthetic)
        related=[prior]
        if "feature" not in block:
            related.extend(study.status(other) for other in study.plan["blocks"]
                           if "feature" not in other and other["backend"]==block["backend"])
        if any(v.get("profile_intent") is not None and
               digest(v["profile_intent"])!=digest(intent) for v in related):
            raise ValueError("Аппаратный профиль должен совпадать во всех основных блоках этого интерфейса")
        started=perf_counter()
        timing=Timing()
        context=metadata(path,study.common,block,study.manifest["id"])
        write_json(path/"metadata/campaign.json",context)
        document=dict(block,origin=study.plan["origin"],state="running",utc=utc(),session=session,
                      plan_sha256=study.manifest["plan_sha256"],handoff=accepted)
        document.update({k:prior[k] for k in ("physical_id","hardware","profile_intent") if k in prior})
        write_json(evidence,document)
        write_json(path/"block.json",document)
        try:
            connect=perf_counter()
            session_context=provider.open(block,cfg,limits,prep,timing) if provider else open_fixture(
                block,cfg,limits,prep,timing,fixture=fixture,direct=owner,work=work,setup=setup,
                stock=stock,handoff=accepted,stop=stop)
            with session_context as (stand,profile):
                timing.interval("connection_profile_preparation",perf_counter()-connect)
                physical_id=digest({k:v for k,v in profile.items() if k not in (
                    "evidence_dir","accepted_grants","baseline_receipt_sha256","frequency_evidence")})
                if prior.get("physical_id") not in (None,physical_id):
                    raise ValueError("Для возобновления нужен тот же аппаратный профиль блока")
                document.update(hardware=profile,physical_id=physical_id,profile_intent=intent,hardware_session=session)
                write_json(evidence,document)
                write_json(path/"block.json",document)
                if monitor and block["id"] and not synthetic:
                    try:
                        monitor(path,study.path/"blocks")
                    except OSError as error:
                        document["monitor_error"]=str(error)
                completed=measure(path,study.points(block),study.common,study.plan["maps"],stand,
                                  profile,timing,stop,progress=progress)
            document.update(state="complete",frames=completed,raw_sha256=sha256(path/"raw/campaign.sqlite"))
        except BaseException as error:
            document.update(state="interrupted",error=str(error),error_type=type(error).__name__)
            raise
        finally:
            hardware=document.get("hardware",{})
            if owner is None and hardware.get("evidence_dir") and document.get("hardware_session")==session:
                origin=Path(hardware["evidence_dir"])
                target=path/"direct_evidence"/session
                if origin.is_dir() and not target.exists():
                    try:
                        shutil.copytree(origin,target)
                        document["copied_direct_evidence"]=str(target.relative_to(path))
                    except OSError as error:
                        document["evidence_copy_error"]=str(error)
            context["acquisition_status"]=document["state"]
            document.update(wall_s=perf_counter()-started,finished=utc())
            write_json(path/"metadata/campaign.json",context)
            write_json(evidence,document)
            write_json(evidence.with_name(session+".timing.json"),timing.report())
            write_json(path/"block.json",document)
        return document


def read_pilot_samples(path,grid,common,*,allow_missing=False):
    """Verify point identity and read only actual paid frames; do not impute."""
    database=Path(path)/"raw/campaign.sqlite"
    if not database.is_file():
        if allow_missing:return {},list(grid)
        raise ValueError("Нет сохраненных измерений пилота")
    samples={}; missing=[]
    trim_maps=maps(common["pixels"])
    slots={tuple(pixel):i for i,pixel in enumerate(common["pixels"])}
    with Store(database,read_only=True) as db:
        docs=dict(db.scan_docs())
        for p in grid:
            name=p["id"]
            if name in docs and digest(docs[name])!=digest(point_document(p,common,trim_maps,"LEGACY")):
                raise ValueError(f"Сохраненная точка {name} не соответствует профилю пилота")
            frame=db.frame(name,p["code"],0)
            if frame is None:
                missing.append(p);continue
            if name not in docs or frame.details.get("technical"):
                raise ValueError(f"В пилоте зафиксировано техническое нарушение: {name}")
            value=frame.mean_input()
            if p["injection"]:
                if len(value)!=len(common["injection"]):raise ValueError(f"Размер кадра {name}")
                expanded=np.full(len(common["pixels"]),np.nan)
                for pixel,count in zip(common["injection"],value):
                    expanded[slots[tuple(pixel)]]=count
                value=expanded
            if len(value)!=len(common["pixels"]):raise ValueError(f"Размер кадра {name}")
            samples.setdefault(p["arm"],{})[p["code"]]=value
    if missing and not allow_missing:
        raise ValueError(f"Отсутствуют {len(missing)} измерений пилота")
    return samples,missing


def run_pilot(path, *, work=None, handoff=None, pattern="all", group=0, step=16, stop=None, progress=None,
              provider=None, resume=False, allow_legacy_migration=False):
    """Reuse verified coarse points; add bounded local refinement with stable IDs."""
    cfg,limits,prep,common=preflight(pattern=pattern,group=group)
    stock=provider.stock if provider else stock_profile(work)
    block=dict(id="PILOT",backend="LEGACY")
    accepted=None if provider else validate_handoff(handoff,block)
    timing=Timing(); stop=stop or Event(); path=Path(path)
    path.mkdir(parents=True,exist_ok=resume)
    request=dict(common_sha256=digest(common),stock=stock,step=step)
    saved=read_json(path/"pilot_request.json",None)
    grid=pilot_grid(common,step)
    if saved is not None and saved!=request:
        raise ValueError("Аппаратный профиль или сетка пилота изменились")
    if saved is None and (path/"raw/campaign.sqlite").exists():
        if not allow_legacy_migration:
            raise ValueError("Для продолжения пилота нужны исходные настройки")
        # Only a caller that validated the old comparison manifest may migrate.
        read_pilot_samples(path,grid,common)
    write_json(path/"pilot_request.json",request)
    def acquire_missing(points):
        _,missing=read_pilot_samples(path,points,common,allow_missing=True)
        if not missing:
            if progress:progress(len(points),len(points),points[0]["test"])
            return 0
        context=provider.open(block,cfg,limits,prep,timing) if provider else open_fixture(
            block,cfg,limits,prep,timing,stock=stock,handoff=accepted)
        with context as (stand,profile):
            # measure checks identity and skips all paid points.
            measure(path,points,common,maps(common["pixels"]),stand,profile,timing,stop,progress=progress)
        return len(missing)
    new_coarse=acquire_missing(grid)
    samples,_=read_pilot_samples(path,grid,common)
    _,coarse_diagnostics=analyze_pilot(samples,common)
    refine=refine_pilot_grid(common,grid,samples)
    write_json(path/"pilot_analysis.json",dict(method=PILOT_METHOD,coarse=coarse_diagnostics,
              refinement=refine,state="refining",coarse_frames=len(grid)))
    new_refine=acquire_missing(refine) if refine else 0
    final,_=read_pilot_samples(path,grid+refine,common)
    anchors,diagnostics=analyze_pilot(final,common)
    write_json(path/"pilot_analysis.json",dict(method=PILOT_METHOD,coarse=coarse_diagnostics,
              refined=diagnostics,refinement=refine,state="complete",coarse_frames=len(grid),
              refinement_frames=len(refine),reused_coarse=len(grid)-new_coarse,new_coarse=new_coarse,
              new_refinement=new_refine))
    write_json(path/"pilot.json",dict(origin="hardware",common_sha256=digest(common),stock=stock,anchors=anchors,
               method=PILOT_METHOD,raw_sha256=sha256(path/"raw/campaign.sqlite"),handoff=accepted))
    write_json(path/"pilot_timing.json",timing.report())
    return path/"pilot.json"
