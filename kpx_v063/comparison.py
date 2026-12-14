"""Automatic physical pilot, fixed study and standard v06.2 analysis."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

from backend_benchmark.acquire import AuditedStand, Study, observe_native, run_next, run_pilot
from backend_benchmark.plan import Criteria, budget, build, pilot_grid, preflight
from backend_benchmark.report import render
from backend_benchmark.timing import meter
from calibration_campaign.interfaces import StopRequested
from calibration_campaign.storage import digest, read_json, write_json
from mgpd_direct.kpx import Controls
from mgpd_direct.protocol import SafetyError
from .legacy import SnapshotLegacy
from .session import BASE, BASE_CLOCKS, QuickOwner


class Provider:
    def __init__(self, *, receipt, working, stop, handoff, fast=None):
        self.stock=receipt[0]
        self.receipt,self.working,self.stop,self.handoff=receipt,working,stop,handoff
        self.fast=fast
        self.active_surface=None

    def intent(self,block):
        name=block["backend"]
        if name=="LEGACY":
            return dict(source=name,clocks=asdict(BASE_CLOCKS),controls=asdict(Controls()))
        options=self.fast if name=="DIRECT_FAST" else BASE
        if options is None or (name=="DIRECT_FAST" and options not in self.receipt[2]):
            raise SafetyError("DIRECT_FAST требует отдельной проверки этого ускорения")
        return dict(source=name,options=asdict(options),controls=asdict(Controls()))

    def switch(self,name):
        surface="LEGACY" if name=="LEGACY" else "DIRECT"
        if surface!=self.active_surface:
            # Every prior context has closed and restored before requesting a handoff.
            if not self.handoff(surface):
                raise StopRequested("Сравнение остановлено перед переключением интерфейса")
            self.active_surface=surface

    @contextmanager
    def open(self,block,cfg,limits,prep,timing):
        name=block["backend"]
        self.intent(block)
        self.switch(name)
        if self.stop.is_set():
            raise StopRequested("Остановка перед началом блока")
        if name=="LEGACY":
            backend=SnapshotLegacy(working=self.working,stock=self.stock,stop=self.stop)
            with backend.open(prep,cfg,limits,profiler=timing) as stand:
                native=stand.stand.native
                observe_native(native,timing)
                yield AuditedStand(stand,native,prep,limits,timing),dict(
                    backend.hardware_profile,clocks=asdict(BASE_CLOCKS),
                    clock_source="legacy_fclk_commands_and_mgpdlab_sclk_setting",fclk_measured_mhz=None)
            return
        owner=QuickOwner(ipv4=self.stock["ipv4"],working=self.working,stop=self.stop)
        try:
            with meter(timing,"connection_and_diagnose"):
                owner.connect()
                owner.reuse_check(self.receipt)
            profiler=owner._profiler
            original=profiler.record
            def record(name,seconds,sent=0,received=0,ok=True):
                original(name,seconds,sent,received,ok)
                timing.add(name,seconds,tx=sent,rx=received,error=not ok)
            owner._call(lambda _:setattr(profiler,"record",record))
            with meter(timing,"apply_checked_profile"):
                owner.apply(Controls(),self.fast if name=="DIRECT_FAST" else BASE)
            backend=owner.backend()
            with backend.open(prep,cfg,limits) as stand:
                native=stand.adapter.native
                owner._call(lambda _:observe_native(native,timing))
                yield AuditedStand(stand,native,prep,limits,timing),dict(
                    backend.hardware_profile,profile_digest=backend.hardware_signature)
        finally:
            timing.group="shutdown"
            with meter(timing,"restore_and_disconnect"):
                if not owner.failed:
                    owner.close()
                elif owner._thread is not None:
                    owner._thread.join()


def compare(path,profile,interfaces,provider,notify,*,resume=False):
    path=Path(path)
    if resume:
        study=Study(path)
        if study.plan["origin"]!="hardware" or study.plan["evidence"]["stock"]!=provider.stock:
            raise SafetyError("Для продолжения требуется тот же профиль стенда")
    else:
        _,_,prep,common=preflight()
        pilot_path=path.with_name(path.name+"_pilot")
        notify("Пилот LEGACY",0,len(pilot_grid(common)))
        provider.switch("LEGACY")
        started=perf_counter()
        pilot=run_pilot(pilot_path,stop=provider.stop,provider=provider,
                        progress=lambda n,nmax,_:notify("Пилот LEGACY",n,nmax))
        evidence=read_json(pilot)
        plan=build(profile,common,evidence["anchors"],comparison=interfaces,origin="hardware",
                   criteria=Criteria(accepted=True),evidence=dict(stock=provider.stock,pilot=str(pilot),
                   pilot_sha256=digest(evidence),criteria_source="predeclared_v062_defaults"))
        study=Study.create(path,plan,prep)
        pilot_wall=perf_counter()-started
        estimate=budget(plan,{"LEGACY":pilot_wall/len(pilot_grid(common))})
        estimate.update(source="pilot_wall_and_direct_planning_scenario",legacy_pilot_wall_s=pilot_wall)
        write_json(study.path/"budget.json",estimate)
        notify(f"План сохранен. Оценка {estimate['seconds']/60:.0f} мин",0,estimate["frames"])
    while block:=study.next_block():
        if provider.stop.is_set():
            raise StopRequested(f"Остановка перед следующим блоком. {study.path}")
        label=f'{block["id"]} {block["backend"]}'
        notify(label,0,len(study.points(block)))
        run_next(study,stop=provider.stop,provider=provider,
                 progress=lambda n,nmax,test:notify(f"{label} {test}",n,nmax))
    return render(study)
