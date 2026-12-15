"""Physical scientific comparison over one common pilot and immutable grid.

The caller owns handoff/UI. No acceptance receipts or implicit LEGACY fallback.
"""
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path

from backend_benchmark.acquire import AuditedStand, Study, observe_native, run_next, run_pilot
from backend_benchmark.plan import build, preflight
from backend_benchmark.report import render
from backend_benchmark.timing import Timing
from calibration_campaign.interfaces import StopRequested
from calibration_campaign.storage import digest, read_json, utc, write_json
from mgpd_direct.kpx import Controls
from mgpd_direct.protocol import SafetyError
from .diagnostics import attach
from .science_reference import shortened_maj
from .session import BASE, BASE_CLOCKS, FULL_FAST


class PhysicalStudy:
    def __init__(self, *, stock, legacy, direct, handoff, stop):
        self.stock=stock
        self.legacy=legacy
        self.direct=direct
        self.handoff=handoff
        self.stop=stop

    def options(self,block):
        return BASE if block['backend']=='DIRECT_COMPAT' else replace(FULL_FAST,clocks=BASE_CLOCKS)

    def intent(self,block):
        name=block['backend']
        return dict(source=name,clocks=asdict(BASE_CLOCKS),controls=asdict(Controls()),
                    **({'options':asdict(self.options(block))} if name!='LEGACY' else {}))

    @contextmanager
    def open(self,block,cfg,limits,prep,timing):
        if self.stop.is_set():raise StopRequested('Остановка перед следующим блоком')
        name=block['backend']
        if name=='LEGACY':
            backend=self.legacy()
            if backend.stock!=self.stock:
                raise SafetyError('Исходные регистры LEGACY изменились между блоками')
            with backend.open(prep,cfg,limits,profiler=timing) as stand:
                native=stand.stand.native
                observe_native(native,timing)
                yield AuditedStand(stand,native,prep,limits,timing),dict(backend.hardware_profile,
                    backend=name,clocks=asdict(BASE_CLOCKS),fclk_measured_mhz=None,
                    sclk_source='operator_mgpdlab_1mhz')
            return
        self.handoff(name)
        owner=self.direct()
        try:
            owner.connect()
            observed=owner.stock_reference()
            for k in ('matrix_sha256','dcr_sha256','kipix_image','pol','dac_code_dl'):
                if observed[k]!=self.stock[k]:raise SafetyError(f'DIRECT: исходный профиль отличается: {k}')
            owner.apply(Controls(),self.options(block))
            bound=owner.backend()
            profiler=owner._profiler
            old=profiler.record
            def record(label,seconds,sent=0,received=0,ok=True):
                old(label,seconds,sent,received,ok)
                timing.add(label,seconds,tx=sent,rx=received,error=not ok)
            owner._call(lambda _:setattr(profiler,'record',record))
            try:
                with bound.open(prep,cfg,limits) as stand:
                    native=stand.adapter.native
                    owner._call(lambda _:observe_native(native,timing))
                    yield AuditedStand(stand,native,prep,limits,timing),bound.hardware_profile
            finally:
                if not owner.failed:owner._call(lambda _:setattr(profiler,'record',old))
        finally:
            if owner._thread and not owner.failed:owner.close()


def run_full_comparison(path,profile,provider,notify,*,include_fast=True):
    path=Path(path).resolve();path.mkdir(parents=True,exist_ok=False);attach(path)
    cfg,limits,prep,common=preflight()
    names=('DIRECT_COMPAT','DIRECT_FAST') if include_fast else ('DIRECT_COMPAT',)
    state=path/'comparison.json'
    request=dict(version='v7.2c',scope='full_physical_science',profile=profile,stock=provider.stock,
                 comparison=list(names),clocks=asdict(BASE_CLOCKS),state='running')
    write_json(state,request)
    try:
        pilot=run_pilot(path/'pilot',provider=provider,stop=provider.stop,
                      progress=lambda i,n,_:notify('Пилот LEGACY',i,n))
        evidence=read_json(pilot)
        plan=build(profile,common,evidence['anchors'],comparison=names,origin='hardware',
                   evidence=dict(stock=provider.stock,pilot_sha256=digest(evidence)))
        study=Study.create(path/'study',plan,prep)
        while block:=study.next_block():
            run_next(study,provider=provider,stop=provider.stop,
                progress=lambda i,n,test:notify(f"{block['id']} · {test}",i,n))
        for name in ('LEGACY',)+names:
            timing=Timing()
            with provider.open(dict(id='MAJ',backend=name),cfg,limits,prep,timing) as (stand,hardware):
                folder=path/'calibration'/name
                shortened_maj(folder,study,stand,hardware,timing,provider.stop,
                              lambda label,i,n:notify(f'{name} · {label}',i,n))
                write_json(folder/'timing.json',timing.report())
        output=render(study)
        write_json(state,dict(request,state='complete',report=str(output.relative_to(path)),utc=utc()))
        return output
    except BaseException as error:
        write_json(state,dict(request,state='interrupted',error=str(error),utc=utc()))
        raise
