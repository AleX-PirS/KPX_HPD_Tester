"""Run an automated scientific reference over one official MGPDLab session."""

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from backend_benchmark.acquire import AuditedStand, Study, measure, observe_native, run_next, run_pilot
from backend_benchmark.plan import budget, build, codes_near, make_points, pilot_grid, point, preflight
from backend_benchmark.report import render
from backend_benchmark.timing import Timing
from calibration_campaign.backend import SATURATED
from calibration_campaign.counting import Counts, maj_table
from calibration_campaign.interfaces import StopRequested
from calibration_campaign.storage import Store, digest, lock, read_json, utc, write_json
from mgpd_direct.kpx import Controls
from mgpd_direct.protocol import SafetyError
from .diagnostics import attach, note
from .session import BASE_CLOCKS


class StudySession:
    """Track benchmark timing while keeping the same Stand and UPO process."""
    def __init__(self, backend):
        self.stock=backend.stock
        self.timing=Timing()
        self.stand=None
        self.profile=dict(backend.hardware_profile,clocks=asdict(BASE_CLOCKS),
                          clock_source="legacy_fclk_commands_and_mgpdlab_sclk_setting",fclk_measured_mhz=None)

    def interval(self,*args):
        self.timing.interval(*args)

    def command(self,*args):
        self.timing.command(*args)

    def intent(self,block):
        if block["backend"]!="LEGACY":
            raise SafetyError("Эталон использует штатный MGPDLab")
        return dict(source="LEGACY",clocks=asdict(BASE_CLOCKS),controls=asdict(Controls()))

    @contextmanager
    def open(self,block,_cfg,_limits,_prep,timing):
        self.intent(block)
        self.timing=timing
        yield self.stand,self.profile


def shortened_maj(path, study, stand, profile, timing, stop, notify):
    """One-point Maj over all NUM values, followed by paid local noise scans."""
    common=study.common
    axes=study.voltage()
    g=int(study.plan["anchors"]["noise"]["300/16"])
    if not np.isfinite(axes[g]):
        raise ValueError("Для выбранного опорного GLOBAL нужна калиброванная шкала")
    db_path=path/"raw/campaign.sqlite"
    n=len(common["pixels"])
    trims={str(num):[num]*n for num in range(32)}
    training=make_points([point("MAJ",g,num=num,arm="fit") for num in range(32)],n)
    measure(path,training,common,trims,stand,profile,timing,stop,
            progress=lambda j,total,_:notify("Калибровка · 32 кода NUM",j,total))
    means=np.full((n,32,1),np.nan)
    saturated=np.zeros(means.shape,dtype=int)
    with Store(db_path,read_only=True) as db:
        for i,p in enumerate(training):
            frame=db.frame(p["id"],g,0)
            means[:,i,0]=frame.mean_input()
            saturated[:,i,0]=(frame.flags&SATURATED)!=0
    ranking,choices,positive,ambiguous,_,sat=maj_table(Counts(means,saturated,np.zeros_like(means)),
                                                     (g,),(axes[g],),axes[g])
    supported=positive[:,0]&~sat[:,0]
    selected=np.where(supported,choices[:,0],-1)
    installed=np.where(supported,selected,16)
    grid=codes_near(g,7)
    validation=make_points([point("MAJ_VALIDATION",code,num=arm,arm=arm)
                            for arm in ("base","maj") for code in grid],n)
    for p in validation:
        p["id"]="V"+p["id"][1:]
    measure(path,validation,common,{"base":[16]*n,"maj":installed.tolist()},stand,profile,timing,stop,
            progress=lambda j,total,_:notify("Калибровка · шумовой контроль",j,total))
    peaks={}
    with Store(db_path,read_only=True) as db:
        for arm in ("base","maj"):
            values=np.array([db.frame(p["id"],p["code"],0).mean_input() for p in validation if p["arm"]==arm])
            best=np.argmax(np.where(np.isfinite(values),values,-1),axis=0)
            maximum=values[best,np.arange(n)]
            valid=supported & (best>0)&(best<len(grid)-1)&np.isfinite(maximum)&(maximum>0)
            peaks[arm]=np.where(valid,np.asarray(grid)[best],-1)
    paired=(peaks["base"]>=0)&(peaks["maj"]>=0)
    def spread(arm):
        return float(np.std(axes[peaks[arm][paired]],ddof=1)) if paired.sum()>1 else None
    data=dict(method="fixed_target_maj_abstain",target_global=g,target_mv=float(axes[g]),grid=grid,
              frames=len(training)+len(validation),pixels=common["pixels"],selected_num=selected.tolist(),
              installed_num=installed.tolist(),positive=ranking[0]["positive"],
              ambiguous=int((ambiguous[:,0]&supported).sum()),supported=int(supported.sum()),
              paired_inner_noise_peaks=int(paired.sum()),peak_global={k:v.tolist() for k,v in peaks.items()},
              local_peak_sd_mv={arm:spread(arm) for arm in peaks},
              condition="maxima within local measured range; -1 is unavailable")
    write_json(path/"calibration.json",data)


def run_reference(path,profile,backend,notify):
    path=Path(path).resolve()
    attach(path)
    path.mkdir(parents=True,exist_ok=True)
    with lock(path/".reference.lock"):
        return _reference(path,profile,backend,notify)


def _reference(path,profile,backend,notify):
    cfg,limits,prep,common=preflight()
    request=dict(profile=profile,stock=backend.stock,common_sha256=digest(common),scope="legacy_reference")
    state_path=path/"reference.json"
    initial=read_json(state_path,None)
    if initial is not None and any(initial.get(k)!=v for k,v in request.items()):
        raise SafetyError("Для продолжения нужны те же профиль, CFG и регистры")
    study_path=path/"study"
    cal_path=path/"calibration"
    if initial is None and any((path/name).exists() for name in ("pilot","study","calibration")):
        raise ValueError("Этот каталог относится к другому измерению")
    write_json(state_path,dict(request,state="running",utc=utc()))
    provider=StudySession(backend)
    try:
        with backend.open(prep,cfg,limits,profiler=provider) as stand:
            native=stand.stand.native
            observe_native(native,provider)
            provider.stand=AuditedStand(stand,native,prep,limits,provider)
            if (study_path/"study.json").is_file():
                study=Study(study_path)
            else:
                size=len(pilot_grid(common))
                started=perf_counter()
                pilot=run_pilot(path/"pilot",stop=backend.stop,provider=provider,resume=True,
                                progress=lambda i,n,_:notify("Пилот LEGACY",i,n))
                evidence=read_json(pilot)
                plan=build(profile,common,evidence["anchors"],origin="hardware",reference_only=True,
                           evidence=dict(stock=backend.stock,pilot_sha256=digest(evidence)))
                study=Study.create(study_path,plan,prep)
                elapsed=perf_counter()-started
                if elapsed>0:
                    forecast=budget(plan,{"LEGACY":elapsed/size})
                    write_json(study.path/"budget.json",forecast)
            while block:=study.next_block():
                if backend.stop.is_set():
                    raise StopRequested("Остановка перед следующим блоком LEGACY")
                label=block["id"]
                run_next(study,stop=backend.stop,provider=provider,
                         progress=lambda i,n,test:notify(f"{label} · {test}",i,n))
            if not (cal_path/"calibration.json").is_file():
                provider.timing=Timing()
                shortened_maj(cal_path,study,provider.stand,provider.profile,provider.timing,backend.stop,notify)
                write_json(cal_path/"timing.json",provider.timing.report())
        note("LEGACY · формирование научного отчета")
        report=render(study)
    except BaseException as error:
        write_json(state_path,dict(request,state="interrupted",utc=utc(),error=str(error)))
        raise
    write_json(state_path,dict(request,state="complete",utc=utc(),report=str(report.relative_to(path)),
                               calibration="calibration/calibration.json"))
    return report


def run_simulated_study(path,profile,stop,notify):
    from backend_benchmark.cli import demo_study
    from backend_benchmark.demo import Synthetic
    from backend_benchmark.plan import PHYSICAL
    attach(path)
    study=demo_study(path,profile,comparison=PHYSICAL[1:])
    while block:=study.next_block():
        if stop.is_set():
            raise StopRequested("Остановка моделирования перед следующим блоком")
        offset=study.plan["blocks"].index(block)
        run_next(study,fixture=Synthetic(seed=1729+offset),stop=stop,
                 progress=lambda i,n,test:notify(f"{block['id']} · {test}",i,n))
    cfg,limits,prep=study.prepare()
    for i,name in enumerate(PHYSICAL):
        with Synthetic(seed=1900+i).open(prep,cfg,limits) as stand:
            result=path/"calibration"/name
            shortened_maj(result,study,stand,dict(origin="synthetic",backend=name),Timing(),stop,
                          lambda label,j,n:notify(f"{name} · {label}",j,n))
    return render(study)
