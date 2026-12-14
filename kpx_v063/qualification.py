"""Optional functional checks of the exact accelerated profiles already in v06.2."""

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from calibration_campaign.settings import Limits, prepare
from calibration_campaign.storage import digest, write_json
from mgpd_direct.adaptive import make_adapter
from mgpd_direct.kpx import Controls
from mgpd_direct.probes import probe_options
from mgpd_direct.protocol import SafetyError
from .check import _net, brief, get_settings
from .session import BASE, BASE_CLOCKS


LABELS={"skip_reload":"Повторное использование CFG","omit_500ms":"Пауза 500 мс",
        "omit_50ms":"Пауза 50 мс","hold_fclk":"Удержание FCLK","group_i2c":"Группировка I2C",
        "sclk_5":"SCLK 5 МГц","25_5":"FCLK 25 МГц / SCLK 5 МГц"}


def candidate(feature):
    proposed=probe_options(feature)
    clocks=proposed.clocks if feature=="25_5" else replace(BASE_CLOCKS,sclk=proposed.clocks.sclk)
    return replace(proposed,mode="DIRECT_FAST",clocks=clocks)


def qualify(owner,feature,settings=None,notify=None):
    if not owner._checks or owner._checks["status"]!="passed":
        raise SafetyError("Сначала выполните базовую проверку")
    option=candidate(feature)
    key=digest(asdict(option))
    cfg=get_settings(settings)
    limits=Limits()
    prep=prepare(cfg,limits)
    ids=tuple(p for p in limits.pixels if p not in prep["masked"])
    code=owner._checks["informative_point"]["global_code"]
    amp=owner._checks["informative_point"]["amplitude_index"]

    def trial(engine):
        owner._accepted_options.pop(key,None)
        owner._config=None
        owner._options=BASE
        owner._apply(engine,Controls(),BASE)
        engine.set_scientific_vb5()
        stand=make_adapter(engine,owner._out,prep,cfg,limits,"baget_v200_v063_probe",owner._grants)
        upper=prep["upper"]["CMP_B"]
        mode=("CMP_B",300)
        stand.configure(*mode,upper)
        rows=[]
        nets=[]
        for arm,profile in (("reference",BASE),("candidate",option)):
            engine.switch_options(profile)
            engine.installed_digest=None
            backgrounds={}
            signals=[]
            # Repeated shots, changed G and NUM, plus return to the original point.
            for index,(g,num,signal) in enumerate(((code,16,False),(code,16,True),(code,16,True),
                    (750 if code<625 else 400,16,False),(750 if code<625 else 400,16,True),
                    (code,0,False),(code,0,True),(code,16,True))):
                if owner.stop is not None and owner.stop.is_set():
                    break
                began=perf_counter()
                frame=stand.acquire(mode,upper,(num,)*len(ids),g,ids,signal=signal,amplitude=amp,tile=ids)
                checks=brief(engine.last_frame,ids)
                row=dict(arm=arm,index=index,signal=signal,global_code=g,num=num,
                         seconds=perf_counter()-began,channels=checks,
                         attempt_id=frame.details["attempt_id"],status="running")
                rows.append(row)
                if notify:
                    notify(dict(operation=LABELS[feature],**row))
                if any(c["bytes"]!=2048 or c["invalid"] for c in checks.values()):
                    raise SafetyError("Ускорение вернуло неполный или некорректный FIFO")
                if signal:
                    signals.append(_net(frame,backgrounds[g,num]))
                else:
                    backgrounds[g,num]=frame
            nets.append(signals)
            if owner.stop is not None and owner.stop.is_set():
                break
        status="stopped" if len(rows)<16 else "unconfirmed"
        metrics=[]
        if len(nets)==2 and len(rows)==16:
            for a,b in zip(*nets):
                valid=np.isfinite(a)&np.isfinite(b)
                good=valid&(a>=20)
                chosen=good if good.sum()>=8 else valid
                delta=float(np.median(np.abs(a[chosen]-b[chosen]))) if chosen.any() else None
                scale=float(np.median(abs(a[chosen]))) if chosen.any() else 0
                metrics.append(dict(comparable=int(valid.sum()),positive=int(good.sum()),difference=delta,
                                    within_tolerance=delta is not None and delta<=max(12,.15*scale)))
            if metrics[0]["positive"]>=8 and all(m["within_tolerance"] for m in metrics):
                status="passed"
        owner._finish_stock(engine)
        owner._config=owner._apply(engine,Controls(),BASE)
        result=dict(feature=feature,status=status,options=asdict(option),frames=rows,metrics=metrics,
                    oscilloscope_verified=False,scope="functional_test_of_the_exact_profile")
        write_json(owner._out/f"probe_{feature}.json",result)
        if status=="passed":
            owner._accepted_options[key]=option
        return result

    with owner._manual():
        return owner._call(trial)
