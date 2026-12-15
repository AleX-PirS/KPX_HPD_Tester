"""Small physical verification using the scientific stand adapter and complete FIFO frames."""

from dataclasses import asdict, replace
from time import perf_counter

import numpy as np

from calibration_campaign.backend import INVALID_DECODE, READ_ERROR, SATURATED, VALID
from calibration_campaign.settings import Limits, Settings, prepare
from calibration_campaign.storage import utc, write_json
from mgpd_direct.adaptive import make_adapter
from mgpd_direct.kpx import Controls
from mgpd_direct.matrix import COUNTERS
from mgpd_direct.protocol import Opcode, SafetyError
from mgpd_direct.registers import DCR, DL_MASK, DL_OFFSET, OMR, KIPIX_DACS, dac_fields
from .session import BASE, BASE_CLOCKS, READY_SCHEMA, SHUTTER_US, VB5


CHANNELS=("CD","BC","AB")
STEPS=("Подключение и исходные регистры","Конфигурация и обратное чтение DCR/OMR",
       "Запись и чтение KIPIX","Фон и SHUTTER","Инжекция и три FIFO",
       "Отклик на порог и NUM","Повторяемость","Восстановление рабочего профиля")


class StepLog:
    def __init__(self,path,notify):
        self.path,self.notify=path,notify
        self.rows=[dict(operation=label,status="not_run") for label in STEPS]
        self.started=perf_counter()
        self.status="running"
        self.check=None
        self.store()

    def store(self):
        report=dict(status=self.status,steps=self.rows,utc=utc(),elapsed_s=perf_counter()-self.started,
                    informative_point=self.check,clock_commands=asdict(BASE_CLOCKS),
                    clock_measured=False,applied_matrix_bitwise_readback=False)
        write_json(self.path,report)
        return report

    def mark(self,i,state,started=None,**result):
        row=dict(operation=STEPS[i],status=state,**result)
        if started is not None:
            row["seconds"]=perf_counter()-started
        self.rows[i]=row
        self.store()
        if self.notify:
            self.notify(row)


def get_settings(settings=None, *, shutter_us=SHUTTER_US):
    return replace(settings or Settings.from_user(),exposure_s=shutter_us/1e6,
                   experimental_delta_tiles=False)


def brief(full,pixels):
    summary={}
    for channel,name in zip(COUNTERS,CHANNELS):
        values=[full.count(channel,row,column) for column,row in pixels]
        summary[name]=dict(bytes=len(full.buffers[COUNTERS.index(channel)]),
            positive=sum(value is not None and value>0 for value,_ in values),
            invalid=sum(value is None for value,_ in values),
            saturated=sum(flag for _,flag in values))
    return summary


def _net(frame, background):
    valid=(frame.flags&VALID)!=0
    valid&=(background.flags&VALID)!=0
    valid&=((frame.flags|background.flags)&(SATURATED|INVALID_DECODE|READ_ERROR))==0
    values=np.full(len(valid),np.nan)
    values[valid]=frame.count[valid].astype(float)-background.count[valid]
    return values


def run_check(owner,settings=None,notify=None):
    if owner.working is None:
        raise ValueError("Выберите stock.cfg и примите его как рабочий профиль")
    if owner.status()["recovery_required"]:
        raise SafetyError("Восстановите физический стенд после предыдущего сбоя")
    cfg=get_settings(settings)
    limits=Limits()
    prepared=prepare(cfg,limits)
    ids=tuple(p for p in limits.pixels if p not in prepared["masked"])
    if not ids:
        raise ValueError("Маска исключила все пиксели МИФИ")
    amp=cfg.scurve_amplitudes_mv.index(80)
    mode=("CMP_B",300)
    upper=prepared["upper"]["CMP_B"]
    normal=(16,)*len(ids)
    trim_cases=[(0,)*len(ids),(31,)*len(ids)]
    if not set(range(400,751)).intersection(np.flatnonzero(np.isfinite(prepared["voltage"]["CMP_B"]))):
        raise ValueError("Для CMP_B нет калибровки в проверяемом диапазоне")
    def work(_):
        owner._checks=owner._config=None
        owner._options=BASE
        log=StepLog(owner._out/"stand_check.json",notify)
        active=0
        started=perf_counter()
        frames=0
        last_counts={}
        complete=False

        def step(i):
            nonlocal active,started
            active=i
            started=perf_counter()
            log.mark(i,"running")

        def done(**details):
            log.mark(active,"passed",started,**details)

        def stop():
            if owner.stop is not None and owner.stop.is_set():
                raise StopIteration

        def shot(code,trim=normal,*,inject=False,pair=False):
            nonlocal frames,last_counts
            stop()
            frame=stand.acquire(mode,upper,trim,code,ids,signal=inject,
                 amplitude=amp if inject or pair else None,tile=ids if inject or pair else ())
            frames+=1
            counts=brief(engine.last_frame,ids)
            if any(row["bytes"]!=2048 or row["invalid"] for row in counts.values()):
                raise SafetyError("Неполный FIFO или недопустимое слово LFSR в активной области")
            owner._completed_frames+=1
            item=dict(frames=frames,channels=counts,global_code=code,num=trim[0],injection=inject,
                      capture_id=frame.details["attempt_id"])
            last_counts=item
            log.mark(active,"running",started,**item)
            return frame,counts

        def finish():
            step(7)
            owner._finish_stock(engine)
            done(matrix=engine.snapshot.digest,dcr=engine.dcr.hex(),kipix=engine.expected_kipix.hex(),
                 matrix_readback=False,frames=frames)

        engine=None
        try:
            step(0)
            done(**owner._diagnosis,kipix_hex=owner._stock_kipix.hex())
            stop()
            step(1)
            engine=owner._start_writes(owner._link,owner._profiler,owner._journal)
            engine.switch_options(BASE)
            engine._set_frequency(BASE_CLOCKS.configure)
            engine.set_manual_polarity(0)
            engine.set_manual_dl(16)
            engine.authorize_exposure(SHUTTER_US)
            engine.staged=engine.snapshot
            engine.commit()
            done(matrix=engine.installed_digest,expected_dcr=engine.dcr.hex(),
                 readback_dcr=engine.transport.spi_read(Opcode.READ_ARRAY,DCR.address,DCR.size).hex(),
                 matrix_readback=False,omr=f"{engine.transport.read_register(OMR):012X}")
            step(2)
            engine.set_scientific_vb5()
            stand=make_adapter(engine,owner._out,prepared,cfg,limits,
                               "baget_v200_v063_check",owner._grants)
            # The normal adapter uses precisely the same analog and matrix paths as a campaign.
            stand.configure(*mode,upper)
            bias=KIPIX_DACS["DAC_CMP_BIAS_LSB"]-0x8000
            read=engine.expected_kipix
            done(written={"VB5":700,"BIAS_LSB":300},readback={"VB5":dac_fields(*read[VB5:VB5+2])[0],
                 "BIAS_LSB":dac_fields(*read[bias:bias+2])[0]},kipix_hex=read.hex())
            step(3)
            shot(750)
            shot(400)
            done(**last_counts,exposure_us=SHUTTER_US)
            step(4)
            winner=None
            # A bounded search around the usual calibrated region, then the established full range.
            for code in (560,584,536,608,512,632,488,656,464,680,440,704,416,728,400,750):
                background,_=shot(code,pair=True)
                signal,counts=shot(code,inject=True)
                net=_net(signal,background)
                supported=np.isfinite(net)&(net>=20)
                if supported.sum()>=max(1,min(8,len(ids)//4)):
                    winner=(code,background,signal,net)
                    done(**last_counts,responding_pixels=int(supported.sum()),nominal_pulses=prepared["nominal_n"])
                    break
            if winner is None:
                log.mark(active,"unconfirmed",started,reason="Недостаточный сигнальный отклик",**last_counts)
                finish()
                log.status="inconclusive"
                owner._checks=log.store()
                return owner._checks
            code,background,reference,net=winner
            log.check=dict(global_code=code,amplitude_index=amp)
            step(5)
            good=np.isfinite(net)&(net>=20)
            pivot=float(np.nanmedian(net[good]))
            threshold_response=None
            for other in (750 if code<625 else 400,400 if code<625 else 750):
                tested_background,_=shot(other,pair=True)
                tested_signal,_=shot(other,inject=True)
                value=_net(tested_signal,tested_background)
                pair=good&np.isfinite(value)
                if pair.any() and np.nanmedian(abs(value[pair]-net[pair]))>=max(10,.12*pivot):
                    threshold_response=other
                    break
            trim_response=None
            for trim in trim_cases:
                variant_background,_=shot(code,trim,pair=True)
                variant_signal,_=shot(code,trim,inject=True)
                value=_net(variant_signal,variant_background)
                pair=good&np.isfinite(value)
                if pair.any() and np.nanmedian(abs(value[pair]-net[pair]))>=max(8,.08*pivot):
                    trim_response=trim[0]
                    break
            if threshold_response is None or trim_response is None:
                log.mark(active,"unconfirmed",started,threshold_response=threshold_response,trim_response=trim_response,
                         reason="Сдвиг порога или NUM не идентифицирован по измеренным отсчетам",**last_counts)
            else:
                done(threshold_response=threshold_response,trim_response=trim_response,**last_counts)
            step(6)
            repeated=[_net(shot(code,inject=True)[0],background) for _ in range(3)]
            medians=[float(np.nanmedian(row[good])) for row in repeated]
            repeat_ok=all(np.isfinite(v) and abs(v-pivot)<=max(12,.15*pivot) for v in medians)
            if repeat_ok:
                done(signal_net_median=medians,**last_counts)
            else:
                log.mark(active,"unconfirmed",started,signal_net_median=[
                    v if np.isfinite(v) else None for v in medians],**last_counts)
            finish()
            complete=threshold_response is not None and trim_response is not None and repeat_ok
            log.status="passed" if complete else "inconclusive"
            report=log.store()
            owner._checks=report
            if complete:
                controls=Controls(0,16,SHUTTER_US)
                if owner._stock_pol==0 and owner._stock_dcr[DL_OFFSET]&DL_MASK==16:
                    owner._config=owner._apply(engine,controls,BASE)
                write_json(owner._out/"verified_check.json",dict(schema=READY_SCHEMA,source=owner._stock,
                           snapshot_sha256=engine.snapshot.digest,checks=report,
                           initial=dict(owner._diagnosis,kipix_hex=owner._stock_kipix.hex())))
            return report
        except StopIteration:
            if log.rows[active]["status"]=="running":
                log.mark(active,"not_run",started,reason="Остановка на границе кадра")
            if engine is not None:
                finish()
            log.status="stopped"
            owner._checks=log.store()
            return owner._checks
        except BaseException as error:
            log.mark(active,"failed",started,error=str(error),frames=frames)
            log.status="failed"
            log.store()
            raise

    with owner._manual():
        return owner._call(work)
