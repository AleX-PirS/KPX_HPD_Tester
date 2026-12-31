"""Read-only identification, explicit profile adoption and guarded physical sessions."""

from contextlib import ExitStack, contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass, replace
from hashlib import sha256
from ipaddress import IPv4Address
from pathlib import Path
from queue import Empty
import platform
from threading import Thread
import time
from types import SimpleNamespace

from calibration_campaign.interfaces import StopRequested
from calibration_campaign.release import verify_release
from calibration_campaign.settings import CURRENTS
from calibration_campaign.storage import digest, fresh_id, read_json, utc, write_json
from mgpd_direct.acceptance import _bench_lease, _check_stable_pins, _inspect, _open_pair, _pins_idle
from mgpd_direct.adaptive import EXACT_FIELDS, pixel_policy
from mgpd_direct.engine import Journal
from mgpd_direct.kpx import Controls, DirectBackend, DirectOwner
from mgpd_direct.matrix import MatrixSnapshot, WIN205_CFG_TRAILER
from mgpd_direct.profiling import OperationProfile
from mgpd_direct.protocol import BagetTransport, Opcode, SafetyError, SpiClocks, VERSIONS
from mgpd_direct.registers import Action, DCR, DL_MASK, DL_OFFSET, KIPIX, KIPIX_DACS, KIPIX_ENABLE, State, Status, dac_fields, dac_bytes
from mgpd_direct.sequence import SequenceEngine, SequenceLink
from mgpd_direct.sequence_plan import BIAS, DACS, NUM_FIELDS, REFERENCE_CLOCKS, RunOptions
from mgpd_direct.snapshot import import_stock_payload, reconstruct_stock_export
from mgpd_direct.stock_compat import ICR_OBSERVED, StockCompatEngine
from . import VERSION
from .diagnostics import WireJournal, observe_owner


BASE_CLOCKS = replace(REFERENCE_CLOCKS,configure=100)
BASE = RunOptions(clocks=BASE_CLOCKS)
# The full v7.2c path starts at the tested 25/5 MHz operating point.
# Retain the old BASE for historical diagnostic and legacy workflows.
FULL_CLOCKS = replace(BASE_CLOCKS, exposure=25, readout=25,
                      sclk=SpiClocks(5, 5, 5))
FULL_COMPAT = RunOptions(clocks=FULL_CLOCKS)
FULL_FAST = RunOptions(clocks=FULL_CLOCKS, mode="DIRECT_FAST", skip_reload=True,
                       omit_500ms=True, omit_50ms=True, hold_fclk=True)
CFG_RISK = ("Совместимость v2.00: штатный CFG 4100 байт, наблюдаемая особенность эха. "
            "Корректность записи проверяется по FSM и пространственному отклику. "
            "Исправление памяти конкретной сборки ПЛК не подтверждено.")
SHUTTER_IDLE = 1
SHUTTER_US = 10000
VB5 = KIPIX_DACS["DAC_CMP_VB5"]-KIPIX.address
BIAS_OFFSET = KIPIX_DACS[BIAS]-KIPIX.address
READY_SCHEMA = "kpx-v063-observed-check"
UNCERTAIN = "kpx-v063-uncertain"  # existing markers must remain recoverable
CFG_BLOCKED = ("Прямая запись CFG остановлена перед отправкой. "
               "На Багет v2.00 зарегистрировано повреждение ответа, безопасная запись CFG через DIRECT не подтверждена.")
LEGACY_ACTION = "Восстановите профиль через штатный MGPDLab и используйте LEGACY."
RECOVERY_ACTION = "Отключите DIRECT, восстановите профиль через MGPDLab, закройте MGPDLab и проверьте восстановление."


def app_home():
    return Path.home()/".kpx-hpd-tester-v063"


@dataclass(frozen=True)
class WorkingMatrix:
    matrix: MatrixSnapshot
    provenance: dict

    @classmethod
    def load(cls, path):
        path=Path(path)
        # A stock GUI export and a captured SPI payload are both proposed images.
        if path.suffix.lower() in (".bin",".payload"):
            matrix=import_stock_payload(path)
            provenance=dict(origin="STOCK_SPI_PAYLOAD",applied_state_verified=False)
        else:
            matrix,provenance=reconstruct_stock_export(path)
        return cls(matrix,provenance)

    def store(self, path):
        write_json(Path(path),dict(matrix=self.matrix.document(),provenance=self.provenance))

    @classmethod
    def restore(cls, path):
        doc=read_json(Path(path))
        m=doc["matrix"]
        snapshot=MatrixSnapshot(tuple(m["words"]),m["source"],m["synthetic"])
        if snapshot.synthetic or snapshot.digest!=m["sha256_words_le"]:
            raise ValueError("Поврежден сохраненный рабочий профиль матрицы")
        return cls(snapshot,doc["provenance"])


def check_vendor_closed(selected=None):
    """Catch the known local Windows client before touching the PLC."""
    if platform.system()!="Windows":
        return
    import psutil
    selected_name=Path(selected).name.casefold() if selected else None
    for process in psutil.process_iter(["name"]):
        name=(process.info["name"] or "").lower()
        if name.endswith(".exe") and (name==selected_name or "mgpdlab" in name or name in (
                "mgpd.exe","sila_mgpd.exe","mgpdlab_2.05.exe","mgpd32x32v2.exe")):
            raise SafetyError("Закройте штатное окно MGPDLab перед прямым подключением")


def live_read(link, profiler):
    transport=BagetTransport(link,profiler=profiler,sclk=getattr(link,"probe_sclk",SpiClocks()))
    expected=SimpleNamespace(server_version="2.00",adapter_revision=1,shutter_idle=SHUTTER_IDLE)
    found=_inspect(transport,expected,require_idle=False)
    kipix=transport.spi_read(Opcode.READ_ARRAY,KIPIX.address,KIPIX.size)
    return dict(found,server_version="2.00",adapter_revision=1),kipix


def require_working_idle(found):
    pins=found["pins"]
    required={"PCB":1,"VA":1,"VD":1,"SS":1,"POR":1,"RST":1,
              "SHTR":SHUTTER_IDLE,"CTRL":0,"CSEL":0,"M1":0}
    bad=[f"{k}={pins.get(k)} (ожидается {value})"
         for k,value in required.items() if pins.get(k)!=value]
    if pins.get("POL") not in (0,1) or "BP" not in pins:
        bad.append("нет корректного POL или BP")
    status=Status(int(found["icr"],16))
    unexpected=status.word & ~ICR_OBSERVED
    if unexpected:
        bad.append(f"неожиданные биты ICR=0x{unexpected:08X}")
    if not status.shutter_wait_empty:
        bad.append(f"FSM={status.state.name}, FIFO=0x{status.buffers:02X}")
    if bad:
        expected="SHUTTER_WAIT, пустые FIFO, SHTR=1, CTRL=0 и штатные GPIO"
        error=SafetyError(", ".join(bad))
        error.expected=expected
        error.icr_details=status.describe()
        raise error
    return status


def same_registers(first, second):
    a=first.copy()
    b=second.copy()
    for doc in (a,b):
        doc["icr"]=int(doc["icr"],16)&~int(Action.INIT_FINISH)
    return a==b


class QuickLink(SequenceLink):
    kipix_addresses=SequenceLink.kipix_addresses | {KIPIX.address+VB5,KIPIX.address+VB5+1}
    single_frame=None
    stock_cfg_enabled=False

    @property
    def matrix_transfer_available(self):
        return self.stock_cfg_enabled or super().matrix_transfer_available

    def _stock_cfg_packet(self, line, payload):
        # Scope the known stock operation to the confirmed v2.00 profile, an
        # exact locally staged image, its fixed trailer and its configuration
        # gate. Never accept arbitrary oversized writes or other malformed echoes.
        expected = (f"SPI WRITE CMD 120 ADDR 4660 SIZE 4100 FRQ "
                    f"{self.plan.clocks.sclk.config} MHz\r\n").encode("ascii")
        return (self.stock_cfg_enabled and self.write_permitted and self.single_frame is None
                and self.last_icr == 0x17550000 and line == expected
                and isinstance(self.cfg,bytes) and payload == self.cfg
                and len(payload) == 4100 and payload.endswith(WIN205_CFG_TRAILER))

    def send(self, packet, timeout):
        if self.stock_cfg_enabled:
            head, delim, payload = packet.partition(b"\r\n")
            if head.startswith(b"SPI WRITE CMD 120 ") or len(payload)>4096:
                if not delim or not self._stock_cfg_packet(head+delim,payload):
                    raise SafetyError("CFG: неверный профиль, образ, длина или состояние конфигурационного FIFO")
        return super().send(packet,timeout)

    def matches_stock_cfg_reply(self,line,payload,reply):
        return (self._stock_cfg_packet(line,payload) and
                reply == WIN205_CFG_TRAILER+line[4:])

    def observe_exchange(self,command,response,accepted,payload_size,expected_size):
        super().observe_exchange(command,response,accepted,payload_size,expected_size)
        self.last_exchange["utc"]=utc()
        if command.startswith(b"SPI WRITE CMD 120 ") and payload_size==4100:
            self.last_exchange["observed_cfg_echo_anomaly"] = (response == WIN205_CFG_TRAILER+command[4:])
            if accepted and self.last_exchange["observed_cfg_echo_anomaly"]:
                WireJournal(self.wire_log.path.with_name("cfg_echo.jsonl")).append(dict(utc=utc(),event="known_stock_cfg_echo",accepted=True,
                    meaning="echo_only_not_configuration_success",response_hex=response.hex()))
        if accepted and expected_size==4 and command.startswith(b"SPI READ CMD 3 ADDR 0 SIZE "):
            if not hasattr(self,"icr_log"):
                self.icr_log=WireJournal(self.wire_log.path.with_name("icr.jsonl"))
            word=self.last_icr
            try:
                status=Status(word).describe()
            except ValueError:
                status=dict(icr=f"0x{word:08X}",fsm="unknown",buffers=f"0x{(word>>16)&255:02X}")
            self.icr_log.append(dict(utc=self.last_exchange["utc"],**status))

    def _permits(self,packet):
        if self.single_frame is not None:
            return self.single_frame.permits(packet)
        if self.stock_cfg_enabled and self.write_permitted and self.kipix_transaction==(KIPIX_ENABLE,0xA5):
            expected=f"SPI WRITE CMD 18 ADDR {KIPIX_ENABLE} SIZE 1 FRQ {self.plan.clocks.sclk.registers} MHz\r\n".encode()+b"\xa5"
            if packet==expected:
                return self.last_icr in (0x01550000,0x01550200)
        return super()._permits(packet)


class QuickEngine(SequenceEngine):
    def __init__(self,*args,vb5_original,**kwargs):
        self.vb5_original=vb5_original
        self.kipix_activated=False
        super().__init__(*args,**kwargs)
        # Keep older isolated test/staged entrypoints unchanged. The new
        # operator path uses the physical semantics recovered from the capture.
        if self.link.stock_cfg_enabled:
            self.shutter_level=0
            self.ctrl_after_configuration=True
            self.link.shutter_level=0
            self.link.allow_counter_rearm=True
            self.link.allow_crw_stop=True

    def _matches_config_gate(self,status,expected_enable,flag_values):
        if self.link.stock_cfg_enabled:
            wanted=0x17550000 if flag_values==(0x55,) else 0x17950000
            return status.word==wanted
        return super()._matches_config_gate(status,expected_enable,flag_values)

    def _wait(self,state,predicate,phase,**options):
        if self.link.stock_cfg_enabled:
            if phase=="new_data":
                options["timeout"]=4.5
            elif phase=="analog_idle":
                options["timeout"]=1.5
            elif phase=="post_readout":
                options["timeout"]=6.0
            elif phase.startswith("stock_") or phase.startswith("before_stock_") or phase.startswith("after_stock_"):
                options["timeout"]=1.0
        return super()._wait(state,predicate,phase,**options)

    def _exposure_wait(self,seconds):
        super()._exposure_wait(seconds)
        if self.link.stock_cfg_enabled:
            self._record("stop_crw")
            self.transport.stop_crw()

    def _strobe(self,action):
        if self.link.stock_cfg_enabled and action==Action.READOUT_ENABLE:
            # Original v2.05 and the successful v06.6 path read the three
            # FIFOs directly after this verified strobe, without a new state wait.
            status=self._read_status()
            if not status.readout_pending:
                raise SafetyError(f"READOUT_ENABLE refused at ICR={status.word:#010x}")
            return self._stock_write(status,action)
        return super()._strobe(action)

    def _configure(self,*,force=False):
        if not self.link.stock_cfg_enabled:
            return super()._configure(force=force)
        if force or self.installed_digest!=self.staged.digest:
            return StockCompatEngine._configure(self,force=True)
        # Reuse an acknowledged image, not a merely selected file. A freshly
        # committed matrix is already initialized, while a readout clears bit 9.
        if self.transport.spi_read(Opcode.READ_ARRAY, DCR.address, DCR.size) != self.dcr:
            raise SafetyError("DCR изменился перед повторным кадром")
        status=self._read_status()
        if not status.shutter_wait_empty or status.word&~ICR_OBSERVED:
            raise SafetyError(f"Подготовка счетчиков: неожиданный ICR={status.word:#010x}")
        if status.idle_ready:
            return False
        self._record("rearm_counters")
        self._stock_write(status,Action.MATRIX_CLEAR)
        transient=int(Action.MATRIX_CLEAR)
        def checked(s):
            if s.word&~(ICR_OBSERVED|transient):
                raise SafetyError(f"Повторная подготовка: неожиданный ICR={s.word:#010x}")
            return not s.init_complete and s.buffers==0x55
        cleared=self._wait(State.MATRIX_CLR_FINISH,checked,"rearm_clear_finish",timeout=1.0)
        self._stock_write(Status(cleared.word&~transient),Action.INIT_FINISH)
        self._wait(State.SHUTTER_WAIT,lambda s:s.idle_ready and not s.word&~ICR_OBSERVED,
                   "rearm_init_finish",timeout=1.0)
        return False

    def apply_kipix(self, *, expected, target):
        if len(target)!=KIPIX.size:
            raise SafetyError("Неверная длина KIPIX")
        vb5_code,_=dac_fields(target[VB5],target[VB5+1])
        if vb5_code not in (self.vb5_original,700):
            raise SafetyError("Допустим исходный VB5 или штатный код 700")
        return super().apply_kipix(expected=expected,target=target)

    def set_scientific_vb5(self):
        old=self.expected_kipix
        if dac_fields(old[BIAS_OFFSET],old[BIAS_OFFSET+1])[1]!=3:
            raise SafetyError("Проверьте штатный DAC_CMP_BIAS_LSB_TR=3 в MGPDLab")
        self._set_frequency(self.plan.clocks.configure)
        if self.link.stock_cfg_enabled and not self.kipix_activated:
            self._manual_idle()
            self._write_kipix_verified_policy(KIPIX_ENABLE,0xA5)
            if self.transport.spi_read(Opcode.READ_ARRAY,KIPIX.address,KIPIX.size)!=old:
                raise SafetyError("KIPIX изменился после штатной активации")
            self.kipix_activated=True
            self._record("kipix_activation_command_ack",address=KIPIX_ENABLE,value=0xA5)
        value=dac_bytes(700,old[VB5+1])
        target=old[:VB5]+value+old[VB5+2:]
        self.apply_kipix(expected=old,target=target)


def policy():
    """Allowed domains, never recorded as hardware acceptance results."""
    dacs={f"dac:{name}":(CURRENTS if name==BIAS else range(1024)) for name in DACS}
    for name,codes in EXACT_FIELDS.items():
        dacs[f'{"num" if name in NUM_FIELDS else "pixel"}:{name}']=codes
    return dacs


class QuickOwner(DirectOwner):
    link_type = QuickLink
    initial_plan = BASE
    def __init__(self, *, ipv4, working=None, stop=None, logs=None, leases=None, clock=time, selected_vendor=None, enable_stock_cfg=False):
        super().__init__(work=None,stop=stop)
        ip=IPv4Address(ipv4)
        if ip.is_unspecified or ip.is_loopback or ip.is_multicast or ip.is_reserved:
            raise ValueError("Укажите IPv4 ПЛК стенда")
        self.ipv4=str(ip)
        self.working=working
        self.logs=Path(logs) if logs is not None else app_home()/"sessions"
        self.leases=Path(leases) if leases is not None else Path.home()/".mgpd-direct-r02"
        self.clock=clock
        self.selected_vendor=selected_vendor
        self.enable_stock_cfg=bool(enable_stock_cfg)
        self._grants=policy()
        self._options=BASE
        self._checks=None
        self._accepted_options={}
        self._diagnosis=None
        self._engine=None
        self._marker=None
        self._tracked=False
        self._background_taken=False
        self._background_reference=None
        self._completed_frames=0
        self.diagnostics=None
        self._link=None

    def connect(self):
        observe_owner(self)
        check_vendor_closed(self.selected_vendor)
        if self._thread is not None:
            raise SafetyError("Откройте новый сеанс после отключения")
        contract=verify_release(allow_user_profiles=getattr(self,"user_profiles_editable",False))
        self._thread=Thread(target=self._serve,args=(contract,),name="kpx-v063-owner")
        self._thread.start()
        return self._ready.result()

    def _serve(self,contract):
        self._out=self.logs/fresh_id()
        phase="connection"
        try:
            self._out.mkdir(parents=True,exist_ok=False)
            profiler=OperationProfile()
            journal=Journal(self._out/"events.jsonl",profiler=profiler)
            with _bench_lease(self.leases,self.ipv4) as marker, ExitStack() as stack:
                self._marker=marker
                check_vendor_closed(self.selected_vendor)
                control,data=_open_pair(stack,self.ipv4,journal)
                matrix=None if self.working is None else self.working.matrix
                link=self.link_type(control,data,matrix,b"",WireJournal(self._out/"wire.jsonl",profiler),plan=self.initial_plan)
                self._link,self._profiler,self._journal=link,profiler,journal
                initial,kipix=live_read(link,profiler)
                # _inspect has checked the exact build, adapter V.01, demo OFF,
                # C0FFEE02 and OMR. The actual write path rechecks idle/pins/profile.
                link.stock_cfg_enabled=(self.enable_stock_cfg and
                    initial["server_build"]==VERSIONS["2.00"].decode("ascii"))
                self._diagnosis=initial
                self._stock_kipix=kipix
                self._stock_dcr=bytes.fromhex(initial["dcr_hex"])
                self._stock_pol=initial["pins"]["POL"]
                self._contract=contract
                self._stock=self._identity(initial,kipix)
                write_json(self._out/"before.json",dict(initial,kipix_hex=kipix.hex(),source="live_read"))
                self._ready.set_result(self._state())
                phase="ready"
                while True:
                    call,future=self._queue.get()
                    if call is None:
                        if self._engine is not None:
                            self._finish_stock(self._engine)
                        link.check_streams()
                        break
                    try:
                        result=call(self._engine)
                    except BaseException as error:
                        self.diagnostics=self.failure_details(error,phase)
                        error.check_diagnostics=self.diagnostics
                        with self._mutex:
                            self._error=error
                        future.set_exception(error)
                        raise
                    future.set_result(result)
                link.close()
                if self._tracked:
                    marker.unlink()
                write_json(self._out/"timing.json",profiler.document("BAGET_DIRECT"))
            result=dict(state="closed",verified_working_profile=self._tracked,reports=self._results)
            write_json(self._out/"result.json",result)
            self._done.set_result(result)
        except BaseException as error:
            if self.diagnostics is None:
                self.diagnostics=self.failure_details(error,phase)
            error.check_diagnostics=self.diagnostics
            try:
                if self._tracked and self._marker is not None:
                    saved=read_json(self._marker,{})
                    if saved:
                        write_json(self._marker,dict(saved,error=str(error),
                                  phase=self._engine.phase if self._engine else phase,state="recovery_required"))
                if self._out.is_dir():
                    write_json(self._out/"result.json",dict(state="failed",error=str(error),
                               recovery_required=self._tracked and self._marker.exists(),details=self.diagnostics))
            except (OSError,ValueError):
                # The pre-write marker still blocks further access if logging failed.
                pass
            with self._mutex:
                self._error=error
            if not self._ready.done():
                self._ready.set_exception(error)
            while True:
                try:
                    _,future=self._queue.get_nowait()
                except Empty:
                    break
                if future is not None:
                    future.set_exception(error)
            self._done.set_exception(error)

    def _identity(self, live, kipix):
        return digest(dict(ipv4=self.ipv4,build=live["server_build"],
            matrix=None if self.working is None else self.working.matrix.digest,
            dcr=live["dcr_hex"],kipix=kipix.hex()))

    def failure_details(self,error,phase):
        engine=self._engine
        link=self._link
        last_word=link.last_icr if link is not None else None
        try:
            icr=Status(last_word).describe() if last_word is not None else {}
        except ValueError:
            icr=dict(icr=f"0x{last_word:08X}",fsm="неизвестно",
                     buffers=f"0x{(last_word >> 16)&255:02X}",init_complete=int(bool(last_word & Action.INIT_FINISH)))
        recorded=getattr(error,"icr_details",None) or icr
        return dict(operation=getattr(error,"operation",None) or getattr(engine,"failed_phase",None)
                    or getattr(engine,"phase",None) or phase, **recorded,
                    expected=getattr(error,"expected","Точный ответ ПЛК и штатное состояние текущей операции"),
                    failed_condition=str(error),
                    icr_wait_history=getattr(error,"icr_wait_history",[]),
                    icr_wait_elapsed_s=getattr(error,"icr_wait_elapsed_s",None),
                    next_action=getattr(error,"next_action",RECOVERY_ACTION if self._tracked else
                                        "Проверьте соединение и штатное состояние в MGPDLab."),
                    exchange={} if link is None else link.last_exchange,
                    omr=None if self._diagnosis is None else self._diagnosis["omr"],
                    dcr=None if self._diagnosis is None else self._diagnosis["dcr_hex"],
                    gpio=None if self._diagnosis is None else self._diagnosis["pins"],
                    kipix_hex=None if self._diagnosis is None else self._stock_kipix.hex(),
                    completed_frames=self._completed_frames,
                    session_folder=str(self._out))

    def adopt_matrix(self,working):
        def adopt(_):
            if self._tracked or self._engine is not None:
                raise SafetyError("Для смены рабочего CFG завершите текущую серию")
            if self.working is None or self.working.matrix.digest!=working.matrix.digest:
                self._background_reference=None
            self.working=working
            self._link.snapshot=working.matrix
            self._stock=self._identity(self._diagnosis,self._stock_kipix)
            return self._state()
        with self._manual():
            return self._call(adopt)

    def _state(self):
        f=self._diagnosis
        engine=self._engine
        current=Status(self._link.last_icr if self._link.last_icr is not None else int(f["icr"],16))
        return dict(f,chip_id="C0FFEE02",fsm=current.state.name,server=f["server_build"],
                    status_icr=current.describe(),cfg_transfer_available=self._link.matrix_transfer_available,
                    preconfigured_series_available=bool(self.working and current.shutter_wait_empty and
                        (current.init_complete or self._background_reference==self.working.matrix.digest) and
                        not self._tracked and not self._marker.exists() and self._stock_pol==0 and
                        f["pins"].get("SHTR")==1 and f["pins"].get("CTRL")==0),
                    preconfigured_background_available=bool(self.working and current.idle_ready and
                        not self._background_taken and not self._tracked and not self._marker.exists() and
                        self._stock_pol==0 and f["pins"].get("SHTR")==1 and f["pins"].get("CTRL")==0),
                    pol=self._stock_pol if engine is None else engine.accepted_pins["POL"],
                    dac_code_dl=(self._stock_dcr if engine is None else engine.dcr)[DL_OFFSET]&DL_MASK,
                    shutter_us=SHUTTER_US if engine is None else engine.link.exposure_us,
                    fclk_mhz=None if engine is None else engine.frequency,
                    recovery_required=bool(self._marker and self._marker.exists() and not self._tracked),
                    working_matrix=None if self.working is None else self.working.matrix.digest,
                    checks=None if self._checks is None else self._checks["status"])

    def status(self):
        with self._manual():
            return self._call(lambda engine:self._state())

    def diagnose(self):
        def read(_):
            live,kipix=live_read(self._link,self._profiler)
            state=require_working_idle(live)
            return dict(chip_id=live["chip_id"],server=live["server_build"],registers=live,
                        kipix_sha256=sha256(kipix).hexdigest(),icr=state.describe(),
                        matches_initial=same_registers(live,self._diagnosis) and kipix==self._stock_kipix,
                        cfg_readback=False,direct_cfg_available=self._link.matrix_transfer_available,
                        session_folder=str(self._out))
        with self._manual():
            report=self._call(read)
            write_json(self._out/"stand_diagnostic.json",report)
            return report

    def recover(self,*,automatic=False,progress=None):
        """Verify a manual restore or finish a provable counter-only transition."""
        from .preconfigured import RearmingWire, commit_rearm, status_poller
        def stage(text):
            if progress is not None:
                progress(text)
        if self._tracked:
            raise SafetyError("Завершите текущий сеанс")
        def clear(_):
            saved=read_json(self._marker,{})
            if saved.get("schema")!=UNCERTAIN:
                raise SafetyError("Нет аварийной записи, относящейся к этому сеансу KPX")
            if self.working is None:
                raise SafetyError("Выберите тот рабочий CFG, который был принят до сбоя")
            counter_only=saved.get("source")=="preconfigured_background"
            if automatic and not counter_only:
                raise SafetyError("В этой операции мог измениться CFG или KIPIX. Примените исходный профиль в MGPDLab, закройте его и подтвердите восстановление.")
            stage("Восстановление · чтение регистров и GPIO")
            current,kipix=live_read(self._link,self._profiler)
            state=Status(int(current["icr"],16))
            sticky=(automatic and state.state is State.MATRIX_CLR_FINISH and state.buffers==0x55
                    and not state.init_complete and not state.word & ~(ICR_OBSERVED | int(Action.MATRIX_CLEAR)))
            if sticky:
                # Check GPIO with the same rules as idle; only the FSM is temporarily different.
                require_working_idle(dict(current,icr="01550000"))
            else:
                require_working_idle(current)
            if saved.get("source")=="LEGACY_LOCAL":
                old=(saved.get("matrix_sha256"),saved.get("dcr_sha256"),saved.get("kipix_sha256"))
                now=(self.working.matrix.digest,sha256(bytes.fromhex(current["dcr_hex"])).hexdigest(),
                     sha256(kipix).hexdigest())
                if old!=now:
                    raise SafetyError("При восстановлении LEGACY отличаются CFG, DCR или KIPIX")
            else:
                if saved.get("pins")!=current["pins"]:
                    differing=[key for key,v in current["pins"].items() if (saved.get("pins") or {}).get(key)!=v]
                    raise SafetyError("GPIO отличаются от исходного состояния: "+", ".join(differing))
                if saved.get("profile")!=self._identity(current,kipix):
                    raise SafetyError("Не совпадает рабочий CFG, версия ПЛК, DCR или KIPIX с состоянием до сбоя")
            if sticky:
                if saved.get("recovery_init_dispatched"):
                    raise SafetyError("Ранее отправленный INIT_FINISH не подтвержден. Восстановите профиль в MGPDLab.")
                stage("Восстановление · завершение очистки счетчиков")
                sclk=saved.get("sclk_mhz",1)
                if sclk not in (1,5):
                    raise SafetyError("Неизвестный SCLK прерванного сеанса")
                gate=RearmingWire(sclk)
                self._link.single_frame=gate
                transport=BagetTransport(self._link,clock=self.clock.monotonic,profiler=self._profiler,
                                         sclk=SpiClocks(sclk,sclk,sclk))
                wait=status_poller(self,gate,transport,sclk,lambda:"Восстановление счетчиков",.010)
                write_json(self._marker,dict(saved,recovery_init_dispatched=True,recovery_started=utc()))
                try:
                    commit_rearm(gate,transport,wait,clear_first=None)
                finally:
                    self._link.single_frame=None
                previous=current
                current,new_kipix=live_read(self._link,self._profiler)
                require_working_idle(current)
                if new_kipix!=kipix or current["pins"]!=previous["pins"] or self._identity(current,new_kipix)!=saved["profile"]:
                    raise SafetyError("Профиль изменился при завершении очистки счетчиков")
            self._diagnosis=current
            self._stock_kipix=kipix
            self._stock_dcr=bytes.fromhex(current["dcr_hex"])
            self._stock_pol=current["pins"]["POL"]
            # Matrix restoration is an explicit operator action, with no undocumented readback.
            write_json(self._out/"recovery.json",dict(utc=utc(),restored_matrix_declared=not automatic,
                       method="complete_counter_clear" if sticky else "verified_idle",
                       registers_and_idle_verified=True,current_icr=current["icr"],previous=saved))
            if automatic:
                self._background_reference=self.working.matrix.digest
            self._marker.unlink()
            stage("Восстановление · проверка завершена")
            return self._state()
        with self._manual():
            return self._call(clear)

    def _start_writes(self,link,profiler,journal):
        if self._engine is not None:
            return self._engine
        if self.working is None:
            raise SafetyError("Сначала выберите и примите рабочий CFG")
        if self._marker.exists():
            raise SafetyError("Сначала восстановите штатный профиль после предыдущего сбоя")
        live,kipix=live_read(link,profiler)
        require_working_idle(live)
        if not same_registers(live,self._diagnosis) or kipix!=self._stock_kipix:
            raise SafetyError("Прочитанные регистры изменились после подключения")
        if not link.matrix_transfer_available:
            error=SafetyError(CFG_BLOCKED)
            error.operation="Запись CFG"
            error.expected="Подтвержденный безопасный способ записи полного рабочего CFG"
            error.next_action=LEGACY_ACTION
            raise error
        if dac_fields(kipix[BIAS_OFFSET],kipix[BIAS_OFFSET+1])[1]!=3:
            raise SafetyError("В штатном профиле требуется DAC_CMP_BIAS_LSB_TR=3")
        pins=live["pins"].copy()

        def idle(actual):
            _pins_idle(actual,SHUTTER_IDLE)
            _check_stable_pins(actual,pins)

        write_json(self._marker,dict(schema=UNCERTAIN,profile=self._stock,pins=live["pins"],state="in_progress",
                   started=utc(),evidence_dir=str(self._out)))
        self._tracked=True
        link.dcr=self._stock_dcr
        link.matrix_policy=pixel_policy(self._grants)
        link.write_permitted=True
        engine=QuickEngine(link,self.clock,journal,self._out,plan=BASE,profiler=profiler,
                           snapshot=self.working.matrix,dcr=self._stock_dcr,assert_idle_pins=idle,
                           accepted_pins=pins,reset_preserves_init=None,
                           config_enable_before_cfg=None,config_enable_after_cfg=None,
                           vb5_original=dac_fields(kipix[VB5],kipix[VB5+1])[0])
        engine.connect()
        engine.expected_kipix=kipix
        self._engine=engine
        return engine

    def _finish_stock(self,engine):
        engine.switch_options(BASE)
        if engine.expected_kipix!=self._stock_kipix or engine.installed_digest is not None or engine.frequency is not None:
            engine.restore(engine.snapshot,expected=engine.expected_kipix,baseline=self._stock_kipix)
        if engine.dcr!=self._stock_dcr:
            engine.set_manual_dl(self._stock_dcr[DL_OFFSET]&DL_MASK)
        if engine.accepted_pins["POL"]!=self._stock_pol:
            engine.set_manual_polarity(self._stock_pol)
        engine.authorize_exposure(SHUTTER_US)
        engine._manual_idle()
        verify,kipix=live_read(engine.link,engine.profiler)
        require_working_idle(verify)
        if not same_registers(verify,self._diagnosis) or kipix!=self._stock_kipix:
            raise SafetyError("Регистры после восстановления отличаются от исходных")
        write_json(self._out/"after.json",dict(verify,kipix_hex=kipix.hex(),
                   selected_matrix_sha256=engine.snapshot.digest, matrix_readback=False))

    def apply(self,controls,options=None):
        options=options or self._options
        if not self.enable_stock_cfg:
            if self._checks is None or self._checks["status"]!="passed":
                raise SafetyError("Сначала выполните «Проверка стенда»")
            if options!=BASE and digest(asdict(options)) not in self._accepted_options:
                raise SafetyError("Этот точный профиль ускорения пока не проверен")
        elif (options.group_i2c or any(v not in (1,5) for v in asdict(options.clocks.sclk).values())
              or any(v not in (5,25,100,None) for v in (options.clocks.configure,options.clocks.exposure,options.clocks.readout,options.clocks.registers))):
            raise SafetyError("Для v7.3c используйте подтвержденные SCLK 1/5 МГц и одиночные I2C-записи")
        if not isinstance(controls,Controls):
            raise ValueError("Некорректные POL, DL или экспозиция")
        with self._manual():
            def work(engine):
                if engine is None:
                    engine=self._start_writes(self._link,self._profiler,self._journal)
                return self._apply(engine,controls,options)
            self._config=self._call(work)
            self._options=options
            return deepcopy(self._config)

    def _apply(self,engine,controls,options):
        engine.switch_options(BASE)
        self._restore_measurement(engine)
        engine.set_manual_polarity(controls.pol)
        engine.set_manual_dl(controls.dac_code_dl)
        engine.authorize_exposure(controls.shutter_us)
        engine.switch_options(options)
        if self.enable_stock_cfg:
            engine._set_frequency(options.clocks.configure)
            engine.staged=engine.snapshot
            engine.commit()
        state=self._state()
        return dict(backend=options.mode,kpx=VERSION,driver="MGPD_DIRECT_v7.2c",
                    chip_id=state["chip_id"],server=state["server"],shutter_us=controls.shutter_us,
                    pol=state["pol"],dac_code_dl=state["dac_code_dl"],clocks=asdict(options.clocks),
                    fclk_measured_mhz=None,config_sha256={"matrix":engine.snapshot.digest,
                    "kipix":sha256(engine.expected_kipix).hexdigest(),"dcr":sha256(engine.dcr).hexdigest(),
                    "contract":self._contract},exposure_source="baget_v200_timed_shutter_command",
                    optimizations=options.optimizations,kipix_latch=False,
                    kipix_activation="documented_0x803c_0xa5_before_science" if self.enable_stock_cfg else "historical",
                    source_base=self._stock,
                    niisi_policy="preserve_all_selected_profile_words",snapshot_sha256=engine.snapshot.digest,
                    working_matrix_origin="operator_selected",active_matrix_readback=False,
                    cfg_transport="stock_v200_4100" if self.enable_stock_cfg else "historical",
                    server_memory_fix_verified=False)

    def stock_reference(self):
        if not self.working or self._diagnosis is None or self.failed:
            raise SafetyError("Для LEGACY нужны диагностическое чтение и рабочий CFG")
        if self._marker.exists() and not self._tracked:
            raise SafetyError("Сначала проверьте восстановление")
        require_working_idle(self._diagnosis)
        return dict(profile=self._stock,ipv4=self.ipv4, pins=deepcopy(self._diagnosis["pins"]),
                   pol=self._stock_pol,dac_code_dl=self._stock_dcr[DL_OFFSET]&DL_MASK,
                   matrix_sha256=self.working.matrix.digest,kipix_image=self._stock_kipix.hex(),
                   dcr_sha256=sha256(self._stock_dcr).hexdigest(),server_version="2.00",
                   adapter_revision=1,niisi_policy="preserve_all_selected_profile_words")

    def receipt(self):
        if not self._checks or self._checks["status"]!="passed":
            raise SafetyError("Нужна успешная проверка стенда")
        return (self.stock_reference(),deepcopy(self._checks),tuple(self._accepted_options.values()))

    def reuse_check(self,receipt):
        stock,checks,qualified=receipt
        if stock["profile"]!=self._stock or checks.get("status")!="passed" or self.status()["recovery_required"]:
            raise SafetyError("Устройство или прочитанный профиль изменились после проверки")
        with self._manual():
            self._call(lambda _:self._start_writes(self._link,self._profiler,self._journal))
            self._checks=deepcopy(checks)
            self._accepted_options={digest(asdict(option)):option for option in qualified}

    def control_frame(self):
        from calibration_campaign.settings import PIXELS
        from .check import brief
        with self._manual():
            if self._config is None:
                raise SafetyError("Примените настройки")
            def capture(engine):
                engine.point="manual_background"
                frame=engine.acquire(duration_us=self._config["shutter_us"],stimulus=False)
                self._completed_frames+=1
                return dict(attempt_id=frame.metadata["attempt_id"],channels=brief(frame,PIXELS),
                            waiting_after_frame=True)
            return self._call(capture)

    def backend(self):
        if not self.enable_stock_cfg and (self._checks is None or self._checks["status"]!="passed"):
            raise SafetyError("Нужна успешная проверка стенда")
        if self._config is None:
            raise SafetyError("Сначала примените рабочий профиль")
        return QuickBackend(self,deepcopy(self._config))


@dataclass(frozen=True)
class QuickBackend(DirectBackend):
    @contextmanager
    def open(self,prepared,settings,limits,**options):
        with super().open(prepared,settings,limits,**options) as stand:
            self.owner._call(lambda engine:engine.set_scientific_vb5())
            yield stand
