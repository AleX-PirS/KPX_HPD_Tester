"""Bounded SRW background acquisition from a matrix prepared by MGPDLab."""

from hashlib import sha256
from statistics import mean

from calibration_campaign.interfaces import StopRequested
from calibration_campaign.storage import fresh_id, utc, write_json
from mgpd_direct.engine import Journal, PhysicalFrame
from mgpd_direct.matrix import COUNTERS, WINDOWS, COUNTER_BYTES
from mgpd_direct.protocol import BagetTransport, Opcode, SafetyError, SpiClocks
from mgpd_direct.registers import Action, ICR, MATRIX_DUMMY, State, Status
from mgpd_direct.stock_compat import ICR_OBSERVED, stock_icr_word


OBSERVED_EXPOSURE_US = 10000
ALLOWED_SCLK = (5, 1)


class SingleFrameWire:
    """Permit only the exact command for each phase of this one frame."""
    def __init__(self,sclk_mhz):
        self.packet = None
        self.fifo_and_poll = {f"SPI READ CMD {op} ADDR {MATRIX_DUMMY} SIZE {COUNTER_BYTES} FRQ {sclk_mhz} MHz\r\n".encode()
                              for op in (85,86,87)}
        self.fifo_and_poll.add(f"SPI READ CMD 3 ADDR 0 SIZE 4 FRQ {sclk_mhz} MHz\r\n".encode())
        self.icr_write = f"SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ {sclk_mhz} MHz\r\n".encode()

    def permits(self, packet):
        if packet != self.packet:
            return False
        if packet in self.fifo_and_poll or packet in (b"CRW STOP\r\n",b"SET_PINS SHUTTER 0 TIME 10000000\r\n"):
            return True
        if not packet.startswith(self.icr_write) or len(packet)!=len(self.icr_write)+4:
            return False
        word=int.from_bytes(packet[-4:],"little")
        permitted=ICR_OBSERVED | int(Action.READOUT_ENABLE)
        return bool(word & Action.READOUT_ENABLE and not word & ~permitted
                    and Status(word & ~int(Action.READOUT_ENABLE)).readout_pending)

    def expect(self, packet):
        self.packet = packet


class RearmingWire(SingleFrameWire):
    """Add only the PMUX2 counter-clear and initialization strobes."""

    def permits(self, packet):
        if super().permits(packet):
            return True
        if packet!=self.packet:
            return False
        return packet in (
            self.icr_write + (0x01550000 | Action.MATRIX_CLEAR).to_bytes(4,"little"),
            self.icr_write + (0x0B550000 | Action.INIT_FINISH).to_bytes(4,"little"),
        )


def commit_rearm(gate,transport,wait_status,*,clear_first):
    """Continue the observed PMUX2 clear protocol with one write per strobe."""
    def strobe(status,action):
        if not status.permits(action):
            raise SafetyError(f"Недопустимый переход {action.name} из {status.state.name}")
        body=stock_icr_word(status,action).to_bytes(4,"little")
        gate.expect(gate.icr_write+body)
        transport.spi_write(Opcode.WRITE_ARRAY,ICR.address,body)

    if clear_first is not None:
        strobe(clear_first,Action.MATRIX_CLEAR)
    transient=int(Action.MATRIX_CLEAR)
    cleared=wait_status(lambda s:s.state is State.MATRIX_CLR_FINISH and
                        s.buffers==0x55 and not s.init_complete,1.0,transient=transient)
    strobe(Status(cleared.word&~transient),Action.INIT_FINISH)
    return wait_status(lambda s:s.idle_ready and not s.word&transient,1.0,transient=transient)


def status_poller(owner,gate,transport,sclk_mhz,phase,poll_s):
    def wait_status(predicate,timeout,*,transient=0):
        latest=None
        good=0
        limit=owner.clock.monotonic()+timeout
        while owner.clock.monotonic()<limit:
            gate.expect(f"SPI READ CMD 3 ADDR 0 SIZE 4 FRQ {sclk_mhz} MHz\r\n".encode())
            latest=Status(transport.read_register(ICR))
            if latest.word & ~(ICR_OBSERVED | transient):
                raise SafetyError(f"Неожиданные биты ICR=0x{latest.word:08X}")
            good=good+1 if predicate(latest) else 0
            if good==2:
                return latest
            owner.clock.sleep(poll_s)
        word=f"0x{latest.word:08X}" if latest is not None else "нет чтения"
        raise TimeoutError(f"{phase()}. Последний ICR={word}")
    return wait_status


def capture_background(owner, sclk_mhz):
    with owner._manual():
        return _capture_frame(owner,sclk_mhz)


def _capture_frame(owner,sclk_mhz,*,series=False,fast_poll=False):
    from .session import UNCERTAIN, live_read, require_working_idle, same_registers

    if type(sclk_mhz) is not int or sclk_mhz not in ALLOWED_SCLK:
        raise ValueError("SCLK фонового кадра должен быть 5 или 1 МГц")

    if owner.stop is not None and owner.stop.is_set():
        raise StopRequested("Остановка до начала кадра")

    def capture(engine):
        phase = "Исходное состояние"
        link = owner._link
        if engine is not None or owner._tracked or owner._marker.exists() or (owner._background_taken and not series):
            raise SafetyError("Для фонового кадра нужен новый сеанс после штатной настройки MGPDLab")
        if owner.working is None:
            raise SafetyError("Выберите тот рабочий CFG, который применялся в MGPDLab")
        prior, kipix = live_read(link, owner._profiler)
        state = require_working_idle(prior)
        if not same_registers(prior, owner._diagnosis) or kipix != owner._stock_kipix:
            raise SafetyError("Регистры изменились после диагностического подключения")
        if prior["pins"]["POL"] != 0:
            raise SafetyError("Фоновый кадр соответствует захвату MGPDLab при POL=0")
        reference=owner.working.matrix.digest
        rearm=bool(series and not state.init_complete and owner._background_reference==reference)
        if not state.idle_ready and not rearm:
            error = SafetyError("Перед фоновым кадром требуется штатно настроенная матрица")
            error.expected = "SHUTTER_WAIT, пустые FIFO, INIT_COMPLETE=1"
            error.next_action = "Отключите DIRECT, примените рабочий CFG в MGPDLab и подключите DIRECT повторно."
            raise error

        owner._background_taken = True
        write_json(owner._marker, dict(schema=UNCERTAIN, profile=owner._stock, pins=prior["pins"],
                   state="in_progress", started=utc(), source="preconfigured_background",
                   matrix_sha256=reference, sclk_mhz=sclk_mhz, evidence_dir=str(owner._out)))
        owner._tracked = True
        gate = (RearmingWire if series else SingleFrameWire)(sclk_mhz)
        link.single_frame = gate
        transport = BagetTransport(link, clock=owner.clock.monotonic, profiler=owner._profiler,
                                   sclk=SpiClocks(sclk_mhz, sclk_mhz, sclk_mhz))

        wait_status=status_poller(owner,gate,transport,sclk_mhz,lambda:phase,.001 if fast_poll else .010)

        started = owner.clock.monotonic()
        expected = "Эхо штатной команды затвора. CTRL=0 по исходному чтению"
        timings={}
        try:
            if rearm:
                phase="Повторная подготовка счетчиков"
                expected="MATRIX_CLR_FINISH, затем SHUTTER_WAIT, FIFO пусты, INIT_COMPLETE=1"
                t=owner.clock.monotonic()
                commit_rearm(gate,transport,wait_status,clear_first=state)
                timings["rearm_s"]=owner.clock.monotonic()-t
            phase = "SHUTTER"
            expected = "Эхо штатной команды затвора. CTRL=0 по исходному чтению"
            t=owner.clock.monotonic()
            gate.expect(b"SET_PINS SHUTTER 0 TIME 10000000\r\n")
            transport.shutter(OBSERVED_EXPOSURE_US, level=0)
            owner.clock.sleep(OBSERVED_EXPOSURE_US/1e6)
            phase = "CRW STOP"
            expected = "Эхо CRW STOP и отсутствие данных на порту 7757"
            gate.expect(b"CRW STOP\r\n")
            transport.stop_crw()
            phase = "Ожидание FIFO"
            expected = "RDOUT_WAIT, непустые FIFO данных, пустой CFG, INIT_COMPLETE=1"
            ready = wait_status(lambda s:s.readout_pending, 4.5)
            timings["shutter_to_readout_s"]=owner.clock.monotonic()-t
            phase = "Разрешение чтения"
            expected = "Эхо штатной записи ICR.READOUT_ENABLE"
            word = stock_icr_word(ready, Action.READOUT_ENABLE).to_bytes(4,"little")
            gate.expect(f"SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ {sclk_mhz} MHz\r\n".encode()+word)
            transport.spi_write(Opcode.WRITE_ARRAY, ICR.address, word)
            buffers = []
            for counter in COUNTERS:
                phase = "Чтение FIFO " + counter.name
                expected = "Точное эхо и полный блок из 2048 байт"
                gate.expect(f"SPI READ CMD {counter.value} ADDR {MATRIX_DUMMY} SIZE {COUNTER_BYTES} FRQ {sclk_mhz} MHz\r\n".encode())
                t=owner.clock.monotonic()
                buffers.append(transport.spi_read(counter, MATRIX_DUMMY, COUNTER_BYTES))
                timings[f"fifo_{counter.name.lower()}_s"]=owner.clock.monotonic()-t
            phase = "Завершение кадра"
            expected = "SHUTTER_WAIT, пустые FIFO, INIT_COMPLETE=0 как в захвате MGPDLab"
            after = wait_status(lambda s:s.shutter_wait_empty and not s.init_complete, 6.0)
            link.single_frame = None
            expected = "Исходные GPIO, OMR, DCR и KIPIX. Матрица не перезаписывалась"
            final, final_kipix = live_read(link, owner._profiler)
            require_working_idle(final)
            if not same_registers(final,prior) or final_kipix != kipix:
                raise SafetyError("После кадра изменились исходные регистры или GPIO")
            t=owner.clock.monotonic()
            metadata = dict(attempt_id=fresh_id(),utc=utc(),source="BAGET_DIRECT_PRECONFIGURED_BACKGROUND",
                            firmware=prior["server_build"],requested_sclk_mhz=sclk_mhz,fclk_mhz=None,
                            exposure_command_us=OBSERVED_EXPOSURE_US,stimulus=False,
                            icr_ready=ready.describe()["icr"],icr_after=after.describe()["icr"],
                            cfg_reference=reference,active_cfg_readback=False,
                            counter_order=[c.name for c in COUNTERS],rearmed=rearm,
                            icr_poll_ms=1 if fast_poll else 10,timing_s=timings,
                            dcr_hex=prior["dcr_hex"],pol=prior["pins"]["POL"],
                            kipix_sha256=sha256(kipix).hexdigest(),
                            buffer_sha256=[sha256(b).hexdigest() for b in buffers],
                            elapsed_s=owner.clock.monotonic()-started)
            frame = PhysicalFrame.from_buffers(tuple(buffers),metadata)
            channels={}
            for name,counter in WINDOWS.items():
                samples=[frame.count(counter,r,c) for r in range(32) for c in range(16,32)]
                channels[name]=dict(bytes=COUNTER_BYTES,positive=sum(v is not None and v>0 for v,_ in samples),
                                    invalid=sum(v is None for v,_ in samples),
                                    saturated=sum(flag for _,flag in samples),
                                    count_sum=sum(v or 0 for v,_ in samples))
            timings["decode_s"]=owner.clock.monotonic()-t
            frame.save(owner._out)
            result = dict(metadata,channels=channels,completed_frames=1,full_direct_check_passed=False)
            write_json(owner._out/"preconfigured_background.json",result)
            owner._results.append(dict(status="preconfigured_background",frames=1,attempt_id=metadata["attempt_id"]))
            owner._completed_frames += 1
            owner._marker.unlink()
            owner._tracked = False
            owner._background_reference=reference
            return result
        except Exception as error:
            error.operation = phase
            error.expected = expected
            error.next_action = "Нажмите «Восстановить стенд» и проверьте результат диагностики."
            raise
        finally:
            link.single_frame = None

    return owner._call(capture)


def capture_series(owner,count,sclk_mhz,*,fast_poll=False,on_frame=None):
    """Commit each frame before dispatching the next within this owner/session."""
    if type(count) is not int or count<1 or type(fast_poll) is not bool:
        raise ValueError("Укажите положительное число кадров и допустимый профиль опроса")
    records=[]
    with owner._manual():
        journal=Journal(owner._out/"preconfigured_series.jsonl")
        for _ in range(count):
            if owner.stop is not None and owner.stop.is_set():
                break
            started=owner.clock.monotonic()
            try:
                result=_capture_frame(owner,sclk_mhz,series=True,fast_poll=fast_poll)
            except StopRequested:
                break
            result["cycle_through_raw_s"]=owner.clock.monotonic()-started
            journal.append(result)
            records.append(result["elapsed_s"])
            if on_frame is not None:
                on_frame(result,owner._out/(result["attempt_id"]+".frame"))
    return dict(planned=count,completed=len(records),stopped=len(records)<count,
                mean_frame_s=mean(records) if records else None)

