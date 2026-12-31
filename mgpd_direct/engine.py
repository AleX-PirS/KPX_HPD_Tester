"""Stateful acquisition with one owner, full raw frames, and no automatic replay."""
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from hashlib import sha256
import json
from pathlib import Path
from threading import RLock
from time import perf_counter
import uuid

from .matrix import (COUNTERS, WIN205_CFG_TRAILER, MatrixSnapshot, decode_lfsr,
                     index, pack_config, unpack_counter, uint)
from .protocol import BagetTransport, Opcode, ProtocolError, R01_VERSIONS, SafetyError
from .registers import (Action, CHIP_ID, CHIP_ID_VALUE, CONFIG_EMPTY, CONFIG_FULL, EMPTY_ALL,
                        EMPTY_DATA, ICR, KIPIX_DACS, KIPIX_ENABLE, MATRIX_DUMMY, OMR, STAND_OMR,
                        State, Status, TUNABLE_ADDRESSES, TUNABLE_DACS, dac_bytes)
from .simulator import MemoryLink, Simulator, fixture_snapshot


class Mode(str, Enum):
    LEGACY = 'LEGACY'
    DIRECT_COMPAT = 'DIRECT_COMPAT'
    DIRECT_FAST = 'DIRECT_FAST'


class SessionState(str, Enum):
    DISCONNECTED = 'disconnected'
    IDENTIFIED = 'identified'
    VALIDATED = 'validated'
    CONFIGURED = 'configured'
    ACQUIRING = 'acquiring'
    FAULT = 'fault'


def utc():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds')


class Journal:
    def __init__(self, path=None, *, profiler=None):
        self.path = None if path is None else Path(path)
        self.events = []
        self.profiler = profiler

    def append(self, item):
        if self.path is None:
            self.events.append(dict(item))
        else:
            started = perf_counter()
            try:
                with self.path.open('a', encoding='utf-8') as stream:
                    stream.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + '\n')
            finally:
                if self.profiler is not None:
                    self.profiler.record('journal:' + self.path.name, perf_counter()-started)


@dataclass(frozen=True)
class PhysicalFrame:
    """The complete physical layout, with acquisition provenance in metadata."""
    buffers: tuple[bytes, bytes, bytes]
    words: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    metadata: dict

    @classmethod
    def from_buffers(cls, buffers, metadata):
        return cls(buffers, tuple(unpack_counter(b) for b in buffers), dict(metadata))

    def raw(self, counter, row, column):
        return self.words[COUNTERS.index(counter)][index(row, column)]

    def count(self, counter, row, column):
        return decode_lfsr(self.raw(counter, row, column))

    def save(self, directory):
        """One exclusive filename per attempt. JSONL carries the lengths and hashes."""
        path = Path(directory) / (self.metadata['attempt_id'] + '.frame')
        meta = json.dumps(self.metadata, sort_keys=True, allow_nan=False).encode('utf-8') + b'\n'
        created = False
        try:
            with path.open('xb') as stream:
                created = True
                stream.write(meta + b''.join(self.buffers))
        except BaseException:
            if created:
                path.unlink(missing_ok=True)
            raise
        return path


    @classmethod
    def load(cls, path):
        data = Path(path).read_bytes()
        header, separator, raw = data.partition(b'\n')
        if not separator or len(raw) != 3 * 2048:
            raise ValueError('incomplete raw-frame file')
        metadata = json.loads(header)
        buffers = tuple(raw[p:p+2048] for p in (0, 2048, 4096))
        if metadata['counter_order'] != [c.name for c in COUNTERS]:
            raise ValueError('raw-frame channel order mismatch')
        if metadata['buffer_sha256'] != [sha256(b).hexdigest() for b in buffers]:
            raise ValueError('raw-frame integrity check failed')
        return cls.from_buffers(buffers, metadata)


class MeasurementEngine:
    shutter_level = 1
    ctrl_after_configuration = False

    def __init__(self, mode=Mode.DIRECT_COMPAT, *, simulator=None, snapshot=None,
                 link_options=None, journal=None, raw_directory=None):
        self.mode = Mode(mode)
        if self.mode is Mode.LEGACY:
            raise ValueError('LEGACY is provided by the unchanged KPX v05 client')
        self.snapshot = fixture_snapshot() if snapshot is None else snapshot
        if not isinstance(self.snapshot, MatrixSnapshot):
            raise SafetyError('a complete 1024-word snapshot is required')
        # r01 only accepts an in-process simulator for sequences that write ASIC state.
        self.simulator = Simulator(self.snapshot) if simulator is None else simulator
        if type(self.simulator) is not Simulator or self.simulator.other_snapshot != self.snapshot:
            raise SafetyError('simulator and snapshot do not identify the same matrix')
        clock = self.simulator.clock
        link = MemoryLink(self.simulator, **(link_options or {}))
        self._initialize(link, clock, journal, raw_directory, origin='SIMULATED')

    def _initialize(self, link, clock, journal, raw_directory, *, origin):
        self.origin = origin
        self.clock, self.link = clock, link
        self.transport = BagetTransport(link, clock=clock.monotonic)
        self.journal = journal or Journal()
        self.raw_directory = Path(raw_directory) if raw_directory is not None else None
        self.state = SessionState.DISCONNECTED
        self.generation = uuid.uuid4().hex
        self.server = None
        self.last_frame = None
        self.last_attempt = None
        self.last_shutter_dispatched = False
        self.installed_digest = None
        self.phase = 'idle'
        self.failed_phase = None
        self.staged = self.snapshot
        self.status_word = None
        self._lock = RLock()

    def _record(self, phase, **extra):
        self.phase = phase
        self.journal.append(dict(phase=phase, utc=utc(), mode=self.mode.value,
                                 connection_generation=self.generation, attempt_id=self.last_attempt,
                                 origin=self.origin, state=self.state.value,
                                 **{('virtual_s' if self.origin == 'SIMULATED' else 'host_monotonic_s'):
                                    self.clock.monotonic()}, **extra))

    def _fault(self, error):
        before = self.phase
        self.failed_phase = before
        self.state = SessionState.FAULT
        self.installed_digest = None
        self.last_frame = None
        self.transport.close()
        self._record('fault', failed_phase=before, error=str(error), error_type=type(error).__name__)

    def connect(self):
        with self._lock:
            if self.state is not SessionState.DISCONNECTED or self.transport.closed:
                raise SafetyError('session cannot be reused, build a new validated session')
            try:
                self._record('identify')
                self.server = self.transport.status()
                if self.server.version not in R01_VERSIONS or self.server.demo or self.server.adapter_revision != 1:
                    raise SafetyError('unsupported server profile, demo or missing adapter')
                if self.transport.read_register(CHIP_ID) != CHIP_ID_VALUE:
                    raise SafetyError('chip ID differs from C0FFEE02')
                self.state = SessionState.IDENTIFIED
                if not self._matches_omr(self.transport.read_register(OMR)):
                    raise SafetyError('unexpected OMR, profile validation failed')
                self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'connect_idle')
                self.state = SessionState.VALIDATED
                self._record('validated', firmware=self.server.build, profile_omr=f'{STAND_OMR:012X}',
                             snapshot=self.snapshot.digest, source=self.snapshot.source)
            except BaseException as error:
                self._fault(error)
                raise
        return self

    def close(self):
        with self._lock:
            self.transport.close()
            self.installed_digest = None
            self.last_frame = None
            if self.state is not SessionState.FAULT:
                self.state = SessionState.DISCONNECTED

    def _require_idle_session(self):
        if self.state not in (SessionState.VALIDATED, SessionState.CONFIGURED):
            raise SafetyError(f'session is {self.state.value}, no operation permitted')

    def _matches_omr(self, word):
        return word == STAND_OMR

    def stage(self, updates):
        with self._lock:
            self._require_idle_session()
            self.staged = self.staged.update_owned(updates)

    def _read_status(self):
        self.status_word = self.transport.read_register(ICR)
        try:
            return Status(self.status_word)
        except ValueError as error:
            raise ProtocolError(f'unknown ICR state: {self.status_word:#010x}') from error

    def _wait(self, state, predicate, phase, *, timeout=0.25, consecutive=2):
        begin = self.clock.monotonic()
        until = begin + timeout
        history = []
        successes = 0
        while self.clock.monotonic() < until:
            t=self.clock.monotonic()
            try:
                observed = self._read_status()
            except Exception as error:
                error.icr_wait_history = history
                raise
            history.append(dict(icr=f"0x{observed.word:08X}", elapsed_s=self.clock.monotonic()-begin,
                                read_s=self.clock.monotonic()-t))
            history=history[-16:]
            if observed.state == state and predicate(observed):
                successes += 1
                if successes >= consecutive:
                    return observed
            else:
                successes = 0
            self.clock.sleep(0.001)
        last = Status(self.status_word).describe() if self.status_word is not None else {}
        error = TimeoutError(f'{phase}: FSM {state.name} timeout, last ICR={last.get("icr", "unavailable")}')
        error.operation = phase
        error.icr_details = last
        error.icr_wait_history = history
        error.icr_wait_elapsed_s = self.clock.monotonic()-begin
        error.expected = {
            'connect_idle': 'SHUTTER_WAIT и все FIFO пусты',
            'before_stock_reset': 'SHUTTER_WAIT и все FIFO пусты',
            'stock_config_buffer_filled': 'CONFIG_WAIT, FIFO данных пусты, CFG больше не пуст',
            'after_stock_config_apply': 'MATRIX_CLR_FINISH, все FIFO пусты',
            'after_stock_init_finish_set': 'SHUTTER_WAIT, все FIFO пусты, INIT_COMPLETE=1',
            'pre_shutter': 'SHUTTER_WAIT, все FIFO пусты, INIT_COMPLETE=1',
            'new_data': 'RDOUT_WAIT, три FIFO данных непусты, CFG пуст, INIT_COMPLETE=1',
            'readout_gate': 'RDOUT_RUN и FIFO AB, BC, CD готовы',
            'post_readout': 'SHUTTER_WAIT и все FIFO пусты, INIT_COMPLETE=0 или 1',
        }.get(phase, f'FSM={state.name} и штатные флаги текущей операции')
        raise error

    def _strobe(self, action):
        status = self._read_status()
        if not status.permits(action):
            raise SafetyError(f'{action.name} refused at ICR={status.word:#010x}')
        self.transport.spi_write(Opcode.WRITE_ARRAY, ICR.address, action.word())

    def _configure(self, *, force=False):
        # Compare the actual 4096-byte logical map across retries and phases.
        if not self.staged.preserves_other_half(self.snapshot):
            raise SafetyError('unowned columns changed relative to the full snapshot')
        digest = self.staged.digest
        self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'config_precondition')
        if self.mode is Mode.DIRECT_FAST and self.installed_digest == digest and not force:
            return False
        compat = self.mode is Mode.DIRECT_COMPAT
        self._record('configure_matrix', snapshot=digest, policy='compat' if compat else 'fast')
        if compat:
            self._strobe(Action.FSM_RESET)
            self._wait(State.CONFIG_WAIT, lambda s: True, 'after_reset')
            if self._read_status().word & Action.INIT_FINISH:
                # PMUX2 only permits this write in WAIT/CLR_FINISH. Stop if reset
                # left an unconfirmed state instead of emulating full-word OR.
                raise SafetyError('INIT_FINISH remained set after logical FSM reset')
            self._strobe(Action.BUFFER_INIT)
            self._wait(State.CONFIG_WAIT, lambda s: s.buffers == EMPTY_ALL, 'after_buffer_init')
        elif self._read_status().word & Action.INIT_FINISH:
            self._strobe(Action.INIT_FINISH)
        self._strobe(Action.CONFIG_ENABLE)
        gate = self._wait(State.CONFIG_WAIT, lambda s: s.buffers == EMPTY_ALL, 'config_gate')
        if not compat and not gate.word & Action.CONFIG_ENABLE:
            self._strobe(Action.CONFIG_ENABLE)
        self._wait(State.CONFIG_WAIT, lambda s: s.buffers == EMPTY_ALL and bool(s.word & Action.CONFIG_ENABLE),
                   'config_gate_latched')
        data = pack_config(self.staged.words) + WIN205_CFG_TRAILER
        self.transport.spi_write(Opcode.WRITE_MATRIX_CFG, MATRIX_DUMMY, data)
        self._wait(State.CONFIG_WAIT, lambda s: s.buffers in (EMPTY_DATA, EMPTY_DATA | CONFIG_FULL),
                   'config_buffer_filled')
        self._strobe(Action.CONFIG_APPLY)
        self._wait(State.MATRIX_CLR_FINISH, lambda s: s.buffers == EMPTY_ALL, 'config_applied')
        if compat:
            self.transport.spi_write(Opcode.WRITE_ARRAY, OMR.address, STAND_OMR.to_bytes(6, 'little'))
        self._strobe(Action.INIT_FINISH)
        self._wait(State.SHUTTER_WAIT, lambda s: s.idle_ready, 'config_complete')
        self.installed_digest = digest
        return True

    def commit(self):
        with self._lock:
            self._require_idle_session()
            try:
                self._configure()
                self.state = SessionState.CONFIGURED
            except BaseException as error:
                self._fault(error)
                raise

    def _analog_idle(self):
        self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'analog_idle')

    def _before_frame_publish(self):
        pass

    def _begin_frame_clock(self):
        self.transport.set_fclk(5)

    def _exposure_clock(self):
        pass

    def _readout_clock(self):
        pass

    def _finish_frame_clock(self):
        self.transport.set_fclk(100)

    def _pre_exposure_delays(self):
        if self.mode is Mode.DIRECT_COMPAT:
            self.clock.sleep(0.500)
            self.clock.sleep(0.050)

    def _clock_metadata(self):
        return dict(fclk_mhz=[100, 5, 100], sclk_mhz=1)

    def _save_frame(self, frame):
        frame.save(self.raw_directory)

    def _exposure_wait(self, seconds):
        self.clock.sleep(seconds)

    def read_byte(self, address):
        with self._lock:
            self._require_idle_session()
            try:
                return self.transport.spi_read(Opcode.READ_BYTE, address, 1)[0]
            except (OSError, EOFError, ProtocolError, SafetyError) as error:
                self._fault(error)
                raise

    def _write_checked_byte(self, address, current, value):
        if value == current:
            return
        self.transport.spi_write(Opcode.WRITE_BYTE, address, bytes((value,)))
        if self.transport.spi_read(Opcode.READ_BYTE, address, 1) != bytes((value,)):
            raise ProtocolError(f'analogue byte does not read back at {address:#06x}')

    def write_kipix_byte(self, address, value):
        """A constrained v05 adapter for masked byte operations in Configuration."""
        value = uint(value, 8, 'KIPIX byte')
        fixed_policies = (KIPIX_DACS['DAC_CMP_VB5'], KIPIX_DACS['DAC_CMP_BIAS_LSB'])
        if address not in TUNABLE_ADDRESSES or (address & ~1) in fixed_policies:
            raise SafetyError('address outside the authorized KIPIX tuning fields')
        with self._lock:
            self._require_idle_session()
            try:
                self._analog_idle()
                current = self.read_byte(address)
                if address & 1:
                    if (value ^ current) & 0xcf:
                        raise SafetyError('write would alter neighboring KIPIX bits')
                self._write_checked_byte(address, current, value)
            except BaseException as error:
                if self.state is not SessionState.FAULT:
                    self._fault(error)
                raise

    def program_dac(self, name, code, *, trim=None):
        code = uint(code, 10, 'DAC code')
        if (name not in TUNABLE_DACS
                or name == 'DAC_CMP_VB5' and code != 700
                or name == 'DAC_CMP_BIAS_LSB' and (code not in range(100, 601, 100) or trim != 3)
                or name != 'DAC_CMP_BIAS_LSB' and trim is not None):
            raise SafetyError('DAC or trim outside campaign policy')
        with self._lock:
            self._require_idle_session()
            try:
                self._analog_idle()
                address = KIPIX_DACS[name]
                old = self.transport.spi_read(Opcode.READ_ARRAY, address, 2)
                goal = dac_bytes(code, old[1], trim)
                for offset, (prior, desired) in enumerate(zip(old, goal)):
                    self._write_checked_byte(address + offset, prior, desired)
            except BaseException as error:
                self._fault(error)
                raise

    def activate_kipix_offline(self):
        with self._lock:
            self._require_idle_session()
            try:
                self._analog_idle()
                self.transport.spi_write(Opcode.WRITE_BYTE, KIPIX_ENABLE, b'\xa5')
                self._record('kipix_activation_command_ack')
            except BaseException as error:
                self._fault(error)
                raise

    def clear_counters(self):
        with self._lock:
            self._require_idle_session()
            try:
                self._analog_idle()
                if self._read_status().word & Action.INIT_FINISH:
                    self._strobe(Action.INIT_FINISH)
                self._strobe(Action.MATRIX_CLEAR)
                self._wait(State.MATRIX_CLR_FINISH, lambda s: s.buffers == EMPTY_ALL, 'clear_complete')
                self._strobe(Action.INIT_FINISH)
                self._analog_idle()
                self._record('counters_cleared')
            except BaseException as error:
                self._fault(error)
                raise

    def acquire(self, *, stimulus=False, duration_us=10_000):
        if (duration_us != getattr(self.transport, 'authorized_exposure_us', 10_000)
                or type(duration_us) is not int or type(stimulus) is not bool):
            raise SafetyError('shot parameters differ from the authorized campaign profile')
        with self._lock:
            self._require_idle_session()
            self.last_frame = None
            self.last_attempt = uuid.uuid4().hex
            self.last_shutter_dispatched = False
            self.state = SessionState.ACQUIRING
            started = self.clock.monotonic()
            requests = self.transport.requests
            wall_started = utc()
            try:
                self._record('prepare_exposure', duration_us=duration_us, stimulus=stimulus)
                self._analog_idle()
                if not self._matches_omr(self.transport.read_register(OMR)):
                    raise SafetyError('OMR changed after session validation')
                self._begin_frame_clock()
                self.transport.ctrl(False if self.ctrl_after_configuration else stimulus)
                changed = self._configure()
                self._exposure_clock()
                self._pre_exposure_delays()
                if self.ctrl_after_configuration and stimulus:
                    self.transport.ctrl(True)
                self._wait(State.SHUTTER_WAIT, lambda s: s.idle_ready, 'pre_shutter')
                self._record('shutter_dispatched')
                self.last_shutter_dispatched = True
                self.transport.shutter(duration_us, level=self.shutter_level)
                self._record('wait_new_exposure')
                # PLC echo acknowledges scheduling. A minimum exposure interval and
                # a subsequent state/flag transition are separate checks.
                self._exposure_wait(duration_us / 1e6)
                ready = self._wait(State.RDOUT_WAIT,
                    lambda s: s.readout_pending,
                    'new_data', timeout=0.35)
                self._readout_clock()
                self._record('readout', icr=f'{ready.word:08X}')
                self._strobe(Action.READOUT_ENABLE)
                buffers = tuple(self.transport.spi_read(channel, MATRIX_DUMMY, 2048) for channel in COUNTERS)
                after = self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'post_readout')
                self.transport.ctrl(False)
                self._finish_frame_clock()
                self._before_frame_publish()
                self.state = SessionState.CONFIGURED
                metadata = dict(attempt_id=self.last_attempt, connection_generation=self.generation,
                    wall_started_utc=wall_started, wall_finished_utc=utc(), origin=self.origin,
                    plc_frame_id=None, mode=self.mode.value, firmware=self.server.build,
                    exposure_command_us=duration_us, stimulus=stimulus, pwm_hardware_edges=None,
                    stimulus_protocol='ordinary_pwm' if stimulus else 'ctrl_idle',
                    pwm_nominal_periods=round(duration_us / 10) if stimulus else 0,
                    **self._clock_metadata(), config_uploaded=changed,
                    configuration_sha256=self.installed_digest, snapshot_source=self.snapshot.source,
                    icr_ready=f'{ready.word:08X}', icr_after=f'{after.word:08X}',
                    control_requests=self.transport.requests - requests,
                    counter_order=[c.name for c in COUNTERS], buffer_sha256=[sha256(b).hexdigest() for b in buffers],
                    **{('virtual_seconds' if self.origin == 'SIMULATED' else 'host_monotonic_seconds'):
                       self.clock.monotonic() - started})
                frame = PhysicalFrame.from_buffers(buffers, metadata)
                if self.raw_directory is not None:
                    self._save_frame(frame)
                self._record('frame_complete', **{k: metadata[k] for k in ('control_requests', 'buffer_sha256')})
                self.last_frame = frame
                return frame
            except BaseException as error:
                self._fault(error)
                raise
