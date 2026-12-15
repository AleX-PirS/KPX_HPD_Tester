"""Bounded physical sessions for capture, field trials and sequential acquisition."""
from collections import deque
from contextlib import ExitStack
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import re
import time

from .acceptance import (SocketLink, Stage, _bench_lease, _check_stable_pins, _inspect,
                         _json_file, _open_pair, _pins_idle, _write_atomic)
from .engine import Journal, Mode, utc
from .matrix import WIN205_CFG_TRAILER, pack_config
from .protocol import BagetTransport, Opcode, SafetyError, fclk_payloads
from .profiling import OperationProfile
from .registers import (Action, DCR, EMPTY_ALL, KIPIX, KIPIX_DACS, KIPIX_ENABLE, OMR, State,
                        dcr_with_dl, stand_omr_matches)
from .sequence_plan import DACS, kipix_target, only_num_delta
from .stock_compat import StockCompatEngine

_KIPIX_READ = b'SPI READ CMD 3 ADDR 32768 SIZE 60 FRQ 1 MHz\r\n'
_SPI_HEADER = re.compile(rb'SPI (?:READ|WRITE) CMD (\d{1,3}) ADDR \d{1,5} SIZE \d{1,4} (FRQ ([1-9][0-9]?) MHz\r\n)\Z')
_KIPIX_DAC_BYTES = frozenset(KIPIX_DACS[name] + offset for name in DACS for offset in range(2))


class SequenceLink(SocketLink):
    shutter_level = 1
    allow_counter_rearm = False
    allow_crw_stop = False
    kipix_addresses = _KIPIX_DAC_BYTES

    def __init__(self, ctl, data, snapshot, dcr, log, *, plan=None):
        super().__init__(ctl, data, Stage.SIGNAL, snapshot, dcr, log)
        self.plan = plan
        self.clock_payloads = deque()
        self.kipix_transaction = None
        self.pol_transaction = None
        self.exposure_us = 10000
        self.matrix_policy = only_num_delta

    def set_config_image(self, image):
        if not self.matrix_policy(self.snapshot, image):
            raise SafetyError('matrix writes would exceed the approved pixel fields or official ownership')
        self.cfg = pack_config(image.words) + WIN205_CFG_TRAILER

    def _permits(self, packet):
        header, delimiter, payload = packet.partition(b'\r\n')
        if not delimiter:
            return False
        if header.startswith(b'I2C '):
            return (self.write_permitted and bool(self.clock_payloads)
                    and header == f'I2C WRITE ADDR 96 SIZE {len(payload)}'.encode('ascii')
                    and payload == self.clock_payloads[0])
        normalized = packet
        if header.startswith(b'SPI '):
            match = _SPI_HEADER.fullmatch(header + delimiter)
            if match is None:
                return False
            frequency = int(match[3])
            if self.write_permitted:
                op = int(match[1])
                clocks = self.plan.clocks.sclk
                expected = clocks.config if op == 120 else clocks.fifo if op in (85, 86, 87) else clocks.registers
                if frequency != expected:
                    return False
            elif frequency != 1:
                return False
            normalized = header[:match.start(2)] + b'FRQ 1 MHz\r\n' + payload
        if normalized == _KIPIX_READ:
            return True
        if not self.write_permitted:
            return super()._permits(normalized)
        if self.pol_transaction is not None and normalized == f'SET_PINS POLARITY {self.pol_transaction}\r\n'.encode():
            return True
        if header.startswith(b'SET_PINS SHUTTER'):
            return not payload and header == f'SET_PINS SHUTTER {self.shutter_level} TIME {self.exposure_us*1000}'.encode()
        if self.allow_crw_stop and packet == b'CRW STOP\r\n':
            return True
        if self.kipix_transaction is not None:
            address, value = self.kipix_transaction
            if normalized == (f'SPI WRITE CMD 18 ADDR {address} SIZE 1 FRQ 1 MHz\r\n'.encode() + bytes((value,))):
                return address in self.kipix_addresses or (address, value) == (KIPIX_ENABLE, 0xA5) and self.plan.kipix_latch
        if (self.plan.skip_reload or self.allow_counter_rearm) and normalized.startswith(b'SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ 1 MHz\r\n'):
            word = int.from_bytes(payload, 'little')
            if word & Action.MATRIX_CLEAR and len(payload) == 4:
                allowed = 0x0FFF0200 | int(Action.MATRIX_CLEAR)
                return word & ~allowed == 0
        return super()._permits(normalized)

    def send(self, packet, timeout):
        super().send(packet, timeout)
        if packet.startswith(b'I2C WRITE '):
            self.clock_payloads.popleft()


class SequenceEngine(StockCompatEngine):
    def __init__(self, link, clock, journal, out, *, plan, profiler, accepted_pins=None, **kwargs):
        super().__init__(link, clock, journal, out, **kwargs)
        self.profiler = profiler
        self.transport.profiler = profiler
        self.switch_options(plan)
        self.frequency = None
        self.point = None
        self.point_kipix = None
        self.expected_kipix = None
        self.accepted_pins = accepted_pins

    def _matches_omr(self, word):
        return stand_omr_matches(word, (self.accepted_pins or {}).get('POL', 0))

    def _manual_idle(self):
        self._require_idle_session()
        self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'manual_idle')
        pins = self.transport.pins()
        self._assert_idle_pins(pins)
        if not self._matches_omr(self.transport.read_register(OMR)):
            raise SafetyError('OMR or physical POL differs from the accepted profile')
        return pins

    def set_manual_polarity(self, value):
        if type(value) is not int or value not in (0, 1) or self.accepted_pins is None:
            raise SafetyError('no accepted physical POL profile')
        before = self._manual_idle()
        if before.get('POL') not in (0, 1):
            raise SafetyError('the PLC did not report the physical POL input')
        if value == before['POL']:
            return
        self.link.pol_transaction = value
        try:
            self._record('manual_polarity', old=before['POL'], target=value)
            self.transport.set_polarity(value)
            self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'manual_pol_settled')
            after = self.transport.pins()
            if after != dict(before, POL=value) or not stand_omr_matches(self.transport.read_register(OMR), value):
                raise SafetyError('POL, OMR or a protected GPIO changed unexpectedly')
            self.accepted_pins['POL'] = value
        finally:
            self.link.pol_transaction = None

    def set_manual_dl(self, value):
        self._manual_idle()
        target = dcr_with_dl(self.dcr, value)
        if target == self.dcr:
            return
        if self.staged != self.snapshot:
            raise SafetyError('manual DCR workflow requires the exact accepted matrix')
        self._set_frequency(self.plan.clocks.configure)
        self.link.dcr = target
        super()._configure(force=True, dcr_target=target)
        self._manual_idle()
        self.dcr = target
        self._set_frequency(self.plan.clocks.standby)

    def authorize_exposure(self, duration_us):
        if type(duration_us) is not int or not 1 <= duration_us <= 1_000_000:
            raise ValueError('invalid authorized SHUTTER duration')
        self.link.exposure_us = self.transport.authorized_exposure_us = duration_us

    def _approved_matrix(self):
        self.link.set_config_image(self.staged)

    def switch_options(self, plan):
        if self.link.clock_payloads:
            raise SafetyError('cannot change options during a bank transfer')
        self.plan = self.link.plan = plan
        self.mode = Mode(plan.mode)
        self.transport.sclk = plan.clocks.sclk

    def _wait(self, state, predicate, phase, **options):
        with self.profiler.measure('fsm:' + phase):
            return super()._wait(state, predicate, phase, **options)

    def _save_frame(self, frame):
        with self.profiler.measure('save:raw_frame'):
            super()._save_frame(frame)

    def _exposure_wait(self, seconds):
        with self.profiler.measure('delay:shutter'):
            super()._exposure_wait(seconds)

    def _set_frequency(self, mhz, *, require_write=False):
        if mhz == self.frequency and not require_write:
            return
        self._record('fclk_program', requested_mhz=mhz, grouped=self.plan.group_i2c)
        self.link.clock_payloads.extend(fclk_payloads(mhz, grouped=self.plan.group_i2c))
        self.transport.set_fclk(mhz, grouped=self.plan.group_i2c)
        if self.link.clock_payloads:
            raise SafetyError('incomplete FCLK write sequence')
        self.frequency = mhz

    def _begin_frame_clock(self):
        self._set_frequency(self.plan.clocks.configure, require_write=not self.plan.hold_fclk)

    def _exposure_clock(self):
        self._set_frequency(self.plan.clocks.exposure)
        if self.transport.spi_read(Opcode.READ_ARRAY, KIPIX.address, KIPIX.size) != self.expected_kipix:
            raise SafetyError('KIPIX changed during configuration before SHUTTER')

    def _analog_idle(self):
        if self.plan.clocks.registers is not None:
            self._set_frequency(self.plan.clocks.registers)
        super()._analog_idle()

    def _readout_clock(self):
        self._set_frequency(self.plan.clocks.readout)

    def _finish_frame_clock(self):
        if not self.plan.hold_fclk:
            self._set_frequency(self.plan.clocks.standby, require_write=True)

    def _pre_exposure_delays(self):
        if not self.plan.omit_500ms:
            with self.profiler.measure('delay:500ms'):
                self.clock.sleep(.500)
        if not self.plan.omit_50ms:
            with self.profiler.measure('delay:50ms'):
                self.clock.sleep(.050)

    def _clock_metadata(self):
        return dict(clocks_commanded=asdict(self.plan.clocks), fclk_measured_mhz=None,
                    optimizations=self.plan.optimizations, point=self.point, kipix_sha256=self.point_kipix)

    def _configure(self, *, force=False):
        if force or not self.plan.skip_reload or self.installed_digest != self.staged.digest:
            return super()._configure(force=force)
        # Skip only the reload. Clearing counters remains necessary for freshness.
        if self.transport.spi_read(Opcode.READ_ARRAY, DCR.address, DCR.size) != self.dcr:
            raise SafetyError('DCR no longer matches approved stock bytes')
        idle = self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'before_fast_clear')
        if idle.init_complete:
            self._stock_write(idle, Action.INIT_FINISH)
        cleared = self._wait(State.SHUTTER_WAIT,
                             lambda s: s.buffers == EMPTY_ALL and not s.word & Action.INIT_FINISH,
                             'before_fast_matrix_clear')
        self._stock_write(cleared, Action.MATRIX_CLEAR)
        done = self._wait(State.MATRIX_CLR_FINISH, lambda s: s.buffers == EMPTY_ALL, 'fast_matrix_cleared')
        self._stock_write(done, Action.INIT_FINISH)
        self._wait(State.SHUTTER_WAIT, lambda s: s.idle_ready, 'after_fast_clear')
        return False

    def apply_kipix(self, *, expected, target):
        self._require_idle_session()
        self._analog_idle()
        observed = self.transport.spi_read(Opcode.READ_ARRAY, KIPIX.address, KIPIX.size)
        if observed != expected:
            raise SafetyError('live KIPIX differs from the authorized baseline or preceding point')
        changed = [(offset, old, new) for offset, (old, new) in enumerate(zip(expected, target)) if new != old]
        if any(KIPIX.address + offset not in self.link.kipix_addresses or offset % 2 and (old ^ new) & 0xCF
               for offset, old, new in changed):
            raise SafetyError('KIPIX update would alter a protected byte or bit')
        if len(target) != KIPIX.size:
            raise SafetyError('KIPIX image length changed')
        for offset, _, new in changed:
            self._write_kipix_verified_policy(KIPIX.address + offset, new)
        if changed and self.plan.kipix_latch:
            self._write_kipix_verified_policy(KIPIX_ENABLE, 0xA5)
        if changed and self.transport.spi_read(Opcode.READ_ARRAY, KIPIX.address, KIPIX.size) != target:
            raise SafetyError('full KIPIX readback differs after programmed DAC update')
        self.point_kipix = sha256(target).hexdigest()
        self.expected_kipix = target

    def _write_kipix_verified_policy(self, address, value):
        self._record('kipix_write', address=address, value=value)
        self.link.kipix_transaction = address, value
        try:
            self.transport.spi_write(Opcode.WRITE_BYTE, address, bytes((value,)))
        finally:
            self.link.kipix_transaction = None

    def restore(self, snapshot, *, expected, baseline):
        self.apply_kipix(expected=expected, target=baseline)
        if self.installed_digest != snapshot.digest:
            self.staged = snapshot
            self._set_frequency(self.plan.clocks.configure)
            self.commit()
        self._set_frequency(self.plan.clocks.standby)
        if self.transport.spi_read(Opcode.READ_ARRAY, KIPIX.address, KIPIX.size) != baseline:
            raise SafetyError('restored KIPIX readback changed during final configuration')


def run_sequence(profile, operation, authorized, *, snapshot, previous, evidence_dir,
                 baseline=None, plan=None, grants=None, trial_reference='', state_root=None,
                 driver=None, run_metadata=None):
    """Use one authorized lease, with no retry and no state restoration on error."""
    if operation not in ('baseline', 'trial', 'campaign', 'adaptive', 'probe') or operation != authorized:
        raise SafetyError('explicit consent for this physical operation is required')
    if (operation in ('adaptive', 'probe')) != (driver is not None):
        raise SafetyError('driven sessions require a dedicated authorized driver')
    if (operation == 'baseline') != (plan is None):
        raise ValueError('baseline capture and measurement plans are different operations')
    if plan is not None and (not isinstance(baseline, bytes) or len(baseline) != KIPIX.size):
        raise SafetyError('approved full KIPIX baseline is required')
    qualification = None
    if operation == 'trial':
        if not isinstance(trial_reference, str) or not trial_reference.strip():
            raise SafetyError('stock evidence for the single first-use trial is required')
        qualification = plan.trial_capability(snapshot, baseline)
    if operation in ('campaign', 'adaptive', 'probe'):
        grants = {} if grants is None else grants
        missing = plan.capabilities - grants.keys()
        if missing:
            raise SafetyError('unapproved capabilities: ' + ', '.join(sorted(missing)))
        for key, codes in getattr(plan, 'code_requests', {}).items():
            if not set(codes) <= set(grants[key]):
                raise SafetyError(f'unapproved code coverage for {key}')
    predecessors = ('signal',) if plan is None else ('baseline', 'trial', 'campaign', 'adaptive', 'probe')
    dcr, preceding = profile.verify(Stage.SIGNAL, 'signal', snapshot, previous, allowed_previous=predecessors)
    state_root = Path.home() / '.mgpd-direct-r02' if state_root is None else Path(state_root)
    with _bench_lease(state_root, profile.ipv4) as marker:
        latest = state_root / f'{profile.ipv4}.receipt'
        if marker.exists():
            raise SafetyError('bench recovery must start with operator-verified diagnosis')
        if not latest.is_file() or latest.read_text(encoding='ascii') != profile.previous_sha256:
            raise SafetyError('previous receipt is not the latest completed stage on this workstation')
        evidence_dir = Path(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=False)
        _json_file(evidence_dir/'profile.json', asdict(profile))
        profiler = OperationProfile()
        audit = Journal(evidence_dir/'events.jsonl', profiler=profiler)
        result = dict(stage=operation, origin='BAGET_DIRECT', ipv4=profile.ipv4,
                      server_version=profile.server_version, adapter_revision=profile.adapter_revision,
                      snapshot_sha256=snapshot.digest, niisi_policy=profile.niisi_policy,
                      stock_icr_profile=profile.stock_icr_profile(), operator=profile.operator,
                      approval_reference=profile.approval_reference, previous_sha256=profile.previous_sha256,
                      previous_post_close_reference=profile.previous_post_close_reference,
                      trial_reference=trial_reference, qualification=qualification,
                      qualification_codes=[] if qualification is None else plan.code_requests.get(qualification, []),
                      remote_idle_after_close_verified=False, completed_points=[])
        if run_metadata is not None:
            result['run'] = run_metadata
        if plan is not None:
            _json_file(evidence_dir/'plan.json', asdict(plan))
        _json_file(marker, {**result, 'outcome': 'in_progress', 'evidence_dir': str(evidence_dir.resolve())})
        engine = None
        try:
            with ExitStack() as stack:
                ctl, data = _open_pair(stack, profile.ipv4, audit)
                link = SequenceLink(ctl, data, snapshot, dcr, Journal(evidence_dir/'wire.jsonl', profiler=profiler), plan=plan)
                probe = BagetTransport(link, profiler=profiler)
                initial = _inspect(probe, profile, require_idle=True)
                _check_stable_pins(initial['pins'], preceding['pins'])
                stock_kipix = probe.spi_read(Opcode.READ_ARRAY, KIPIX.address, KIPIX.size)
                _json_file(evidence_dir/'before.json', {**initial, 'kipix_hex': stock_kipix.hex()})
                final = initial
                if plan is not None:
                    if stock_kipix != baseline:
                        raise SafetyError('active KIPIX differs from the captured and reviewed baseline')
                    link.write_permitted = True
                    accepted_pins = initial['pins'].copy()

                    def check_idle_pins(pins):
                        _pins_idle(pins, profile.shutter_idle)
                        _check_stable_pins(pins, accepted_pins)

                    engine = SequenceEngine(link, time, audit, evidence_dir, plan=plan, profiler=profiler,
                        snapshot=snapshot, dcr=dcr,
                        **profile.stock_icr_profile(), assert_idle_pins=check_idle_pins, accepted_pins=accepted_pins)
                    engine.connect()
                    engine.expected_kipix = baseline
                    if driver is not None:
                        result.update(driver(engine, evidence_dir))
                    else:
                        for point in plan.points:
                            target = kipix_target(baseline, plan.dacs(point))
                            engine.point = point.label
                            engine.staged = point.matrix(snapshot)
                            engine.apply_kipix(expected=engine.expected_kipix, target=target)
                            frame = engine.acquire(stimulus=point.stimulus)
                            result['completed_points'].append(dict(label=point.label, attempt_id=frame.metadata['attempt_id'],
                                kipix_target_hex=target.hex(), configuration_sha256=engine.installed_digest))
                    current = engine.expected_kipix
                    if engine.installed_digest is not None or engine.frequency is not None or current != baseline:
                        engine.restore(snapshot, expected=current, baseline=baseline)
                    final = _inspect(engine.transport, profile, require_idle=True)
                    _check_stable_pins(final['pins'], initial['pins'])
                    _json_file(evidence_dir/'after.json', {**final, 'kipix_hex': baseline.hex()})
                link.check_streams()
                if engine is None:
                    probe.close()
                else:
                    engine.close()
                audit.append(dict(utc=utc(), state='sockets_closed', protocol_goodbye=False))
            result.update(final, outcome='completed', kipix_hex=stock_kipix.hex())
            _json_file(evidence_dir/'result.json', result)
            _write_atomic(latest, sha256((evidence_dir/'result.json').read_bytes()).hexdigest())
            marker.unlink()
            return result
        except BaseException as error:
            result.update(outcome='recovery_required', error=str(error), error_type=type(error).__name__,
                          last_phase=None if engine is None else engine.failed_phase or engine.phase,
                          shutter_may_have_started=bool(engine is not None and engine.last_shutter_dispatched))
            _json_file(evidence_dir/'result.json', result)
            _json_file(marker, {**result, 'evidence_dir': str(evidence_dir.resolve())})
            raise
        finally:
            _json_file(evidence_dir/'timing.json', profiler.document(engine.origin if engine else 'BAGET_DIRECT'))
