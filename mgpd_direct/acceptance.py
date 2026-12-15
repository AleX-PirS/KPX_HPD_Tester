"""Opt-in staged use of the physical Baget v2.00 DIRECT_COMPAT transport."""
from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
from enum import Enum
from hashlib import sha256
from ipaddress import IPv4Address
import json
import os
from pathlib import Path
import re
import select
import socket
import time
from tempfile import NamedTemporaryFile

from .engine import Journal, utc
from .matrix import MatrixSnapshot, WIN205_CFG_TRAILER, pack_config
from .physical import _OWNER, _READ_ONLY
from .protocol import (BagetTransport, CAMPAIGN_VERSION, CONTROL_PORT, DATA_PORT, FCLK_BANKS,
                       Opcode, SafetyError)
from .registers import Action, CHIP_ID, CHIP_ID_VALUE, DCR, OMR, ICR, STAND_OMR, State, Status, stand_omr_matches
from .stock_compat import ICR_OBSERVED, StockCompatEngine


class Stage(str, Enum):
    DIAGNOSE = 'diagnose'
    CONFIGURE = 'configure'
    CLOCK = 'clock'
    BACKGROUND = 'background'
    SIGNAL = 'signal'


PREVIOUS = {Stage.CONFIGURE: Stage.DIAGNOSE, Stage.CLOCK: Stage.CONFIGURE, Stage.BACKGROUND: Stage.CLOCK,
            Stage.SIGNAL: Stage.BACKGROUND}
MEASUREMENT = (Stage.BACKGROUND, Stage.SIGNAL)
CLOCK_CHANGES = (Stage.CLOCK, *MEASUREMENT)
_DCR_READ = b'SPI READ CMD 3 ADDR 4096 SIZE 14 FRQ 1 MHz\r\n'
_DCR_WRITE = b'SPI WRITE CMD 2 ADDR 4096 SIZE 14 FRQ 1 MHz'
_ICR_WRITE = b'SPI WRITE CMD 2 ADDR 0 SIZE 4 FRQ 1 MHz'
_OMR_WRITE = b'SPI WRITE CMD 2 ADDR 32 SIZE 6 FRQ 1 MHz'
_CFG_WRITE = b'SPI WRITE CMD 120 ADDR 4660 SIZE 4100 FRQ 1 MHz'
_COUNTER_READS = tuple(f'SPI READ CMD {op} ADDR 4660 SIZE 2048 FRQ 1 MHz'.encode()
                       for op in (85, 86, 87))
_STABLE_PINS = ('BP', 'VD', 'VA', 'SS', 'PCB', 'POR', 'RST', 'POL', 'CSEL', 'M1')


def _reference(value):
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class BenchProfile:
    ipv4: str
    server_version: str
    adapter_revision: int
    operation: str
    operator: str
    approval_reference: str
    campaign_finished: bool
    competing_client_closed: bool
    stock_handoff_reference: str
    shutter_idle: int | None = None
    dcr_hex: str = ''
    snapshot_sha256: str = ''
    snapshot_evidence: str = ''
    niisi_policy: str = ''
    icr_and_trailer_reference: str = ''
    reset_preserves_init: bool | None = None
    config_enable_before_cfg: bool | None = None
    config_enable_after_cfg: bool | None = None
    fclk_reference: str = ''
    stimulus_reference: str = ''
    previous_sha256: str = ''
    previous_post_close_reference: str = ''
    recovery_reference: str = ''

    @classmethod
    def load(cls, path):
        try:
            return cls(**json.loads(Path(path).read_text(encoding='utf-8')))
        except TypeError as error:
            raise ValueError(f'invalid bench profile: {error}') from error

    def verify(self, stage, authorized, snapshot, previous, *, allowed_previous=None):
        if authorized != stage.value or self.operation != stage.value:
            raise SafetyError('stage requires matching explicit CLI and profile authorization')
        ip = IPv4Address(self.ipv4)
        if ip.is_unspecified or ip.is_multicast or ip.is_loopback or ip.is_reserved:
            raise SafetyError('an explicitly confirmed unicast Baget address is required')
        if (self.server_version != CAMPAIGN_VERSION or type(self.adapter_revision) is not int
                or self.adapter_revision not in (0, 1) or stage != Stage.DIAGNOSE and self.adapter_revision != 1):
            raise SafetyError('r02 requires Baget v2.00 and adapter V.01 for writes')
        if (self.campaign_finished is not True or self.competing_client_closed is not True
                or not all(map(_reference, (self.operator, self.approval_reference, self.stock_handoff_reference)))):
            raise SafetyError('operator, handoff after FAST v01, and sole ownership required')
        if stage == Stage.DIAGNOSE:
            return b'', None
        if not isinstance(snapshot, MatrixSnapshot) or snapshot.synthetic or snapshot.digest != self.snapshot_sha256:
            raise SafetyError('confirmed nonsynthetic 1024-pixel snapshot with exact digest required')
        if (not _reference(self.snapshot_evidence) or not _reference(self.icr_and_trailer_reference)
                or self.niisi_policy not in ('preserve_confirmed_active', 'v05_zero_confirmed')
                or any(type(value) is not bool for value in (self.reset_preserves_init,
                        self.config_enable_before_cfg, self.config_enable_after_cfg))):
            raise SafetyError('snapshot and stock ICR/DCR/CFG transfer evidence required')
        if self.niisi_policy == 'v05_zero_confirmed' and any(
                word for i, word in enumerate(snapshot.words) if i % 32 < 16):
            raise SafetyError('v05 zero policy requires 512 already-zero NIISI words in the approved snapshot')
        if (type(self.shutter_idle) is not int or self.shutter_idle not in (0, 1)
                or not isinstance(self.dcr_hex, str) or not re.fullmatch(r'[0-9A-Fa-f]{28}', self.dcr_hex)):
            raise SafetyError('confirmed idle shutter pin and 14 DCR bytes required')
        if stage in CLOCK_CHANGES and not _reference(self.fclk_reference):
            raise SafetyError('stock FCLK and experimental scope evidence required')
        if stage == Stage.SIGNAL and not _reference(self.stimulus_reference):
            raise SafetyError('stock CTRL PWM evidence required')
        if previous is None or not _reference(self.previous_post_close_reference):
            raise SafetyError('previous receipt and post-close operator observation required')
        raw = Path(previous).read_bytes()
        doc = json.loads(raw)
        if not isinstance(doc, dict) or not isinstance(doc.get('pins'), dict):
            raise SafetyError('invalid previous stage receipt')
        expected = (PREVIOUS[stage].value,) if allowed_previous is None else allowed_previous
        if (sha256(raw).hexdigest() != self.previous_sha256 or doc.get('outcome') != 'completed'
                or doc.get('stage') not in expected or doc.get('ipv4') != str(ip)
                or doc.get('server_version') != self.server_version or doc.get('adapter_revision') != self.adapter_revision
                or doc.get('chip_id') != 'C0FFEE02' or doc.get('dcr_hex') != self.dcr_hex.lower()
                or not stand_omr_matches(int(doc.get('omr', '0'), 16), doc['pins'].get('POL', 0))
                or doc.get('pins', {}).get('SHTR') != self.shutter_idle
                or doc.get('pins', {}).get('CTRL') != 0):
            raise SafetyError('previous receipt does not match the bench profile or idle pins')
        if stage in CLOCK_CHANGES and (doc.get('snapshot_sha256'), doc.get('niisi_policy')) != (
                self.snapshot_sha256, self.niisi_policy):
            raise SafetyError('previous receipt refers to a different snapshot or NIISI policy')
        if stage in CLOCK_CHANGES and doc.get('stock_icr_profile') != self.stock_icr_profile():
            raise SafetyError('previous receipt refers to a different stock ICR profile')
        _require_idle(doc, self.shutter_idle)
        return bytes.fromhex(self.dcr_hex), doc

    def stock_icr_profile(self):
        return dict(reset_preserves_init=self.reset_preserves_init,
                    config_enable_before_cfg=self.config_enable_before_cfg,
                    config_enable_after_cfg=self.config_enable_after_cfg)


class SocketLink:
    """One control socket and a silent data socket for non-streaming operation."""
    def __init__(self, control, data, stage, snapshot, dcr, wire_log):
        self.control, self.data, self.stage, self.snapshot = control, data, stage, snapshot
        self.dcr = dcr
        self.wire_log = wire_log
        self.write_permitted = False
        self.closed = False
        self.cfg = None if snapshot is None else pack_config(snapshot.words) + WIN205_CFG_TRAILER
        self.clock_script = FCLK_BANKS[5] + FCLK_BANKS[100]
        self.clock_offset = 0
        self.last_exchange = {}
        self.last_icr = None

    def observe_exchange(self, command, response, ok, payload_size, expected_size):
        self.last_exchange = dict(command=command.decode('ascii').rstrip(), response=repr(response[:512]),
                                  expected_echo=command.decode('ascii').rstrip(),
                                  response_bytes=len(response), payload_bytes=payload_size,
                                  expected_response_bytes=expected_size, accepted=ok)
        if not ok and command.startswith(b'SPI WRITE CMD 120 ') and payload_size==4100:
            self.last_exchange['observed_cfg_echo_anomaly'] = (
                response.startswith(WIN205_CFG_TRAILER) and response[4:] == command[4:])
        if ok and expected_size == ICR.size and command.startswith(b'SPI READ CMD 3 ADDR 0 SIZE '):
            self.last_icr = int.from_bytes(response[-ICR.size:], 'little')

    def _record(self, direction, data):
        self.wire_log.append(dict(utc=utc(), monotonic_ns=time.monotonic_ns(), direction=direction,
                                  bytes=len(data), hex=data.hex()))

    def _data_must_be_silent(self):
        if select.select([self.data], [], [], 0)[0]:
            raise ConnectionError('SRW data socket closed or unexpectedly readable')

    def _permits(self, packet):
        if packet in _READ_ONLY or packet == _DCR_READ:
            return True
        if self.stage == Stage.DIAGNOSE or not self.write_permitted:
            return False
        header, delimiter, payload = packet.partition(b'\r\n')
        if not delimiter:
            return False
        if header == b'I2C WRITE ADDR 96 SIZE 2' and len(payload) == 2:
            return self.stage in CLOCK_CHANGES and payload == self.clock_script[self.clock_offset:self.clock_offset+2]
        if self.stage == Stage.CLOCK:
            return False
        if header == _DCR_WRITE:
            return payload == self.dcr
        if header == _OMR_WRITE:
            return payload == STAND_OMR.to_bytes(6, 'little')
        if header == _CFG_WRITE:
            return payload == self.cfg
        if header == _ICR_WRITE and len(payload) == ICR.size:
            allowed = (ICR_OBSERVED | int(Action.FSM_RESET) | int(Action.BUFFER_INIT)
                       | int(Action.CONFIG_ENABLE) | int(Action.CONFIG_APPLY))
            if self.stage in MEASUREMENT:
                allowed |= int(Action.READOUT_ENABLE)
            return not int.from_bytes(payload, 'little') & ~allowed
        if self.stage not in MEASUREMENT:
            return False
        if payload:
            return False
        return (header in _COUNTER_READS or header in
                (b'SET_PINS SHUTTER 1 TIME 10000000', b'SET_PINS CTRL 0')
                or self.stage == Stage.SIGNAL and header == b'SET_PINS CTRL 1 F=100 W=5000')

    @property
    def matrix_transfer_available(self):
        # The production connector opens IPv4 TCP. AF_UNIX is used only by the
        # isolated protocol fixtures, which have no PLC receiver to overrun.
        return getattr(self.control, 'family', None) == getattr(socket, 'AF_UNIX', -1)

    def send(self, packet, timeout):
        header, _, payload = packet.partition(b'\r\n')
        if not self.matrix_transfer_available and (header.startswith(b'SPI WRITE CMD 120 ') or len(payload) > 4096):
            raise SafetyError('Прямая запись CFG заблокирована: безопасный обмен с Багет v2.00 не подтвержден')
        if self.closed or not self._permits(packet):
            raise SafetyError('command outside the authorized DIRECT_COMPAT stage')
        self.check_streams()
        self._record('tx_attempt', packet)
        self.control.settimeout(timeout)
        self.control.sendall(packet)
        if packet.startswith(b'I2C WRITE '):
            self.clock_offset += 2

    def recv(self, size, timeout):
        self.control.settimeout(timeout)
        received = self.control.recv(size)
        self._record('rx', received)
        self._data_must_be_silent()
        return received

    def check_streams(self):
        self._data_must_be_silent()
        if select.select([self.control], [], [], 0)[0]:
            raise ConnectionError('control socket closed or unexpectedly readable between exchanges')

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.control.close()
            finally:
                self.data.close()


@contextmanager
def _bench_lease(root, ipv4):
    from calibration_campaign.hardware_owner import physical_owner

    root.mkdir(parents=True, exist_ok=True)
    tag = str(IPv4Address(ipv4))
    if not _OWNER.acquire(blocking=False):
        raise SafetyError('Baget already owned in this process')
    try:
        # Keep the file in place: deleting it could split the lock between inodes.
        with physical_owner(), (root / f'{tag}.lock').open('a+b') as handle:
            if os.name == 'nt':
                import msvcrt
                handle.seek(0)
                if not handle.read(1):
                    handle.write(b'\x00')
                    handle.flush()
                handle.seek(0)
                try:
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                except OSError as error:
                    raise SafetyError('Baget already owned by another local r02 process') from error
            else:
                import fcntl
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise SafetyError('Baget already owned by another local r02 process') from error
            yield root / f'{tag}.unverified.json'
    finally:
        _OWNER.release()


def _open_pair(stack, ipv4, log):
    deadline = time.monotonic() + 3
    control = stack.enter_context(socket.create_connection((ipv4, CONTROL_PORT), 3))
    log.append(dict(utc=utc(), state='control_connected_awaiting_data'))
    while deadline > time.monotonic():
        try:
            data = stack.enter_context(socket.create_connection(
                (ipv4, DATA_PORT), max(0.01, deadline - time.monotonic())))
        except ConnectionRefusedError:
            time.sleep(.025)
        else:
            return control, data
    raise TimeoutError('control may have been accepted but data pairing did not complete')


def _pins_idle(pins, shutter_idle):
    if pins.get('CTRL') != 0 or pins.get('SHTR') != shutter_idle:
        raise SafetyError('CTRL/SHUTTER readback differs from the idle profile')


def _check_stable_pins(current, baseline):
    changed = [key for key in _STABLE_PINS if current.get(key) != baseline.get(key)]
    if changed:
        raise SafetyError(f'GPIO readback differs from the accepted state: {", ".join(changed)}')


def _require_idle(observed, shutter_idle):
    _pins_idle(observed['pins'], shutter_idle)
    icr = Status(int(observed['icr'], 16))
    if not icr.shutter_wait_empty:
        raise SafetyError(f'ICR=0x{icr.word:08X}: требуется SHUTTER_WAIT и пустые FIFO (0x55)')


def _inspect(transport, profile, *, require_idle):
    status = transport.status()
    if (status.version, status.adapter_revision, status.demo) != (
            profile.server_version, profile.adapter_revision, False):
        raise SafetyError('live STATUS differs from the authorized build, board or run mode')
    if transport.read_register(CHIP_ID) != CHIP_ID_VALUE:
        raise SafetyError('live CHIP_ID is not C0FFEE02')
    omr = transport.read_register(OMR)
    icr = Status(transport.read_register(ICR))
    pins = transport.pins()
    if not stand_omr_matches(omr, pins.get('POL', 0)):
        raise SafetyError('live OMR differs from the accepted experiment or POL readback')
    dcr = transport.spi_read(Opcode.READ_ARRAY, DCR.address, DCR.size)
    result = dict(chip_id=f'{CHIP_ID_VALUE:08X}', server_build=status.build, omr=f'{omr:012X}',
                  icr=f'{icr.word:08X}', dcr_hex=dcr.hex(), pins=pins)
    if require_idle:
        _require_idle(result, profile.shutter_idle)
        if dcr.hex() != profile.dcr_hex.lower():
            raise SafetyError('live DCR differs from the authorized stock DCR')
    return result


def _json_file(path, doc):
    raw = json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + '\n'
    _write_atomic(path, raw)


def _write_atomic(path, content):
    temp = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def run_stage(profile, stage, authorized, evidence_dir, *, snapshot=None, previous=None, state_root=None):
    """Run one stage. No automatic reconnect, power commands or writes after fault."""
    stage = Stage(stage)
    dcr, previous_result = profile.verify(stage, authorized, snapshot, previous)
    state_root = Path.home() / '.mgpd-direct-r02' if state_root is None else Path(state_root)
    with _bench_lease(state_root, profile.ipv4) as marker:
        recovering = marker.exists()
        if recovering and (stage != Stage.DIAGNOSE or not _reference(profile.recovery_reference)
                           or type(profile.shutter_idle) is not int or profile.shutter_idle not in (0, 1)):
            raise SafetyError(f'disconnect recovery must start with operator-verified diagnosis: {marker}')
        latest = state_root / f'{profile.ipv4}.receipt'
        if stage != Stage.DIAGNOSE and (not latest.is_file() or latest.read_text(encoding='ascii') != profile.previous_sha256):
            raise SafetyError('previous receipt is not the latest completed stage on this workstation')
        evidence_dir = Path(evidence_dir)
        evidence_dir.mkdir(parents=True, exist_ok=False)
        _json_file(evidence_dir/'profile.json', asdict(profile))
        audit, wire = Journal(evidence_dir/'events.jsonl'), Journal(evidence_dir/'wire.jsonl')
        identity = dict(stage=stage.value, origin='BAGET_DIRECT', ipv4=profile.ipv4,
                        server_version=profile.server_version, adapter_revision=profile.adapter_revision,
                        operator=profile.operator, approval_reference=profile.approval_reference,
                        snapshot_sha256=profile.snapshot_sha256, niisi_policy=profile.niisi_policy,
                        previous_sha256=profile.previous_sha256, stock_handoff_reference=profile.stock_handoff_reference,
                        previous_post_close_reference=profile.previous_post_close_reference,
                        stock_icr_profile=profile.stock_icr_profile(),
                        recovery_reference=profile.recovery_reference, stock_icr_reference=profile.icr_and_trailer_reference,
                        fclk_reference=profile.fclk_reference, stimulus_reference=profile.stimulus_reference)
        _json_file(marker, {**identity, 'outcome': 'in_progress', 'evidence_dir': str(evidence_dir.resolve())})
        result = {**identity}
        engine = None
        try:
            with ExitStack() as stack:
                control, data = _open_pair(stack, profile.ipv4, audit)
                link = SocketLink(control, data, stage, snapshot, dcr, wire)
                probe = BagetTransport(link)
                initial = _inspect(probe, profile, require_idle=stage != Stage.DIAGNOSE)
                _json_file(evidence_dir/'before.json', initial)
                result.update(initial)
                if recovering:
                    _require_idle(initial, profile.shutter_idle)
                if previous_result is not None:
                    _check_stable_pins(initial['pins'], previous_result['pins'])
                if stage == Stage.CLOCK:
                    link.write_permitted = True
                    probe.set_fclk(5)
                    at_five = _inspect(probe, profile, require_idle=True)
                    _json_file(evidence_dir/'at_measurement_clock.json', at_five)
                    _check_stable_pins(at_five['pins'], initial['pins'])
                    probe.set_fclk(100)
                    final = _inspect(probe, profile, require_idle=True)
                    _json_file(evidence_dir/'after.json', final)
                    _check_stable_pins(final['pins'], initial['pins'])
                    result.update(final, fclk_commands_mhz=[5, 100], fclk_measured_mhz=None)
                elif stage != Stage.DIAGNOSE:
                    link.write_permitted = True
                    engine = StockCompatEngine(link, time, audit, evidence_dir, snapshot=snapshot, dcr=dcr,
                        **profile.stock_icr_profile(),
                        assert_idle_pins=lambda pins: _pins_idle(pins, profile.shutter_idle))
                    engine.connect()
                    if stage == Stage.CONFIGURE:
                        engine.commit()
                    else:
                        frame = engine.acquire(stimulus=stage == Stage.SIGNAL)
                        result['attempt_id'] = frame.metadata['attempt_id']
                        result['configuration_sha256'] = frame.metadata['configuration_sha256']
                    final = _inspect(engine.transport, profile, require_idle=True)
                    _json_file(evidence_dir/'after.json', final)
                    _check_stable_pins(final['pins'], initial['pins'])
                    result.update(final)
                link.check_streams()
                if engine is not None:
                    engine.close()
                else:
                    probe.close()
                audit.append(dict(utc=utc(), state='sockets_closed', protocol_goodbye=False))
            result.update(outcome='completed', remote_idle_after_close_verified=False)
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
