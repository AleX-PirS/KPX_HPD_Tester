"""Baget TCP codec. Control stream carries both headers and ordinary SPI/I2C data."""
import re
from dataclasses import dataclass
from enum import IntEnum
from threading import RLock
from time import monotonic, perf_counter
from typing import Protocol

from .matrix import CFG_BYTES, COUNTER_BYTES, WIN205_CFG_TRAILER, Counter, uint
from .registers import MATRIX_DUMMY, REGISTERS

CONTROL_PORT = 7756
DATA_PORT = 7757
DISCOVERY_PORT = 7755
VERSIONS = {
    '1.09': b'v1.09 2025.12.24 16-43',
    '2.00': b'v2.00 2026.07.30 17:30',
    '2.01': b'v2.01 2026.09.08 10:02',
}
R01_VERSIONS = frozenset(('2.00', '2.01'))
CAMPAIGN_VERSION = '2.00'

# Register/value writes reconstructed from the Board constructor and set_fclk.
FCLK_BANKS = {
    # Extracted from exact MGPDLab v2.05; used in temporary paired-clock trial.
    50: bytes.fromhex('03ff 1080 1180 1280 1380 1480 1580 1680 1780 b7c0 1a00 1b01 1c00 1d10 1e00 1f00 2000 2100 b1a0 100f 2ae4 2bf8 2c00 2d07 2e00 2ff0 305b 3180 a500 03fe'),
    5: bytes.fromhex('03ff 1080 1180 1280 1380 1480 1580 1680 1780 b7c0 1a00 1b01 1c00 1d10 1e00'
                     ' 1f00 2000 2100 b1a0 100f 2a42 2b36 2c00 2d58 2e00 2ff3 3060 3100 a500 03fe'),
    100: bytes.fromhex('03ff 1080 1180 1280 1380 1480 1580 1680 1780 b792 1ae5 1b02 1c00 1d0d 1eff'
                       ' 1fff 2042 2102 b1a0 104f 2a00 2b01 2c00 2d02 2e00 2f00 3000 3100 a500 03fe'),
    25: bytes.fromhex('03ff 1080 1180 1280 1380 1480 1580 1680 1780 b7c0 1a00 1b01 1c00 1d10 1e00'
                     ' 1f00 2000 2100 b1a0 100f 2ae4 2bf8 2c00 2d10 2e00 2ff0 30b7 3100 a500 03fe'),
}


def spi_mhz(value):
    if type(value) is not int or not 1 <= value <= 50:
        raise ValueError('SCLK must be an integer from 1 to 50 MHz in the Baget command')
    return value


@dataclass(frozen=True)
class SpiClocks:
    registers: int = 1
    config: int = 1
    fifo: int = 1

    def __post_init__(self):
        for value in (self.registers, self.config, self.fifo):
            spi_mhz(value)

    def select(self, opcode, explicit):
        if explicit is not None:
            return spi_mhz(explicit)
        if isinstance(opcode, Counter):
            return self.fifo
        if opcode is Opcode.WRITE_MATRIX_CFG:
            return self.config
        return self.registers


class ProtocolError(RuntimeError):
    pass


class SafetyError(RuntimeError):
    pass


class Link(Protocol):
    def send(self, data: bytes, timeout: float) -> None: ...
    def recv(self, size: int, timeout: float) -> bytes: ...
    def close(self) -> None: ...


class Opcode(IntEnum):
    READ_ARRAY = 0x03
    READ_BYTE = 0x13
    WRITE_ARRAY = 0x02
    WRITE_BYTE = 0x12
    WRITE_MATRIX_CFG = 0x78


@dataclass(frozen=True)
class BoardStatus:
    version: str
    build: str
    demo: bool
    adapter_revision: int | None


_STATUS = re.compile(rb'STATUS\nFIRMWARE VERSION: ([^\r\n]+)\nDEMO MODE: (ON|OFF)'
                     rb'\nADAPTER BOARD: (?:PRESENT V\.([0-9]{2})|(ABSENT))\r\n')
_PINS = re.compile(rb'GET_PINS ((?:[A-Z0-9]+=-?\d+ ?)+)\r\n')
_PULSE_ESTIMATE = re.compile(rb'TEST_PULSE GET (-1|\d{1,19})\r\n')


def decode_board_status(header):
    match = _STATUS.fullmatch(header)
    if not match:
        raise ProtocolError('unexpected STATUS response')
    firmware, demo, revision, _ = match.groups()
    known = next((name for name, build in VERSIONS.items() if build == firmware), None)
    if known is None:
        raise SafetyError(f'unidentified server build: {firmware!r}')
    return BoardStatus(known, firmware.decode('ascii'), demo == b'ON',
                       None if revision is None else int(revision))


class BagetTransport:
    def __init__(self, link: Link, *, timeout=1.0, clock=monotonic, sclk=SpiClocks(), profiler=None):
        if not 0 < timeout <= 30:
            raise ValueError('invalid transport timeout')
        self.link = link
        self.timeout = timeout
        self.clock = clock
        self.sclk = sclk
        self.profiler = profiler
        self.closed = False
        self._lock = RLock()
        self._incoming = bytearray()
        self.board_status = None
        self.requests = 0
        self.tx_bytes = 0
        self.rx_bytes = 0

    def close(self):
        with self._lock:
            if not self.closed:
                self.closed = True
                self._incoming.clear()
                self.link.close()

    def _time_left(self, deadline):
        remaining = deadline - self.clock()
        if remaining <= 0:
            raise TimeoutError('Baget transaction deadline expired')
        return remaining

    def _receive(self, deadline):
        chunk = self.link.recv(8192, self._time_left(deadline))
        if not chunk:
            raise EOFError('Baget disconnected during a response')
        self.rx_bytes += len(chunk)
        self._incoming.extend(chunk)

    def _header(self, deadline):
        while True:
            stop = self._incoming.find(b'\r\n')
            if 0 <= stop <= 510:
                end = stop + 2
                result = bytes(self._incoming[:end])
                del self._incoming[:end]
                return result
            if len(self._incoming) >= 512:
                raise ProtocolError('overlong Baget header')
            self._receive(deadline)

    def _exchange(self, line, *, payload=b'', size=0, prefix=False):
        with self._lock:
            if self.closed:
                raise ProtocolError('session closed, operator recovery required')
            deadline = self.clock() + self.timeout
            start = perf_counter()
            sent, received, ok = self.tx_bytes, self.rx_bytes, False
            recorder = getattr(self.link, 'observe_exchange', None)
            header = b''
            result = b''
            if recorder is not None:
                recorder(line, b'', None, len(payload), size)
            try:
                self.requests += 1
                packet = line + payload
                self.link.send(packet, self._time_left(deadline))
                self.tx_bytes += len(packet)
                header = self._header(deadline)
                if prefix:
                    if not header.startswith(line[:-2]):
                        raise ProtocolError(f'unexpected Baget reply: {header!r}')
                elif header != line:
                    # Only the narrowly scoped, verified v2.00 stock-CFG route
                    # may recognize its captured reply. Other links remain strict.
                    matches = getattr(self.link, 'matches_stock_cfg_reply', None)
                    if matches is None or size != 0 or not matches(line, payload, header):
                        raise ProtocolError(f'command echo differs: {header!r}')
                while len(self._incoming) < size:
                    self._receive(deadline)
                if len(self._incoming) != size:
                    raise ProtocolError('surplus bytes at end of Baget response')
                self._time_left(deadline)
                result = bytes(self._incoming)
                self._incoming.clear()
                ok = True
                return header if prefix else result
            except (OSError, EOFError, ProtocolError, SafetyError):
                if recorder is not None:
                    recorder(line, header + bytes(self._incoming), False, len(payload), size)
                self.close()
                raise
            finally:
                if recorder is not None and ok:
                    recorder(line, header + result, True, len(payload), size)
                if self.profiler is not None:
                    self.profiler.exchange(line, perf_counter() - start,
                                           self.tx_bytes-sent, self.rx_bytes-received, ok)

    def status(self):
        try:
            self.board_status = decode_board_status(self._exchange(b'STATUS\r\n', prefix=True))
            return self.board_status
        except (ProtocolError, SafetyError):
            self.close()
            raise

    def test_pulse_estimate(self):
        """Optional v2.01 telemetry. None means invalid or not ready, never a count of physical edges."""
        if self.board_status is None or self.board_status.version != '2.01':
            raise SafetyError('TEST_PULSE GET requires identified v2.01')
        match = _PULSE_ESTIMATE.fullmatch(self._exchange(b'TEST_PULSE GET\r\n', prefix=True))
        if match is None or int(match[1]) >= 2**63:
            self.close()
            raise ProtocolError('invalid TEST_PULSE GET response')
        value = int(match[1])
        return None if value == -1 else value

    def pins(self):
        match = _PINS.fullmatch(self._exchange(b'GET_PINS\r\n', prefix=True))
        if match is None:
            self.close()
            raise ProtocolError('invalid GET_PINS response')
        pairs = [part.split(b'=') for part in match[1].split()]
        pins = {k.decode('ascii'): int(v) for k, v in pairs}
        known = {'BP', 'VD', 'VA', 'SS', 'PCB'}
        if len(pairs) != len(pins) or not known <= pins.keys():
            self.close()
            raise ProtocolError('ambiguous GPIO response')
        return pins

    def spi_read(self, operation, address, size, *, sclk_mhz=None):
        address = uint(address, 16, 'SPI address')
        if isinstance(operation, Counter):
            if address != MATRIX_DUMMY or size != COUNTER_BYTES:
                raise ValueError('invalid counter buffer request')
        elif operation in (Opcode.READ_ARRAY, Opcode.READ_BYTE):
            self._check_register(operation, address, size)
        else:
            raise ValueError('unsupported SPI read operation')
        frequency = self.sclk.select(operation, sclk_mhz)
        line = f'SPI READ CMD {operation.value} ADDR {address} SIZE {size} FRQ {frequency} MHz\r\n'.encode('ascii')
        return self._exchange(line, size=size)

    def spi_write(self, operation, address, payload, *, sclk_mhz=None):
        address = uint(address, 16, 'SPI address')
        if not isinstance(payload, bytes):
            raise TypeError('SPI write payload must be bytes')
        size = len(payload)
        if operation is Opcode.WRITE_MATRIX_CFG:
            if address != MATRIX_DUMMY or not (
                size == CFG_BYTES or size == CFG_BYTES + 4 and payload.endswith(WIN205_CFG_TRAILER)
            ):
                raise ValueError('invalid configuration payload length or trailer')
        elif operation in (Opcode.WRITE_ARRAY, Opcode.WRITE_BYTE):
            self._check_register(operation, address, size)
        else:
            raise ValueError('unsupported SPI write operation')
        frequency = self.sclk.select(operation, sclk_mhz)
        line = f'SPI WRITE CMD {operation.value} ADDR {address} SIZE {size} FRQ {frequency} MHz\r\n'.encode('ascii')
        self._exchange(line, payload=payload)

    @staticmethod
    def _check_register(operation, address, size):
        if type(size) is not int or size < 1:
            raise ValueError('invalid register transfer size')
        if operation in (Opcode.READ_BYTE, Opcode.WRITE_BYTE) and size != 1:
            raise ValueError('single-byte opcode expects one byte')
        if not any(r.address <= address and address + size <= r.address + r.size for r in REGISTERS):
            raise ValueError('register transfer crosses a register range')

    def read_register(self, register, *, sclk_mhz=None):
        return int.from_bytes(self.spi_read(Opcode.READ_ARRAY, register.address, register.size,
                                            sclk_mhz=sclk_mhz), 'little')

    def shutter(self, duration_us, *, level=1):
        if (type(duration_us) is not int or not 1 <= duration_us <= 1_000_000
                or duration_us != getattr(self, 'authorized_exposure_us', 10_000)):
            raise SafetyError('exposure differs from the authorized profile')
        if type(level) is not int or level not in (0, 1):
            raise ValueError('invalid SHUTTER level')
        self._exchange(f'SET_PINS SHUTTER {level} TIME {duration_us * 1000}\r\n'.encode('ascii'))

    def stop_crw(self):
        self._exchange(b'CRW STOP\r\n')

    def set_polarity(self, value):
        if type(value) is not int or value not in (0, 1):
            raise ValueError('invalid physical POL')
        self._exchange(f'SET_PINS POLARITY {value}\r\n'.encode('ascii'))

    def ctrl(self, stimulus):
        if type(stimulus) is not bool:
            raise ValueError('expected bool for campaign CTRL')
        line = b'SET_PINS CTRL 1 F=100 W=5000\r\n' if stimulus else b'SET_PINS CTRL 0\r\n'
        self._exchange(line)

    def set_fclk(self, mhz, *, grouped=False):
        if type(mhz) is not int or mhz not in FCLK_BANKS or type(grouped) is not bool:
            raise SafetyError('unsupported FCLK programming request')
        with self._lock:
            for payload in fclk_payloads(mhz, grouped=grouped):
                line = f'I2C WRITE ADDR 96 SIZE {len(payload)}\r\n'.encode('ascii')
                self._exchange(line, payload=payload)


def fclk_payloads(mhz, *, grouped=False):
    bank = FCLK_BANKS[mhz]
    writes = tuple(bank[i:i+2] for i in range(0, len(bank), 2))
    if not grouped:
        return writes
    groups = []
    for register, value in writes:
        if not groups or register != groups[-1][0] + len(groups[-1]) - 1:
            groups.append(bytearray((register,)))
        groups[-1].append(value)
    return tuple(map(bytes, groups))
