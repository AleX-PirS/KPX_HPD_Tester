"""Deterministic in-memory Baget peer with synthetic FSM timing and frame source."""
from collections import deque
from dataclasses import dataclass
import re

from .matrix import MatrixSnapshot, PIXELS, SIDE, WIN205_CFG_TRAILER
from .protocol import FCLK_BANKS, VERSIONS
from .pwm_v201 import FIXED_RECOVERY_TICKS, FIXED_SETUP_TICKS, PERIOD_TICKS, TIMER_TICK_NS, ctrl_gate_ticks
from .registers import CHIP_ID_VALUE, STAND_OMR, State


_CAPTURE_KIPIX = b''.join(int(word, 16).to_bytes(4, 'little') for word in (
    '33200396', '23581380', '23582300', '13902358', '234e135e', '23bc132c',
    '33ff2308', '33ff2356', '230033ff', '33e82300', '23003fe8', '33202358',
    '01f0f000', '00000000', '6b1ef844',
))


def fixture_snapshot():
    words = tuple(0x80200001 ^ (row << 5) ^ column if column < 16 else 0x84210944
                  for row in range(SIDE) for column in range(SIDE))
    return MatrixSnapshot(words, 'offline synthetic r01 fixture', True)


class VirtualClock:
    def __init__(self):
        self.ns = 0

    def monotonic(self):
        return self.ns / 1e9

    def sleep(self, seconds):
        if seconds < 0:
            raise ValueError('negative delay')
        self.ns += round(seconds * 1e9)


@dataclass(frozen=True)
class Exposure:
    number: int
    duration_us: int
    stimulus: bool
    pixels: tuple[int, ...]
    kipix: bytes
    fclk_mhz: int


def example_words(exposure):
    """Illustrative raw counters for diagnostics, with no analogue response model."""
    def word(position, channel):
        owned = position % 32 >= 16
        configured = exposure.pixels[position]
        if not owned or not configured & 0x100:
            return 0xffff
        if not exposure.stimulus or not configured & 0x400:
            return 0xffff
        return (0xfffe, 0xfffc, 0xfff8)[(position + channel + exposure.number) % 3]
    return tuple(tuple(word(p, i) for p in range(PIXELS)) for i in range(3))


def _counter_wire(words):
    """Scatter each word to its physical MISO positions, independently of MatrixCodec."""
    words = tuple(words)
    if len(words) != 1024:
        raise ValueError('synthetic source must supply 1024 words per counter')
    planes = bytearray(2048)
    for p, word in enumerate(words):
        if type(word) is not int or not 0 <= word <= 65535:
            raise ValueError('invalid synthetic counter word')
        row, column = divmod(p, 32)
        high_index = 64 * (row + 1) - 1 - column // 8
        for bit in range(16):
            if word & (1 << bit):
                planes[high_index - 4*bit] |= 1 << (column % 8)
    return bytes(planes)


def _config_words(payload):
    if len(payload) not in (4096, 4100):
        raise ValueError('invalid configuration extent')
    if len(payload) == 4100 and payload[4096:] != WIN205_CFG_TRAILER:
        raise ValueError('invalid v2.05 tail')
    words = [0] * 1024
    for offset, octet in enumerate(payload[:4096]):
        row, row_byte = divmod(offset, 128)
        plane, group = divmod(row_byte, 4)
        for bit in range(8):
            words[row * 32 + group * 8 + bit] |= ((octet >> bit) & 1) << (31 - plane)
    return tuple(words)


_SPI = re.compile(rb'SPI (READ|WRITE) CMD (\d+) ADDR (\d+) SIZE (\d+) FRQ 1 MHz\r\n')
_SHUTTER = re.compile(rb'SET_PINS SHUTTER 1 TIME (\d+)( WITH_CTRL_BURST)?\r\n')


class Simulator:
    def __init__(self, snapshot, *, clock=None, source=example_words, firmware='2.00',
                 chip_id=CHIP_ID_VALUE, omr=STAND_OMR, config_full_flag=True):
        self.clock = clock or VirtualClock()
        self.source = source
        self.firmware = firmware
        self.chip_id, self.omr = chip_id, omr
        self.other_snapshot = snapshot
        self.matrix = snapshot.words
        self.state = State.SHUTTER_WAIT
        self.init_finish = True
        self.config_enabled = False
        self.config_pending = None
        self.report_cfg_full = config_full_flag
        self.banks = {}
        self.kipix = bytearray(_CAPTURE_KIPIX)
        self.analog_enabled = True
        self.ctrl_on = False
        self.fclk = 100
        self.clock_bank = bytearray()
        self.exposure_end = None
        self.count_complete_at = None
        self.exposures = 0
        self.pulse_estimate = -1
        self.pending_pulse_estimate = 0
        self.configurations = 0
        self.fsm_resets = 0
        self.stuck = False

    def _tick(self):
        if self.exposure_end is not None and not self.stuck and self.clock.ns >= self.exposure_end:
            words = tuple(self.source(self.active_exposure))
            if len(words) != 3:
                raise ValueError('synthetic source must supply Low, Mid and High')
            self.banks = {85 + index: _counter_wire(channel) for index, channel in enumerate(words)}
            self.state = State.RDOUT_WAIT
            self.exposure_end = None
            self.count_complete_at = self.clock.ns
            self.pulse_estimate = self.pending_pulse_estimate

    def _icr(self):
        flags = sum(1 << (2*i) for i in range(3) if 85+i not in self.banks)
        if self.config_pending is None:
            flags |= 0x40
        elif self.report_cfg_full:
            flags |= 0x80
        return ((int(self.state) << 24) | (flags << 16) | (int(self.init_finish) << 9)
                | (int(self.config_enabled) << 28))

    def _write_icr(self, word):
        if word == 1 and self.state == State.SHUTTER_WAIT:
            self.fsm_resets += 1
            self.init_finish = False
            self.state = State.CONFIG_WAIT
        elif word == 0x100 and self.state == State.CONFIG_WAIT:
            self.banks.clear()
            self.config_enabled = False
            self.config_pending = None
        elif word == 0x200 and self.state in (State.SHUTTER_WAIT, State.MATRIX_CLR_FINISH):
            if self.state == State.MATRIX_CLR_FINISH:
                self.init_finish = True
                self.state = State.SHUTTER_WAIT
            elif self.init_finish:
                self.init_finish = False
            else:
                raise ValueError('init_finish is already cleared')
        elif word == 0x400 and self.state == State.SHUTTER_WAIT and not self.init_finish:
            self.state = State.MATRIX_CLR_FINISH
        elif word == 0x10000000 and not self.init_finish:
            if self.state == State.SHUTTER_WAIT:
                self.state = State.CONFIG_WAIT
                self.config_enabled = False
            elif self.state == State.CONFIG_WAIT:
                self.config_enabled = True
            else:
                raise ValueError('configuration gate in wrong state')
        elif word == 0x20000000 and self.state == State.CONFIG_WAIT and self.config_pending is not None:
            self.matrix = self.config_pending
            self.config_pending = None
            self.config_enabled = False
            self.state = State.MATRIX_CLR_FINISH
            self.configurations += 1
        elif word == 0x40000000 and self.state == State.RDOUT_WAIT and set(self.banks) == {85, 86, 87}:
            self.state = State.RDOUT_RUN
        else:
            raise ValueError('illegal ICR strobe, RO/W1C/RWAC bits must never be copied')

    def _read_spi(self, op, address, count):
        if op in (85, 86, 87):
            if self.state != State.RDOUT_RUN or count != 2048 or address != 0x1234 or op not in self.banks:
                raise ValueError('invalid, stale or already consumed FIFO')
            reply = self.banks.pop(op)
            if not self.banks:
                self.state = State.SHUTTER_WAIT
            return reply
        if op not in (3, 19) or op == 19 and count != 1:
            raise ValueError('invalid register read')
        blocks = {0: self._icr().to_bytes(4, 'little'), 0x20: self.omr.to_bytes(6, 'little'),
                  0x100: bytes(32), 0x1000: bytes.fromhex('10 17 1e 00 33 00 ae 02 28 02 d7 01 66 01'), 0x8000: self.kipix,
                  0xfacc: self.chip_id.to_bytes(4, 'little')}
        for base, block in blocks.items():
            if base <= address and address + count <= base + len(block):
                return bytes(block[address-base:address-base+count])
        raise ValueError('unmapped register read')

    def _write_spi(self, op, address, payload):
        if op == 0x78 and address == 0x1234 and self.state == State.CONFIG_WAIT and self.config_enabled:
            candidate = _config_words(payload)
            if any(candidate[p] != self.other_snapshot.words[p] for p in range(1024) if p % 32 < 16):
                raise ValueError('unowned pixels changed')
            self.config_pending = candidate
        elif op == 2 and address == 0 and len(payload) == 4:
            self._write_icr(int.from_bytes(payload, 'little'))
        elif op == 2 and address == 0x20 and self.state == State.MATRIX_CLR_FINISH and payload == self.omr.to_bytes(6, 'little'):
            return
        elif op == 18 and self.state == State.SHUTTER_WAIT and len(payload) == 1:
            if address == 0x803c and payload == b'\xa5':
                self.analog_enabled = True
            elif 0x8000 <= address < 0x803c:
                self.kipix[address - 0x8000] = payload[0]
            else:
                raise ValueError('invalid analog write')
        else:
            raise ValueError('invalid SPI write or state')

    def _start_shutter(self, duration_ns):
        if self.state != State.SHUTTER_WAIT or not self.init_finish or self.banks or self.fclk != 5:
            raise ValueError('new shutter cannot be armed in this state')
        if duration_ns != 10_000_000 or not self.analog_enabled:
            raise ValueError('invalid simulated exposure profile')
        self.exposures += 1
        self.active_exposure = Exposure(self.exposures, duration_ns // 1000, self.ctrl_on,
                                        self.matrix, bytes(self.kipix), self.fclk)
        self.state = State.SHUTTER_RUN
        self.pulse_estimate = -1
        self.pending_pulse_estimate = 0
        timer_ns = duration_ns
        if self.firmware == '2.01' and self.ctrl_on:
            gate_ticks = ctrl_gate_ticks(duration_ns)
            timer_ns = (gate_ticks + FIXED_SETUP_TICKS + FIXED_RECOVERY_TICKS) * TIMER_TICK_NS
            self.pending_pulse_estimate = gate_ticks // PERIOD_TICKS
        self.exposure_end = self.clock.ns + timer_ns

    def _i2c(self, payload):
        if self.state not in (State.SHUTTER_WAIT, State.CONFIG_WAIT) or len(payload) != 2:
            raise ValueError('unsafe clock update')
        if not self.clock_bank and payload != b'\x03\xff':
            raise ValueError('unexpected start of FCLK bank')
        self.clock_bank.extend(payload)
        if len(self.clock_bank) == 60:
            for frequency, data in FCLK_BANKS.items():
                if self.clock_bank == data:
                    self.fclk = frequency
                    self.clock_bank.clear()
                    return
            raise ValueError('unknown FCLK register sequence')

    def handle(self, packet):
        self._tick()
        line, delim, payload = packet.partition(b'\r\n')
        if not delim or len(line) > 254:
            raise ValueError('packet length outside simulator domain')
        line += delim
        spi = _SPI.fullmatch(line)
        timed = _SHUTTER.fullmatch(line)
        try:
            if spi:
                direction, op, address, size = spi.groups()
                op, address, size = int(op), int(address), int(size)
                if len(payload) != (size if direction == b'WRITE' else 0):
                    raise ValueError('invalid SPI payload length')
                if direction == b'READ':
                    return line + self._read_spi(op, address, size)
                self._write_spi(op, address, payload)
            elif line == b'I2C WRITE ADDR 96 SIZE 2\r\n':
                self._i2c(payload)
            elif payload:
                raise ValueError('unexpected binary payload')
            elif line == b'STATUS\r\n':
                build = VERSIONS.get(self.firmware, ('v' + self.firmware).encode('ascii'))
                return b'STATUS\nFIRMWARE VERSION: ' + build + b'\nDEMO MODE: OFF\nADAPTER BOARD: PRESENT V.01\r\n'
            elif line == b'GET_PINS\r\n':
                shutter = int(self.state == State.SHUTTER_RUN)
                s = f'GET_PINS BP=1 VD=1 VA=1 SS=1 PCB=1 POR=1 RST=1 SHTR={shutter} POL=0'
                return (s + f' CTRL={int(self.ctrl_on)} CSEL=0 M1=0\r\n').encode('ascii')
            elif timed and (timed[2] is None or self.firmware == '2.01'):
                self._start_shutter(int(timed[1]))
            elif line == b'TEST_PULSE GET\r\n' and self.firmware == '2.01':
                return f'TEST_PULSE GET {self.pulse_estimate}\r\n'.encode('ascii')
            elif line == b'SET_PINS CTRL 1 F=100 W=5000\r\n':
                self.ctrl_on = True
            elif line == b'SET_PINS CTRL 0\r\n':
                self.ctrl_on = False
            else:
                return line[:-2] + b'... - UNSUPPORTED COMMAND\r\n'
        except ValueError:
            # Synthetic diagnostics only. Firmware may echo an SPI write even on
            # failure or omit the binary part of a read. No physical ERROR ABI.
            return line[:-2] + b' SIM_REJECTED\r\n'
        return line


class MemoryLink:
    """Inject fragmentation and failures without sockets or target executables."""
    def __init__(self, simulator, *, chunks=(8192,), faults=()):
        if not chunks or any(type(n) is not int or n < 1 for n in chunks):
            raise ValueError('need positive fragment lengths')
        self.simulator = simulator
        self.chunks = deque(chunks)
        self.faults = deque(faults)
        self.pending = bytearray()
        self.closed = False
        self._timeout = False
        self.commands = []

    def send(self, data, timeout):
        if self.closed or self.pending:
            raise ConnectionError('memory link closed or previous response unconsumed')
        header = data.split(b'\r\n', 1)[0]
        self.commands.append(header)
        reply = self.simulator.handle(data)
        if self.faults and header.startswith(self.faults[0][0]):
            _, fault = self.faults.popleft()
            if fault == 'timeout':
                self._timeout = True
                return
            if fault == 'disconnect':
                return
            if fault == 'short':
                reply = reply[:-1]
            elif fault == 'surplus':
                reply += b'\xff'
            elif fault == 'bad_echo':
                reply = b'UNEXPECTED\r\n'
            else:
                raise ValueError(f'unknown synthetic fault {fault}')
        self.pending.extend(reply)

    def recv(self, size, timeout):
        if self._timeout:
            raise TimeoutError('synthetic link timeout')
        limit = min(size, self.chunks[0])
        self.chunks.rotate(-1)
        result = bytes(self.pending[:limit])
        del self.pending[:limit]
        return result

    def close(self):
        self.closed = True
        self.pending.clear()
