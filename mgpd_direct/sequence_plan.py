"""Frozen inputs and capability boundaries for a sequential Baget session."""
from dataclasses import asdict, dataclass, field
from hashlib import sha256
import json
from pathlib import Path

from .matrix import MIFI_FIELDS, OWNED_COLUMN, index, uint, update_mifi
from .protocol import FCLK_BANKS, SafetyError, SpiClocks
from .registers import KIPIX_DACS, dac_bytes

BIAS = 'DAC_CMP_BIAS_LSB'
BIAS_CODES = frozenset(range(100, 601, 100))
PRODUCTION_BIAS_CODES = range(min(BIAS_CODES), max(BIAS_CODES)+1)
DACS = frozenset((BIAS, *(f'DAC_CMP_{letter}' for letter in 'ABCD'), 'DAC_TST_REF1', 'DAC_TST_REF2'))
NUM_FIELDS = frozenset(f'CMP{letter}_TR' for letter in 'ABCD')
OPTIMIZATIONS = ('skip_reload', 'omit_500ms', 'omit_50ms', 'hold_fclk', 'group_i2c')


def digest_json(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class ClockPlan:
    configure: int = 5
    exposure: int = 5
    readout: int = 5
    standby: int = 100
    sclk: SpiClocks = SpiClocks()
    registers: int | None = None

    def __post_init__(self):
        if any(type(mhz) is not int or mhz not in FCLK_BANKS
               for mhz in (self.configure, self.exposure, self.readout, self.standby)):
            raise ValueError('FCLK phases must use extracted 5, 25, 50 or 100 MHz banks')
        if self.standby != 100 and not (self.configure == self.exposure == self.readout == self.standby == self.registers and ((self.standby,self.sclk) in ((25,SpiClocks(5,5,5)),(50,SpiClocks(10,10,10))))):
            raise ValueError('standby must use the historical bank or fixed 25/5 or 50/10 MHz production profile')
        if not isinstance(self.sclk, SpiClocks):
            raise ValueError('independent register, CFG and FIFO SCLK profiles required')
        if self.registers is not None and (type(self.registers) is not int or self.registers not in FCLK_BANKS):
            raise ValueError('unsupported FCLK bank for independent register operations')

    @property
    def digest(self):
        value = asdict(self)
        if self.registers is None:
            del value['registers']
        return digest_json(value)


REFERENCE_CLOCKS = ClockPlan()
CANDIDATE_25_5 = ClockPlan(25, 25, 25, 100, SpiClocks(5, 5, 5))


def _dac_code(name, code, *, allow_intermediate=False):
    if name not in DACS:
        raise ValueError(f'field outside the approved DAC interface: {name}')
    code = uint(code, 10, name)
    if name == BIAS and code not in (PRODUCTION_BIAS_CODES if allow_intermediate else BIAS_CODES):
        raise ValueError('CMP_BIAS_LSB code outside the authorized current domain')
    return code


@dataclass(frozen=True)
class Point:
    label: str
    stimulus: bool = False
    dac: dict = field(default_factory=dict)
    num: tuple = ()

    def __post_init__(self):
        if not isinstance(self.label, str) or not self.label.strip() or type(self.stimulus) is not bool:
            raise ValueError('point requires a label and explicit boolean stimulus')
        if not isinstance(self.dac, dict) or not isinstance(self.num, (tuple, list)):
            raise ValueError('point DAC and NUM inputs must be an object and array')
        object.__setattr__(self, 'dac', {name: _dac_code(name, value) for name, value in self.dac.items()})
        seen, updates = set(), []
        for entry in self.num:
            if not isinstance(entry, (tuple, list)) or len(entry) != 4:
                raise ValueError('each NUM entry must be [row, column, field, code]')
            row, col, name, value = entry
            pixel = index(row, col)
            if col < OWNED_COLUMN or name not in NUM_FIELDS or (pixel, name) in seen:
                raise ValueError('NUM must address a distinct confirmed trim field of a MIFI pixel')
            seen.add((pixel, name))
            updates.append((row, col, name, uint(value, 5, name)))
        object.__setattr__(self, 'num', tuple(updates))

    def matrix(self, snapshot):
        fields = {}
        for row, col, name, value in self.num:
            fields.setdefault((row, col), {})[name] = value
        return snapshot.update_owned({(r, c): update_mifi(snapshot.words[index(r, c)], **values)
                                      for (r, c), values in fields.items()})


@dataclass(frozen=True)
class SequencePlan:
    points: tuple[Point, ...]
    clocks: ClockPlan = REFERENCE_CLOCKS
    nominal_bias_lsb: int | None = None
    mode: str = 'DIRECT_COMPAT'
    skip_reload: bool = False
    omit_500ms: bool = False
    omit_50ms: bool = False
    hold_fclk: bool = False
    group_i2c: bool = False
    kipix_latch: bool = False

    def __post_init__(self):
        if not self.points or any(not isinstance(point, Point) for point in self.points):
            raise ValueError('at least one point is required')
        if len({point.label for point in self.points}) != len(self.points):
            raise ValueError('point labels must be unique')
        if not isinstance(self.clocks, ClockPlan) or self.mode not in ('DIRECT_COMPAT', 'DIRECT_FAST'):
            raise ValueError('invalid sequential mode or clock plan')
        if any(type(getattr(self, name)) is not bool for name in (*OPTIMIZATIONS, 'kipix_latch')):
            raise ValueError('optimizations and KIPIX activation must be explicit booleans')
        if self.mode != 'DIRECT_FAST' and self.optimizations:
            raise ValueError('select DIRECT_FAST to turn on any FAST optimization')
        if self.nominal_bias_lsb is not None:
            _dac_code(BIAS, self.nominal_bias_lsb)

    @classmethod
    def load(cls, path):
        try:
            doc = json.loads(Path(path).read_text(encoding='utf-8'))
            points = tuple(Point(**point) for point in doc.pop('points'))
            clock = doc.pop('clocks', {})
            sclk = SpiClocks(**clock.pop('sclk', {}))
            return cls(points, ClockPlan(**clock, sclk=sclk), **doc)
        except (AttributeError, KeyError, TypeError) as error:
            raise ValueError(f'invalid measurement plan: {error}') from error

    @property
    def optimizations(self):
        return tuple(name for name in OPTIMIZATIONS if getattr(self, name))

    def dacs(self, point):
        nominal = {} if self.nominal_bias_lsb is None else {BIAS: self.nominal_bias_lsb}
        return {**nominal, **point.dac}

    @property
    def capabilities(self):
        requested = {'sequence'}
        requested.update(self.code_requests)
        requested.update(f'fast:{name}' for name in self.optimizations)
        if self.clocks != REFERENCE_CLOCKS:
            requested.add(f'clock:{self.clocks.digest}')
        if self.kipix_latch:
            requested.add('kipix:latch')
        return frozenset(requested)

    @property
    def code_requests(self):
        requests = {}
        for point in self.points:
            for name, value in self.dacs(point).items():
                requests.setdefault(f'dac:{name}', set()).add(value)
            for _, _, name, value in point.num:
                requests.setdefault(f'num:{name}', set()).add(value)
        return {key: sorted(values) for key, values in requests.items()}

    def trial_capability(self, snapshot, kipix):
        if self.clocks != REFERENCE_CLOCKS or self.mode != 'DIRECT_COMPAT' or self.kipix_latch:
            raise SafetyError('standard trials use reference clocks, COMPAT and already active KIPIX')
        caps = self.capabilities - {'sequence'}
        if not caps and len(self.points) > 1:
            return 'sequence'
        if len(caps) != 1 or len(self.points) != 1:
            raise SafetyError('a field trial must verify a single DAC or NUM field at one point')
        point = self.points[0]
        if len(point.num) > 1:
            raise SafetyError('a first-use NUM trial changes one pixel')
        if point.matrix(snapshot) == snapshot and kipix_target(kipix, self.dacs(point)) == kipix:
            raise SafetyError('trial would send no change to the requested field')
        return next(iter(caps))


def kipix_target(baseline, changes, *, allow_intermediate=False):
    if len(baseline) != 60:
        raise ValueError('expected complete 60-byte KIPIX baseline')
    data = bytearray(baseline)
    for name, value in changes.items():
        value = _dac_code(name, value, allow_intermediate=allow_intermediate)
        offset = KIPIX_DACS[name] - 0x8000
        high = baseline[offset + 1]
        if name == BIAS and high & 0x0F != 3:
            raise SafetyError('bias write requires already confirmed TR=3 and preserves it')
        data[offset:offset+2] = dac_bytes(value, high)
    return bytes(data)


def only_num_delta(original, current):
    allowed = sum(((1 << MIFI_FIELDS[name][1]) - 1) << MIFI_FIELDS[name][0] for name in NUM_FIELDS)
    return current.preserves_other_half(original) and all(
        not (old ^ new) & ~allowed for old, new in zip(original.words, current.words))


@dataclass(frozen=True)
class RunOptions:
    """Clock/FAST options for a driver whose points are determined at runtime."""
    clocks: ClockPlan = REFERENCE_CLOCKS
    mode: str = 'DIRECT_COMPAT'
    skip_reload: bool = False
    omit_500ms: bool = False
    omit_50ms: bool = False
    hold_fclk: bool = False
    group_i2c: bool = False
    kipix_latch: bool = False

    def __post_init__(self):
        if not isinstance(self.clocks, ClockPlan) or self.mode not in ('DIRECT_COMPAT', 'DIRECT_FAST'):
            raise ValueError('invalid sequential mode or clock plan')
        if any(type(getattr(self, name)) is not bool for name in (*OPTIMIZATIONS, 'kipix_latch')):
            raise ValueError('optimization flags must be booleans')
        if self.optimizations and self.mode != 'DIRECT_FAST':
            raise ValueError('select DIRECT_FAST to turn on any FAST optimization')

    @property
    def optimizations(self):
        return tuple(name for name in OPTIMIZATIONS if getattr(self, name))

    @property
    def capabilities(self):
        values = {'sequence', *(f'fast:{name}' for name in self.optimizations)}
        if self.clocks != REFERENCE_CLOCKS:
            values.add(f'clock:{self.clocks.digest}')
        if self.kipix_latch:
            values.add('kipix:latch')
        return values

    @classmethod
    def load(cls, path):
        try:
            doc = json.loads(Path(path).read_text(encoding='utf-8'))
            clock = doc.pop('clocks', {})
            sclk = SpiClocks(**clock.pop('sclk', {}))
            return cls(clocks=ClockPlan(**clock, sclk=sclk), **doc)
        except (AttributeError, TypeError) as error:
            raise ValueError(f'invalid adaptive transport options: {error}') from error
