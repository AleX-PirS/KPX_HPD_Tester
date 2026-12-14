"""PMUX2 v8 Figures 2/3 and Win v2.05 at 0x403ED0 / 0x403DD0."""
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
import json
from numbers import Integral

SIDE = 32
PIXELS = SIDE * SIDE
OWNED_COLUMN = 16
CFG_BYTES = 4096
COUNTER_BYTES = 2048
WIN205_CFG_TRAILER = bytes.fromhex('0d900d90')


class Counter(Enum):
    LOW = 0x55
    MID = 0x56
    HIGH = 0x57


COUNTERS = (Counter.LOW, Counter.MID, Counter.HIGH)
WINDOWS = {'CD': Counter.LOW, 'BC': Counter.MID, 'AB': Counter.HIGH}
MIFI_FIELDS = {
    'GAIN': (0, 5), 'SHT': (5, 3), 'MASK': (8, 1), 'SH_EN': (9, 1),
    'TST_EN': (10, 1), 'BUF_NEN': (11, 1), 'CMPD_TR': (12, 5),
    'CMPC_TR': (17, 5), 'CMPB_TR': (22, 5), 'CMPA_TR': (27, 5),
}
NIISI_FIELDS = {
    'MASK': (0, 1), 'TEST': (1, 1), 'TCONST': (2, 2), 'TDL': (4, 4),
    'TDM': (8, 4), 'TDMP': (12, 4), 'TDH': (16, 4), 'IDELSEL': (20, 1),
    'RESERVED': (21, 11),
}


def uint(value, bits, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or not 0 <= value < 1 << bits:
        raise ValueError(f'{name} must be an unsigned {bits}-bit integer')
    return int(value)


def index(row, column):
    return SIDE * uint(row, 5, 'row') + uint(column, 5, 'column')


def pixel_fields(word, column):
    table = MIFI_FIELDS if uint(column, 5, 'column') >= OWNED_COLUMN else NIISI_FIELDS
    word = uint(word, 32, 'configuration word')
    return {name: (word >> shift) & ((1 << width) - 1) for name, (shift, width) in table.items()}


def update_mifi(word, **fields):
    word = uint(word, 32, 'configuration word')
    for name, value in fields.items():
        shift, width = MIFI_FIELDS[name]
        mask = ((1 << width) - 1) << shift
        word = (word & ~mask) | (uint(value, width, name) << shift)
    return word


def _matrix_words(words, width):
    words = tuple(words)
    if len(words) != PIXELS:
        raise ValueError('a full 32 by 32 matrix is required')
    return tuple(uint(word, width, 'matrix element') for word in words)


def _pack_planes(words, width, groups):
    words = _matrix_words(words, width)
    result = bytearray()
    for row_start in range(0, PIXELS, SIDE):
        for bit in reversed(range(width)):
            for group in groups:
                start = row_start + group * 8
                result.append(sum(((words[start + pin] >> bit) & 1) << pin for pin in range(8)))
    return bytes(result)


def _unpack_planes(payload, width, groups):
    if len(payload) != width * PIXELS // 8:
        raise ValueError('invalid bit-plane buffer length')
    words = [0] * PIXELS
    cursor = iter(payload)
    for row_start in range(0, PIXELS, SIDE):
        for bit in reversed(range(width)):
            for group in groups:
                octet = next(cursor)
                start = row_start + group * 8
                for pin in range(8):
                    words[start + pin] |= ((octet >> pin) & 1) << bit
    return tuple(words)


def pack_config(words):
    return _pack_planes(words, 32, range(4))


def unpack_config(payload):
    return _unpack_planes(payload, 32, range(4))


def pack_counter(words):
    return _pack_planes(words, 16, range(3, -1, -1))


def unpack_counter(payload):
    return _unpack_planes(payload, 16, range(3, -1, -1))


@dataclass(frozen=True)
class MatrixSnapshot:
    words: tuple[int, ...]
    source: str
    synthetic: bool

    def __post_init__(self):
        object.__setattr__(self, 'words', _matrix_words(self.words, 32))
        if not isinstance(self.source, str) or not self.source.strip() or type(self.synthetic) is not bool:
            raise ValueError('snapshot origin and synthetic flag are required')

    @property
    def digest(self):
        return sha256(b''.join(word.to_bytes(4, 'little') for word in self.words)).hexdigest()

    def update_owned(self, updates):
        words = list(self.words)
        for (row, column), word in updates.items():
            position = index(row, column)
            if column < OWNED_COLUMN:
                raise ValueError('columns 0-15 are outside MIFI ownership')
            words[position] = uint(word, 32, 'configuration word')
        return MatrixSnapshot(tuple(words), self.source, self.synthetic)

    def preserves_other_half(self, reference):
        return all(self.words[r:r+OWNED_COLUMN] == reference.words[r:r+OWNED_COLUMN]
                   for r in range(0, PIXELS, SIDE))

    @classmethod
    def from_json(cls, path):
        doc = json.loads(Path(path).read_text(encoding='utf-8'))
        if doc['chip_id'] != 'C0FFEE02' or doc['order'] != 'row-major-row0-bottom-col0-left':
            raise ValueError('wrong snapshot chip or coordinate system')
        snapshot = cls(tuple(doc['words']), doc['source'], doc['synthetic'])
        if snapshot.digest != doc['sha256_words_le']:
            raise ValueError('snapshot SHA-256 mismatch')
        return snapshot

    def document(self):
        return {'chip_id': 'C0FFEE02', 'order': 'row-major-row0-bottom-col0-left',
                'words': self.words, 'source': self.source, 'synthetic': self.synthetic,
                'sha256_words_le': self.digest}


@lru_cache(maxsize=1)
def lfsr_sequence():
    raw = 0xffff
    result = []
    for _ in range(0xffff):
        result.append(raw)
        feedback = ((raw >> 15) ^ (raw >> 14) ^ (raw >> 12) ^ (raw >> 3)) & 1
        raw = ((raw << 1) & 0xffff) | feedback
    if raw != 0xffff or len(set(result)) != 0xffff or 0 in result:
        raise RuntimeError('invalid 16-bit LFSR sequence')
    return tuple(result)


@lru_cache(maxsize=1)
def _lfsr_decode_table():
    return {word: count for count, word in enumerate(lfsr_sequence())}


def decode_lfsr(raw):
    """Return (count or None, saturated) for the frozen v05 left convention."""
    count = _lfsr_decode_table().get(uint(raw, 16, 'counter word'))
    return count, count == 65534
