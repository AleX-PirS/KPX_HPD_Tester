"""PMUX2 v8 register description and write policy used by r01."""
from dataclasses import dataclass
from enum import Enum, IntEnum
from .matrix import uint

CHIP_ID_VALUE = 0xC0FFEE02
STAND_OMR = 0x000800000040
MATRIX_DUMMY = 0x1234
KIPIX_ENABLE = 0x803C


class Access(Enum):
    RO = 'RO'
    RW = 'RW'
    RWAC = 'RWAC'
    RW1C = 'RW1C'
    UNKNOWN = '?'


@dataclass(frozen=True)
class Register:
    address: int
    size: int
    access: Access


ICR = Register(0x0000, 4, Access.RWAC)
OMR = Register(0x0020, 6, Access.RW)
RSV_PIX = Register(0x0100, 32, Access.RW)
DCR = Register(0x1000, 14, Access.RW)
KIPIX = Register(0x8000, 60, Access.RW)
CHIP_ID = Register(0xFACC, 4, Access.RO)
LATCH = Register(KIPIX_ENABLE, 1, Access.UNKNOWN)
TEST_CONF = Register(0x8038, 4, Access.RW)
REGISTERS = (ICR, OMR, RSV_PIX, DCR, KIPIX, CHIP_ID, LATCH)


@dataclass(frozen=True)
class Field:
    bit: int
    width: int
    access: Access

    @property
    def mask(self):
        return ((1 << self.width) - 1) << self.bit

    def decode(self, word):
        return (word & self.mask) >> self.bit

    def apply(self, word, value):
        if self.access is not Access.RW:
            raise ValueError('masked updates are reserved for ordinary RW fields')
        return (word & ~self.mask) | (uint(value, self.width, 'register field') << self.bit)


ICR_FIELDS = {
    'io_FSM_reset': Field(0, 1, Access.RWAC), 'buffer_init': Field(8, 1, Access.RWAC),
    'init_finish': Field(9, 1, Access.RW1C), 'matrix_clr': Field(10, 1, Access.RWAC),
    'buffer_status': Field(16, 8, Access.RO), 'fsm': Field(24, 4, Access.RO),
    'config_en': Field(28, 1, Access.RWAC), 'config_run': Field(29, 1, Access.RWAC),
    'readout_en': Field(30, 1, Access.RWAC), 'serial_rdout_en': Field(31, 1, Access.RWAC),
}
OMR_FIELDS = {
    'm0': Field(0, 1, Access.RO), 'm1': Field(1, 1, Access.RO),
    'polarity_pin': Field(4, 1, Access.RO), 'mode_read': Field(5, 3, Access.RW),
    'window_discrimination': Field(9, 1, Access.RW), 'counter_mode': Field(10, 1, Access.RW),
    'crw': Field(11, 1, Access.RW), 'c_sel': Field(12, 1, Access.RW),
    'c_sel_ctrl': Field(13, 1, Access.RW), 'tt_code': Field(14, 2, Access.RW),
    'tv_code': Field(16, 2, Access.RW), 'shutd': Field(18, 1, Access.RW),
    'pol_ctrl': Field(19, 1, Access.RW), 'puf': Field(20, 1, Access.RW),
    'pol_sw': Field(24, 1, Access.RW), 'gain_mode': Field(35, 2, Access.RW),
}
DCR_FIELDS = {
    'SH': (0x1000, 6), 'FK': (0x1001, 6), 'PC': (0x1002, 6), 'DL': (0x1003, 6),
    'TC': (0x1004, 8), 'TS': (0x1005, 8), 'd3_CO': (0x1006, 16),
    'd2_CO': (0x1008, 16), 'd1_CO': (0x100A, 16), 'd0_CO': (0x100C, 16),
}
DL_OFFSET = DCR_FIELDS['DL'][0] - DCR.address
DL_MASK = (1 << DCR_FIELDS['DL'][1]) - 1


def dcr_with_dl(dcr, value):
    if len(dcr) != DCR.size or type(value) is not int or not 0 <= value <= DL_MASK:
        raise ValueError('invalid DAC_code_DL or DCR image')
    return dcr[:DL_OFFSET] + bytes(((dcr[DL_OFFSET] & ~DL_MASK) | value,)) + dcr[DL_OFFSET+1:]


def stand_omr_matches(omr, pol=0):
    return type(pol) is int and pol in (0, 1) and omr == (STAND_OMR | (pol << 4))
_DAC_NAMES = (
    'CSA_RES_FB', 'CSA_VB1', 'CSA_VC1', 'CSA_VC2', 'CSA_VB2', 'CSA_VREF',
    'SH_VB3', 'SH_VC3', 'SH_VB4', 'SH_VC4', 'CMP_BIAS_LSB', 'CMP_VB5',
    'CMP_VC5', 'CMP_A', 'CMP_B', 'CMP_C', 'CMP_D', 'BUF_HB', 'BUF_LB',
    'BUF50_TST', 'BUF50_MUX', 'PFB', 'TST_REF1', 'TST_REF2',
)
KIPIX_DACS = {f'DAC_{name}': 0x8000 + 2*i for i, name in enumerate(_DAC_NAMES)}
KIPIX_AUX = {'TST_REF1_MUX': (0x8030, 5, 1), 'TST_REF2_MUX': (0x8030, 4, 1),
             'BGR_V_MUX': (0x8030, 1, 1), 'BGR_I_MUX': (0x8030, 0, 1),
             'BGR_V_TR': (0x8031, 0, 8), 'BGR_I_TR': (0x8032, 0, 8),
             'TEST_MUX': (0x8033, 0, 40), 'TEST_CONF': (0x8038, 0, 32)}
TUNABLE_DACS = frozenset('DAC_' + name for name in (
    'CMP_VB5', 'CMP_BIAS_LSB', 'CMP_A', 'CMP_B', 'CMP_C', 'CMP_D', 'TST_REF1', 'TST_REF2',
))
TUNABLE_ADDRESSES = frozenset(KIPIX_DACS[name] + offset
                              for name in TUNABLE_DACS for offset in (0, 1))


class State(IntEnum):
    POWER_ON = 0
    SHUTTER_WAIT = 1
    SHUTTER_RUN = 2
    SHUTTER_FINISH = 3
    RDOUT_WAIT = 4
    RDOUT_RUN = 5
    MATRIX_RD_EMPTY = 6
    CONFIG_WAIT = 7
    CONFIG_RUN = 8
    CONFIG_FINISH = 9
    MATRIX_CLEAR = 10
    MATRIX_CLR_FINISH = 11
    DEBUG_MODE = 12


class Action(IntEnum):
    FSM_RESET = 1
    BUFFER_INIT = 1 << 8
    INIT_FINISH = 1 << 9
    MATRIX_CLEAR = 1 << 10
    CONFIG_ENABLE = 1 << 28
    CONFIG_APPLY = 1 << 29
    READOUT_ENABLE = 1 << 30

    def word(self):
        return int(self).to_bytes(4, 'little')


EMPTY_DATA = 0x15
EMPTY_ALL = 0x55
CONFIG_EMPTY = 0x40
CONFIG_FULL = 0x80


@dataclass(frozen=True)
class Status:
    word: int

    def __post_init__(self):
        uint(self.word, 32, 'ICR')
        State(ICR_FIELDS['fsm'].decode(self.word))

    @property
    def state(self):
        return State(ICR_FIELDS['fsm'].decode(self.word))

    @property
    def buffers(self):
        return ICR_FIELDS['buffer_status'].decode(self.word)

    @property
    def init_complete(self):
        return bool(self.word & Action.INIT_FINISH)

    @property
    def shutter_wait_empty(self):
        return self.state is State.SHUTTER_WAIT and self.buffers == EMPTY_ALL

    @property
    def idle_ready(self):
        """Post-initialization readiness immediately before an exposure."""
        return self.shutter_wait_empty and self.init_complete

    @property
    def config_payload_pending(self):
        return self.state is State.CONFIG_WAIT and self.buffers in (EMPTY_DATA, EMPTY_DATA | CONFIG_FULL)

    @property
    def readout_pending(self):
        return (self.state is State.RDOUT_WAIT and self.init_complete
                and self.buffers & (EMPTY_DATA | CONFIG_EMPTY | CONFIG_FULL) == CONFIG_EMPTY)

    def describe(self):
        levels = ("nonempty", "empty", "full", "contradictory")
        return dict(icr=f"0x{self.word:08X}", fsm=self.state.name, buffers=f"0x{self.buffers:02X}",
                    fifo={name:levels[(self.buffers >> (2*i)) & 3]
                          for i,name in enumerate(("CD","BC","AB","CFG"))},
                    init_complete=int(self.init_complete))

    def permits(self, action):
        state, flags = self.state, self.buffers
        if action in (Action.FSM_RESET, Action.MATRIX_CLEAR):
            return state is State.SHUTTER_WAIT and flags == EMPTY_ALL
        if action is Action.BUFFER_INIT:
            return state is State.CONFIG_WAIT
        if action is Action.INIT_FINISH:
            return state in (State.SHUTTER_WAIT, State.MATRIX_CLR_FINISH) and flags == EMPTY_ALL
        if action is Action.CONFIG_ENABLE:
            return state in (State.SHUTTER_WAIT, State.CONFIG_WAIT) and flags == EMPTY_ALL
        if action is Action.CONFIG_APPLY:
            return self.config_payload_pending
        if action is Action.READOUT_ENABLE:
            return self.readout_pending
        return False


def dac_fields(low, high):
    return uint(low, 8, 'DAC low') | ((uint(high, 8, 'DAC high') >> 4 & 3) << 8), high & 0x0f


def dac_bytes(code, high, trim=None):
    code = uint(code, 10, 'DAC code')
    high = uint(high, 8, 'DAC high')
    trim = high & 15 if trim is None else uint(trim, 4, 'DAC TR')
    return bytes((code & 255, (high & 0xc0) | ((code >> 8) << 4) | trim))
