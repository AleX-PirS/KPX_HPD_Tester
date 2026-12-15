"""The v2.05 full configuration path, with state checks at each wire write."""
from .engine import MeasurementEngine, Mode
from .matrix import WIN205_CFG_TRAILER, pack_config
from .protocol import Opcode, SafetyError
from .registers import (Action, DCR, EMPTY_ALL, ICR, MATRIX_DUMMY, OMR, STAND_OMR, State)

# Reproduce the observed stock OR only from verified state/flag bits.
ICR_OBSERVED = 0x0FFF0200


def stock_icr_word(status, action=None, *, retained_config_enable=False):
    readable = ICR_OBSERVED | (int(Action.CONFIG_ENABLE) if retained_config_enable else 0)
    if status.word & ~readable:
        raise SafetyError(f'unexpected live/reserved ICR bits: {status.word:#010x}')
    return status.word | int(action or 0)


class StockCompatEngine(MeasurementEngine):
    def __init__(self, link, clock, journal, raw_directory, *, snapshot, dcr,
                 reset_preserves_init, config_enable_before_cfg, config_enable_after_cfg, assert_idle_pins):
        if not link.write_permitted or link.snapshot != snapshot or snapshot.synthetic:
            raise SafetyError('physical compat needs an accepted nonsynthetic profile')
        if not link.matrix_transfer_available:
            raise SafetyError('Прямая запись CFG заблокирована: безопасный обмен с Багет v2.00 не подтвержден')
        self.mode = Mode.DIRECT_COMPAT
        self.snapshot = snapshot
        self.dcr = dcr
        self.reset_preserves_init = reset_preserves_init
        self.config_enable_before_cfg = config_enable_before_cfg
        self.config_enable_after_cfg = config_enable_after_cfg
        self._assert_idle_pins = assert_idle_pins
        self._initialize(link, clock, journal, raw_directory, origin='BAGET_DIRECT')

    def _stock_write(self, status, action=None):
        value = stock_icr_word(status, action, retained_config_enable=action == Action.CONFIG_APPLY)
        self._record('stock_icr_write', observed=f'{status.word:08X}', transmitted=f'{value:08X}',
                     action=action.name if action is not None else 'repeat_observed_after_reset')
        self.transport.spi_write(Opcode.WRITE_ARRAY, ICR.address, value.to_bytes(4, 'little'))

    def _strobe(self, action):
        status = self._read_status()
        if not status.permits(action):
            raise SafetyError(f'{action.name} refused at ICR={status.word:#010x}')
        self._stock_write(status, action)
        if action == Action.READOUT_ENABLE:
            self._wait(State.RDOUT_RUN, lambda s: s.buffers & 0x15 == 0, 'readout_gate', consecutive=1)

    def _matches_config_gate(self, status, expected_enable, flag_values):
        stock_icr_word(status, retained_config_enable=True)
        return (status.buffers in flag_values
                and (expected_enable is None or bool(status.word & int(Action.CONFIG_ENABLE)) == expected_enable))

    def _approved_matrix(self):
        if self.staged != self.snapshot:
            raise SafetyError('acceptance permits reloading the accepted active map only')

    def _configure(self, *, force=False, dcr_target=None):
        self._approved_matrix()
        if self.transport.spi_read(Opcode.READ_ARRAY, DCR.address, DCR.size) != self.dcr:
            raise SafetyError('DCR no longer matches approved stock bytes')
        if not self._matches_omr(self.transport.read_register(OMR)):
            raise SafetyError('OMR no longer matches the accepted profile')
        initial = self._wait(State.SHUTTER_WAIT, lambda s: s.shutter_wait_empty, 'before_stock_reset')
        self._stock_write(initial, Action.FSM_RESET)
        reset = self._wait(State.CONFIG_WAIT,
            lambda s: self.reset_preserves_init is None or
                      bool(s.word & int(Action.INIT_FINISH)) == self.reset_preserves_init,
            'stock_reset_verified_before_dcr')
        observed_init = bool(reset.word & Action.INIT_FINISH)
        stock_icr_word(reset)
        target = self.dcr if dcr_target is None else dcr_target
        self._record('stock_dcr_write_same_value' if dcr_target is None else 'manual_dcr_write', dcr=target.hex())
        self.transport.spi_write(Opcode.WRITE_ARRAY, DCR.address, target)
        if self.transport.spi_read(Opcode.READ_ARRAY, DCR.address, DCR.size) != target:
            raise SafetyError('DCR readback differs after the stock write')
        after_reset = self._wait(State.CONFIG_WAIT, lambda s: True, 'after_stock_reset')
        if bool(after_reset.word & int(Action.INIT_FINISH)) != observed_init:
            raise SafetyError('ICR[9] after reset differs from accepted stock trace')
        # v2.05 always writes the read word here. If bit 9 was set it is
        # still present in the written word. The outcome is state-dependent.
        self._stock_write(after_reset)
        cleared = self._wait(State.CONFIG_WAIT, lambda s: not s.word & int(Action.INIT_FINISH),
                             'after_stock_init_finish_clear')
        self._stock_write(cleared, Action.BUFFER_INIT)
        gate = self._wait(State.CONFIG_WAIT, lambda s: s.buffers == EMPTY_ALL, 'before_stock_config_enable')
        self._stock_write(gate, Action.CONFIG_ENABLE)
        enabled = self._wait(State.CONFIG_WAIT,
                   lambda s: self._matches_config_gate(s, self.config_enable_before_cfg, (EMPTY_ALL,)),
                   'stock_config_enable_before_payload')
        self._record('observed_config_enable', icr=f'{enabled.word:08X}')
        self._record('stock_cfg_write', logical_bytes=4096, wire_payload_bytes=4100,
                     sha256_words_le=self.staged.digest, trailer_hex=WIN205_CFG_TRAILER.hex())
        self.transport.spi_write(Opcode.WRITE_MATRIX_CFG, MATRIX_DUMMY,
                                 pack_config(self.staged.words) + WIN205_CFG_TRAILER)
        filled = self._wait(State.CONFIG_WAIT,
            lambda s: s.config_payload_pending and
                      self._matches_config_gate(s, self.config_enable_after_cfg, (0x15, 0x95)),
            'stock_config_buffer_filled')
        self._stock_write(filled, Action.CONFIG_APPLY)
        self._wait(State.MATRIX_CLR_FINISH, lambda s: s.buffers == EMPTY_ALL,
                   'after_stock_config_apply')
        self.transport.spi_write(Opcode.WRITE_ARRAY, OMR.address, STAND_OMR.to_bytes(6, 'little'))
        if not self._matches_omr(self.transport.read_register(OMR)):
            raise SafetyError('OMR readback differs after the stock write')
        cleared = self._read_status()
        if cleared.state != State.MATRIX_CLR_FINISH or cleared.buffers != EMPTY_ALL:
            raise SafetyError('ICR changed before completing initialization')
        self._stock_write(cleared, Action.INIT_FINISH)
        self._wait(State.SHUTTER_WAIT, lambda s: s.idle_ready, 'after_stock_init_finish_set')
        if dcr_target is not None and self.transport.spi_read(Opcode.READ_ARRAY, DCR.address, DCR.size) != target:
            raise SafetyError('DCR changed after activation of the confirmed CFG')
        self.installed_digest = self.staged.digest
        return True

    def _before_frame_publish(self):
        self._assert_idle_pins(self.transport.pins())
