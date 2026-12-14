"""Parametric bank, SPI, control and host budget. Values are scenarios."""
from dataclasses import asdict, dataclass
import math

from .protocol import SpiClocks


@dataclass(frozen=True)
class Workload:
    frames: int = 1
    full_cfg_fraction: float = 1.
    cfg_commits_per_frame: float = 0.
    fclk_banks_per_frame: float = 2.
    i2c_commands_per_bank: int = 30
    i2c_cycles_per_bank: int = 810
    i2c_khz: float = 100.
    delay_500_fraction: float = 1.
    delay_50_fraction: float = 1.
    exposure_ms: float = 10.
    kipix_reads: float = 2.
    kipix_writes: float = 0.
    gpio_reads: float = 1.
    dcr_reads: float = 2.
    omr_reads: float = 3.
    icr_reads: float = 24.
    icr_writes: float = 7.
    dcr_writes: float = 1.
    omr_writes: float = 1.
    ctrl_and_shutter_commands: float = 3.
    tcp_increment_ms: float = 0.
    fsm_poll_sleep_ms: float = 0.
    scientific_settle_ms: float = 0.
    socket_bytes_per_ms: float | None = None
    journal_ms_per_call: float = 0.
    journal_calls: float = 0.
    raw_write_ms: float = 0.
    sqlite_ms: float = 0.
    setup_ms: float = 0.

    def estimate(self, sclk=SpiClocks()):
        doc = asdict(self)
        optional = doc.pop('socket_bytes_per_ms')
        if any(isinstance(v, bool) or not math.isfinite(v) or v < 0 for v in doc.values()):
            raise ValueError('workload values must be finite and nonnegative')
        if (type(self.frames) is not int or self.frames < 1 or self.i2c_khz <= 0
                or self.i2c_commands_per_bank < 1 or self.i2c_cycles_per_bank < 1
                or any(v > 1 for v in (self.full_cfg_fraction, self.delay_500_fraction, self.delay_50_fraction))
                or (optional is not None and (isinstance(optional,bool) or not math.isfinite(optional) or optional <= 0))):
            raise ValueError('invalid phase fraction, time base or throughput')
        cfg = self.full_cfg_fraction + self.cfg_commits_per_frame
        registers = {'kipix_read': (self.kipix_reads,63), 'kipix_write': (self.kipix_writes,4),
                     'dcr_read': (self.dcr_reads,17), 'dcr_write': (self.dcr_writes,17),
                     'omr_read': (self.omr_reads,9), 'omr_write': (self.omr_writes,9),
                     'icr_read': (self.icr_reads,7), 'icr_write': (self.icr_writes,7)}
        i2c_calls = self.fclk_banks_per_frame * self.i2c_commands_per_bank
        reg_calls = sum(n for n, _ in registers.values())
        exchanges = reg_calls + cfg + 3 + self.gpio_reads + self.ctrl_and_shutter_commands + i2c_calls
        reg_bus = {key: n*octets*0.008/sclk.registers for key,(n,octets) in registers.items()}
        # Approximate application-level ASCII echo and binary transfer sizes.
        application_bytes = (sum(n*(octets-3) for n,octets in registers.values()) + 4100*cfg + 3*2048
                             + self.fclk_banks_per_frame*(30+self.i2c_commands_per_bank)
                             + 90*exchanges)
        ms = {**reg_bus, 'matrix_cfg': cfg*4103*.008/sclk.config,
              'counter_fifo': 3*2051*.008/sclk.fifo,
              'i2c_bus': self.fclk_banks_per_frame*self.i2c_cycles_per_bank/self.i2c_khz,
              'exposure': self.exposure_ms, 'delay_500': 500*self.delay_500_fraction,
              'delay_50': 50*self.delay_50_fraction, 'fsm_poll_sleep': self.fsm_poll_sleep_ms,
              'scientific_settle': self.scientific_settle_ms,
              'tcp_increment': exchanges*self.tcp_increment_ms,
              'tcp_serialization': 0. if optional is None else application_bytes/optional,
              'wire_and_event_journals': self.journal_calls*self.journal_ms_per_call,
              'raw_frame_save': self.raw_write_ms, 'sqlite': self.sqlite_ms}
        per_frame = sum(ms.values())
        return {'origin': 'CALCULATED_SCENARIO', 'frames': self.frames, 'sclk_mhz': asdict(sclk),
                'exchanges_per_frame': exchanges, 'application_bytes_per_frame_approx': application_bytes,
                'ms_per_frame_by_operation': ms, 'ms_per_frame': per_frame,
                'campaign_hours': (per_frame*self.frames+self.setup_ms)/3600000}
