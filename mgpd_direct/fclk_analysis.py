"""Offline-only decoding and grouping analysis for the original v2.05 FCLK banks."""
from fractions import Fraction

from .protocol import FCLK_BANKS


def contiguous_runs(sequence):
    runs = []
    for address, value in zip(sequence[::2], sequence[1::2]):
        if not runs or address != runs[-1][0] + len(runs[-1][1]):
            runs.append((address, bytearray()))
        runs[-1][1].append(value)
    return tuple((start, bytes(values)) for start, values in runs)


def divider(registers, first):
    b = [registers[i] for i in range(first, first+8)]
    p1 = ((b[2] & 3) << 16) | (b[3] << 8) | b[4]
    p2 = ((b[5] & 15) << 16) | (b[6] << 8) | b[7]
    p3 = ((b[5] & 240) << 12) | (b[0] << 8) | b[1]
    return (p1, p2, p3), Fraction((p1 + 512) * p3 + p2, 128 * p3)


def analyze_bank(frequency):
    sequence = FCLK_BANKS[frequency]
    registers = dict(zip(sequence[::2], sequence[1::2]))
    pll_registers, pll_ratio = divider(registers, 26)
    ms_registers, ms_ratio = divider(registers, 42)
    r_div = 1 << ((registers[44] >> 4) & 7)
    if registers[44] & 0x0c:
        raise ValueError('special divide-by-four mode outside these banks')
    groups = contiguous_runs(sequence)
    original_count, grouped_count = len(sequence)//2, len(groups)
    return dict(nominal_mhz=frequency, origin='STATIC_CALCULATION',
                pll_parameters=pll_registers, pll_ratio=str(pll_ratio),
                multisynth_parameters=ms_registers, multisynth_ratio=str(ms_ratio), r_div=r_div,
                clk0_control=f'{registers[16]:02X}', crystal_load=f'{registers[183]:02X}',
                implied_reference_mhz=float(frequency * r_div * ms_ratio / pll_ratio),
                calculated_mhz_at_25mhz=float(25 * pll_ratio / (ms_ratio*r_div)),
                calculated_mhz_at_27mhz=float(27 * pll_ratio / (ms_ratio*r_div)),
                original_transactions=original_count, hypothetical_transactions=grouped_count,
                original_scl_edges=original_count*3*9,
                hypothetical_scl_edges=(original_count+grouped_count*2)*9,
                hypothetical_groups=[f'{reg:02x} {values.hex(" ")}' for reg,values in groups],
                live_grouping_enabled=False)
