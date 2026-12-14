"""Duration scenarios for scientific campaigns with separate LEGACY and DIRECT costs."""

import argparse
from dataclasses import replace
import json

from mgpd_direct.duration_model import Workload
from mgpd_direct.protocol import SpiClocks

from .time_model import PLANS, V04_SIGNALS, estimate_v04


SIGNAL_FRAMES_V05 = 911


def estimate(mode, *, injection="all", reused=0, signal_maps=None, exposure_ms=10.,
             legacy_group_ms=1100., direct_tcp_ms=.3, direct_fast_tcp_ms=.9,
             fast_cfg_fraction=.3, fast_banks_per_frame=.5, gui_fraction=0.,
             analysis_s=0., profiling_samples=100, **scan_options):
    values = (legacy_group_ms, direct_tcp_ms, direct_fast_tcp_ms, exposure_ms, gui_fraction, analysis_s)
    if any(v < 0 for v in values) or legacy_group_ms < 10:
        raise ValueError("Введены неверные времена модели")
    if mode == "profiling":
        if not 1 <= profiling_samples <= 10000:
            raise ValueError("Неверное число кадров profiling")
        frames, commits, settle_s = 9*profiling_samples, 0, 0.
    else:
        tiles = V04_SIGNALS[injection][2]
        plan = estimate_v04(mode,injection=injection,reused=reused,signal_maps=signal_maps,
                            signal_frames_per_map=SIGNAL_FRAMES_V05*tiles,**scan_options)
        frames, commits, settle_s = plan["frames"],plan["px_commits"],plan["terms"]["settle_s"]
    legacy = frames*(legacy_group_ms+exposure_ms-10)/1000 + settle_s
    fixed = dict(gui_s=0., analysis_s=analysis_s)
    results = {
        "LEGACY": dict(origin="historical_group_mean_extrapolated",
                       group_ms=legacy_group_ms, acquisition_s=legacy,
                       **dict(fixed,gui_s=legacy*gui_fraction),
                       total_hours=(legacy*(1+gui_fraction)+analysis_s)/3600),
    }
    options = Workload(
        frames=max(1,frames), cfg_commits_per_frame=commits/max(1,frames),
        exposure_ms=exposure_ms, kipix_reads=3.3, kipix_writes=2.,
        icr_reads=33.3, tcp_increment_ms=direct_tcp_ms, fsm_poll_sleep_ms=12.,
        scientific_settle_ms=settle_s*1000/max(1,frames), journal_calls=450.,
        journal_ms_per_call=.004, raw_write_ms=1., sqlite_ms=2.,
    )
    fast = replace(options, full_cfg_fraction=fast_cfg_fraction, fclk_banks_per_frame=fast_banks_per_frame,
                   delay_500_fraction=0., delay_50_fraction=0., i2c_commands_per_bank=9,
                   i2c_cycles_per_bank=432, tcp_increment_ms=direct_fast_tcp_ms)
    for name,workload,sclk in (("DIRECT_COMPAT",options,SpiClocks()),
                               ("DIRECT_FAST",fast,SpiClocks(5,5,5))):
        result = workload.estimate(sclk)
        acq = result["ms_per_frame"]*frames/1000
        result.update(frames=frames, acquisition_s=acq, gui_s=acq*gui_fraction,
                      analysis_s=analysis_s, total_hours=(acq*(1+gui_fraction)+analysis_s)/3600)
        results[name] = result
    return dict(mode=mode, frames=frames, injection=injection,reused=reused,backend=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode",choices=(*PLANS,"profiling"))
    parser.add_argument("--parameters",help="JSON с допущениями модели")
    args = parser.parse_args()
    parameters = {}
    if args.parameters:
        with open(args.parameters,encoding="utf-8") as file:
            parameters = json.load(file)
    modes = (args.mode,) if args.mode else (*PLANS,"profiling")
    print(json.dumps({mode:estimate(mode,**parameters) for mode in modes},indent=2))


if __name__ == "__main__":
    main()
