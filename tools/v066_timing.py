"""Separate hardware observations from projected acquisition workloads."""

import argparse
import json
from pathlib import Path
from statistics import mean

from calibration_campaign.duration_v06 import PLANS, estimate as campaign
from kpx_v063.fixed_comparison import COUNTS, estimate as comparison


def build(trials):
    modes=(*PLANS,"profiling")
    legacy={}
    for mode in modes:
        result=campaign(mode)
        legacy[mode]=result["backend"]["LEGACY"]|dict(planned_exposures=result["frames"],
                         origin="historical_legacy_projection")
    return dict(observed=dict(source="two_v065_hardware_archives_distinct_cfg_and_kipix",
                              frames=len(trials),frame_ms=[d["frame_ms"] for d in trials],
                              avg_frame_ms=mean(d["frame_ms"] for d in trials),
                              fifo_transactions_ms=[d["fifo_ms"] for d in trials],
                              fifo_transaction_sums_ms=[sum(d["fifo_ms"]) for d in trials],
                              fifo_span_ms=[d["fifo_span_ms"] for d in trials]),
                legacy_science=legacy,full_direct_compat=None,full_direct_fast=None,
                scientific_speedup=None,
                first_frame_scope="fixed_cfg_background_without_counter_rearm",
                fixed_cfg_comparison={p:comparison(p) for p in COUNTS},
                rearm_duration="unmeasured_on_hardware",
                planning_note="Legacy science durations use the existing 1100 ms per group extrapolation; "
                              "physical rates for altered CFG, CTRL and scientific campaigns require new observations.")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials",type=Path)
    args=parser.parse_args()
    print(json.dumps(build(json.loads(args.trials.read_text(encoding="utf-8"))),indent=2))
