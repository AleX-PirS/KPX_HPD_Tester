"""Exact latency distributions and a disjoint accounting of exposure cycles."""

from array import array
from collections import defaultdict
from contextlib import contextmanager
from time import perf_counter

import numpy as np

from calibration_campaign.telemetry import Profiler


class Series:
    def __init__(self):
        self.values = array("d")
        self.sent = self.received = self.errors = self.retries = 0

    def summary(self):
        values = np.asarray(self.values)
        if not len(values):
            return {}
        p50,p95,p99 = np.quantile(values,[.50,.95,.99])
        return dict(n=len(values),sum_s=float(values.sum()),mean_s=float(values.mean()),
                    p50_s=float(p50),p95_s=float(p95),p99_s=float(p99),
                    min_s=float(values.min()),max_s=float(values.max()),
                    errors=self.errors,retries=self.retries,tx_bytes=self.sent,rx_bytes=self.received)


class Timing(Profiler):
    def __init__(self):
        self.operations = defaultdict(Series)
        self.group = "setup"
        self.parts = defaultdict(float)
        self.in_frame = False

    def add(self, name, seconds, *, tx=0, rx=0, error=False, retry=0):
        item = self.operations[(self.group,name)]
        item.values.append(seconds)
        item.sent += tx
        item.received += rx
        item.errors += int(error)
        item.retries += retry
        if self.in_frame:
            key = parent(name)
            if key:
                self.parts[key] += seconds

    def interval(self,name,seconds):
        self.add(name,seconds)

    def command(self, cmd, seconds, sent, response, retry_count):
        token = cmd.split(None,1)[0].decode("ascii")
        if token=="SET_PIXEL_CFG" and b"WRITE_TO_CHIP" in cmd:
            token="WRITE_TO_CHIP"
        if token=="SET_CTRL_PIN" and b" F=" in cmd:
            token="PWM"
        self.add("upo:"+token,seconds,tx=len(cmd) if sent else 0,rx=len(response or b""),
                 error=response is None or b"ERROR" in (response or b"").upper(),retry=retry_count)

    def report(self):
        return [{"phase":group,"operation":name,**series.summary()}
                for (group,name),series in sorted(self.operations.items())]

    def start_frame(self, group):
        self.group=group
        self.parts.clear()
        self.in_frame=True

    def finish_frame(self, seconds):
        self.in_frame=False
        parts=dict(self.parts)
        accounted=sum(parts.values())
        if accounted > seconds+1e-6:
            raise RuntimeError("В измерительном цикле обнаружены пересекающиеся временные интервалы")
        parts["host_other"] = max(0.,seconds-accounted)
        return parts


def parent(name):
    if name.startswith("upo:"):
        if name=="upo:GET_SHOT":
            return "upo_get_shot_opaque"
        return "upo_pixel_reads" if name=="upo:GET_PIXEL" else "upo_other_commands"
    if name.startswith("wire:"):
        if "_FIFO_" in name:
            return "fifo_wire"
        if name.endswith("_CFG"):
            return "cfg_wire"
        if ":I2C_" in name:
            return "i2c_wire"
        return "other_wire"
    if name.startswith("delay:"):
        return "shutter_wait" if name=="delay:shutter" else "fixed_programmed_wait"
    if name=="v05:scientific_settling":
        return "scientific_settling"
    if name in ("save:raw_frame","counter_decode","counter_arrays","direct_decode"):
        return "host_"+name.replace(":","_")
    return None


@contextmanager
def meter(timing, name):
    start=perf_counter()
    try:
        yield
    finally:
        timing.interval(name,perf_counter()-start)
