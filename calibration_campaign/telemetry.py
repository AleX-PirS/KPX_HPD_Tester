"""Bounded summaries of measured command latency and acquisition phases."""

from collections import defaultdict
from pathlib import Path
import random

import numpy as np


def rss_mib():
    proc = Path("/proc/self/status")
    if proc.is_file():
        for line in proc.read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1])/1024
    return None


class Samples:
    def __init__(self):
        self.count = self.errors = self.retries = self.sent = self.responses = 0
        self.total = self.maximum = 0.
        self.sample = []
        self.random = random.Random(12)

    def add(self, seconds, *, limit=4096):
        self.count += 1
        self.total += seconds
        self.maximum = max(self.maximum,seconds)
        if len(self.sample) < limit:
            self.sample.append(seconds)
        else:
            index = self.random.randrange(self.count)
            if index < limit:
                self.sample[index] = seconds

    def report(self):
        p50,p95,p99 = np.percentile(self.sample,[50,95,99])
        return dict(n=self.count, sum_s=self.total, mean_s=self.total/self.count,
                    p50_s=float(p50),p95_s=float(p95),p99_s=float(p99),max_s=self.maximum,
                    errors=self.errors,retries=self.retries,sendall_ok=self.sent,
                    responses=self.responses,n_latency_sample=len(self.sample))


class Profiler:
    def __init__(self):
        self.group = ""
        self.intervals = defaultdict(Samples)
        self.commands = defaultdict(Samples)

    def interval(self, name, seconds):
        self.intervals[self.group,name].add(seconds)

    def command(self, cmd, seconds, sent, response, retry_count):
        token = cmd.split(None,1)[0].decode("ascii")
        if token == "SET_CTRL_PIN" and b" F=" in cmd:
            token = "PWM"
        if token == "SET_PIXEL_CFG" and b"WRITE_TO_CHIP" in cmd:
            token = "WRITE_TO_CHIP"
        samples = self.commands[self.group,token]
        samples.add(seconds)
        samples.sent += int(sent)
        samples.responses += int(response is not None)
        samples.errors += int(response is None or b"ERROR" in (response or b"").upper())
        samples.retries += int(retry_count>0)

    def report(self):
        return {key: {f"{group}/{name}": samples.report() for (group,name),samples in data.items()}
                for key,data in (("intervals",self.intervals),("commands",self.commands))}
