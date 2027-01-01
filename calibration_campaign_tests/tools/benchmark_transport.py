"""Measure command counts and Python time on a register-aware TCP mock."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
import json
import statistics
import time

from calibration_campaign.backend import Stand
from calibration_campaign.settings import Settings, Limits, prepare
from calibration_campaign.preflight import base_pixels
from comparator_characterization.hardware import MGPDMeasurementBackend, UpoPwmShotExecutor
from comparator_characterization.models import NoiseScanSettings
from mgpd import MGPDClient


class FakeSocket:
    def __init__(self):
        self.counter = Counter()
        self.reg = {}
        self.last = ""

    def sendall(self, cmd):
        self.last = cmd.decode().strip()
        head = self.last.split()[0]
        if head == "SET_PIXEL_CFG":
            head += " COMMIT" if "WRITE_TO_CHIP" in self.last else " ROW"
        self.counter[head] += 1

    def recv(self, _):
        if self.last.startswith("READ_BYTE"):
            address = int(self.last.split()[-1],16)
            return f"0x{self.reg.get(address,0):02X}\r\n".encode()
        if self.last.startswith("WRITE_BYTE"):
            _, value, _, addr = self.last.split()
            self.reg[int(addr,16)] = int(value,16)
        if self.last.startswith("GET_PIXEL"):
            return b"0x0000000100010001\r\n"
        return b"OK\r\n"


def bench(differential=False):
    settings,limits = Settings(), Limits()
    prepared = prepare(settings,limits)
    wire = FakeSocket()
    mg = MGPDClient(timeout=8)
    mg._socket,mg._connected = wire,True
    mg.campaign_counters = Counter()
    native = MGPDMeasurementBackend(mg,base_pixel_configs=base_pixels(prepared["config"]),
        counter_key="low",noise_settings=NoiseScanSettings(),shot_executor=UpoPwmShotExecutor(prepared["pwm"]))
    advanced = hasattr(Stand,"_read_selected")
    native.differential_tiles = differential
    opts = dict(compact=True) if advanced else {}
    adapter = Stand(native,prepared,settings,limits,sleep=lambda _:None,**opts)
    result = {}
    px = limits.pixels
    base = (16,)*len(px)
    tile0 = tuple(p for p in px if p[0]%4==0 and p[1]%4==0)
    tile1 = tuple(p for p in px if p[0]%4==1 and p[1]%4==0)

    def case(name, mode, freq, *, tile=(), repeats=1):
        times = []
        last = {}
        for _ in range(repeats):
            before = wire.counter.copy()
            stamp = time.perf_counter()
            adapter.acquire(mode,1023,base,freq,tile or px,tile=tile,
                            amplitude=0 if tile else None,signal=bool(tile))
            times.append(time.perf_counter()-stamp)
            last = dict(wire.counter-before)
        result[name] = dict(commands=last,total=sum(last.values()),
                            median_ms=statistics.median(times)*1000,n=repeats)

    case("initial",("CMP_B",100),575)
    case("same_g_num",("CMP_B",100),575,repeats=70)
    case("different_g",("CMP_B",100),576)
    case("different_current",("CMP_B",600),576)
    case("different_comparator",("CMP_C",600),576)
    case("tile_0",("CMP_C",600),576,tile=tile0)
    case("tile_1",("CMP_C",600),576,tile=tile1)
    return result


if __name__ == "__main__":
    def reject(*args, **kwargs):
        raise AssertionError("Hardware access is forbidden")
    MGPDClient.connect = reject
    with redirect_stdout(StringIO()):
        results = dict(conservative=bench())
        if hasattr(Stand,"_read_selected"):
            results["differential_tiles"] = bench(differential=True)
    print(json.dumps(results,indent=2))
