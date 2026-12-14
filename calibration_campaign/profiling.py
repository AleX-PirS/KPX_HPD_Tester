"""Short, explicitly selected transport and storage measurements."""

from contextlib import nullcontext
from pathlib import Path
import shutil
import time

import numpy as np

from comparator_characterization.injection import build_injection_groups

from .backend import Emulator, backend_context, open_stand
from .hardware_owner import physical_owner
from .offline import analyze_saved
from .settings import Limits, prepare, result_root
from .storage import Store, fresh_id, write_json
from .telemetry import Profiler


def profile(settings, *, hardware=False, samples=100, tcp_nodelay=False, analysis_source=None, backend=None):
    settings.validate()
    if not 1 <= samples <= 10000:
        raise ValueError("--samples: допустимо 1-10000 кадров на серию")
    if tcp_nodelay and not hardware:
        raise ValueError("--tcp-nodelay применим только вместе с --hardware")
    limits = Limits()
    prepared = prepare(settings,limits)
    pixels = tuple(p for p in limits.pixels if p not in prepared["masked"])
    if not pixels:
        raise ValueError("Все пиксели маскированы")
    pattern = build_injection_groups(pixels,limits.tile_pattern)
    tiles = tuple(tuple(group.active_pixels) for group in pattern)
    base_trim = (16,)*len(pixels)
    other_trim = (17,)*len(pixels)
    root = result_root(settings)
    destination = root/"profiling"/fresh_id()
    destination.mkdir(parents=True)
    stats = Profiler()
    stats.group = "session"
    path = destination/"profiling.sqlite"
    if backend is not None:
        if backend.hardware_profile["shutter_us"] != settings.exposure_us:
            raise ValueError("Экспозиция profiling расходится с настройками backend")
        stand = backend.open(prepared, settings, limits, profiler=stats, tcp_nodelay=tcp_nodelay)
    elif hardware:
        stand = open_stand(prepared,settings,limits,profiler=stats,tcp_nodelay=tcp_nodelay)
    else:
        stand = nullcontext(Emulator(prepared,settings,limits))
    guard = physical_owner(legacy=True) if hardware and backend is None else nullcontext()
    groups = ("fixed_full","fixed_32","fixed_8","vary_g","vary_num",
              "vary_current","vary_comparator","noise_signal","vary_tiles")
    report = dict(backend=backend.kind if backend is not None else "hardware" if hardware else "emulator",
                  samples_per_series=samples,tcp_nodelay=tcp_nodelay,
                  differential_tiles=settings.experimental_delta_tiles,
                  exposure_nominal_s=settings.exposure_s,
                  nominal_bias_lsb=settings.nominal_bias,
                  hardware_profile=None if backend is None else backend.hardware_profile)
    try:
        with guard, stand as instrument, Store(path,profiler=stats) as db:
            for series in groups:
                if series in ("noise_signal","vary_tiles") and not tiles:
                    continue
                stats.group = series
                for j in range(samples):
                    if settings.min_free_mib and j%16==0 and shutil.disk_usage(destination).free < settings.min_free_mib*2**20:
                        raise OSError("Недостаточно места для профилирования")
                    mode, trim, code, subset = ("CMP_B",100),base_trim,512,pixels
                    options = {}
                    if series == "fixed_32":
                        subset = pixels[:32]
                    elif series == "fixed_8":
                        subset = pixels[:8]
                    elif series == "vary_g":
                        code += j%2
                    elif series == "vary_num":
                        trim = other_trim if j%2 else base_trim
                    elif series == "vary_current":
                        baseline = settings.nominal_bias
                        mode = ("CMP_B",baseline if j%2 else (100 if baseline!=100 else 200))
                    elif series == "vary_comparator":
                        mode = (("CMP_B","CMP_C","CMP_D")[j%3],100)
                    elif series == "noise_signal" and j%2:
                        subset = tiles[0]
                        options = dict(tile=subset,amplitude=0,signal=True)
                    elif series == "vary_tiles":
                        subset = tiles[j%len(tiles)]
                        options = dict(tile=subset,amplitude=0,signal=True)
                    scan = f"{series}/{j:05d}"
                    db.scan(scan,dict(mode=mode, trim=trim,code=code,pixels=subset,**options))
                    frame = db.take(scan,code,0,len(subset),lambda: instrument.acquire(
                        mode,prepared["upper"][mode[0]],trim,code,subset,**options),instrument.kind)
                    start = time.perf_counter()
                    np.count_nonzero(np.isfinite(frame.mean_input()))
                    stats.interval("operational_frame_summary",time.perf_counter()-start)
            stats.group = "session"
        if analysis_source:
            stats.group = "analysis"
            started = time.perf_counter()
            report["analysis_output"] = str(analyze_saved(Path(analysis_source),root,settings,profiler=stats))
            stats.interval("analysis_total",time.perf_counter()-started)
        report["status"] = "complete"
    except BaseException as error:
        report.update(status="interrupted",error=str(error))
        raise
    finally:
        report.update(stats.report())
        write_json(destination/"profiling.json",report)
    return destination
