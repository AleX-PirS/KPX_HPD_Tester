"""One acquisition interface for the stand and the emulator."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import time
from collections import Counter

import numpy as np

from .settings import SPECS

VALID = 1
SATURATED = 2
READ_ERROR = 4
INVALID_DECODE = 8
RAW_PRESENT = 16


@dataclass
class Frame:
    count: np.ndarray
    raw: np.ndarray
    flags: np.ndarray
    details: dict
    # Private hardware-owner attachment; never supplied to a scientific estimator.
    physical: dict | None = None

    def mean_input(self, allow_saturation=False):
        valid = (self.flags & VALID) != 0
        if not allow_saturation:
            valid &= (self.flags & SATURATED) == 0
        return np.where(valid, self.count, np.nan)


class Stand:
    kind = "hardware"

    def __init__(self, native, prep, settings, limits, sleep=time.sleep, *, compact=False, profiler=None):
        self.native = native
        self.prep, self.settings, self.limits, self.sleep = prep, settings, limits, sleep
        self.pixels = tuple(p for p in limits.pixels if p not in prep["masked"])
        self.mode = self.trim = self.tile = self.threshold = self.pulse = None
        self.window_upper = None
        self.joint_trims = None
        self.ops = {}
        self.compact, self.profiler = compact, profiler
        self.generation = native.client.connection_generation if compact else None

    def record(self, name):
        self.ops[name] = self.ops.get(name, 0) + 1

    def configure(self, comparator, current, upper):
        mode = (comparator, current)
        spec = SPECS[comparator]
        changed = mode != self.mode
        if changed:
            self.mode = self.trim = self.tile = self.pulse = self.threshold = None
            self.window_upper = None
            self.joint_trims = None
            base = self.prep["config"]
            self.native.initialize_standard_configuration(
                self.limits.pixels, fclk_mhz=base.main_fclk_mhz,
                measurement_fclk_mhz=base.measurement_fclk_mhz,
                eo_overrides={"DAC_CMP_VB5": self.limits.vb5, "DAC_CMP_BIAS_LSB": current,
                              "DAC_CMP_BIAS_LSB_TR": self.limits.bias_tr})
            self.record("mode_initialization")
            self.native.counter_key = spec.inferred_counter_key
            # The acknowledged standard pixel initialization installs NUM 16.
            self.trim = (16,) * len(self.pixels)
            self.tile = ()
        if upper != self.window_upper:
            self.native.configure_window(spec, upper)
            self.record("window_configuration")
            self.sleep(self.limits.mode_settle_s)
        self.mode, self.window_upper = mode, upper

    def acquire(self, mode, upper, trim, code, pixels, *, amplitude=None, signal=False,
                tile=(), settle=None, joint_trims=None):
        self.ops = {}
        self.exposure_dispatched = False
        self.lost_frame = None
        options = dict(amplitude=amplitude,signal=signal,tile=tile,settle=settle,joint_trims=joint_trims)
        if not self.compact:
            return self._acquire_with_recovery(mode, upper, trim, code, pixels, options)
        client = self.native.client
        before = client.campaign_counters.copy()
        try:
            frame = self._acquire_with_recovery(mode, upper, trim, code, pixels, options)
        except BaseException as error:
            self.mode = self.window_upper = None
            self.native._upo_state_uncertain = True
            if self.lost_frame is not None and not hasattr(error,"campaign_lost_shot"):
                error.campaign_lost_shot = self.lost_frame
            error.campaign_transport = dict(client.campaign_counters - before)
            raise
        frame.details["transport"] = dict(client.campaign_counters - before)
        frame.details["connection_generation"] = client.connection_generation
        return frame

    def _acquire_with_recovery(self, mode, upper, trim, code, pixels, options):
        if self.compact and self.generation != self.native.client.connection_generation:
            self.mode = self.window_upper = None
        try:
            return self._acquire(mode,upper,trim,code,pixels,**options)
        except Exception as error:
            error.campaign_operations = dict(self.ops)
            can_retry = ((not self.exposure_dispatched or self.lost_frame is not None)
                         and self.native._contains_transport_error(error))
            if not can_retry:
                self.mode = self.window_upper = None
                if self.compact:
                    self.native._upo_state_uncertain = True
                raise
            delay = max(self.native.settings.upo_reconnect_backoff_s,
                        self.settings.exposure_s+.1)
            event = dict(error=str(error),delay_s=delay,
                         phase="pixel_readout" if self.lost_frame is not None else "configuration")
            lost = self.lost_frame
            restore_started = time.perf_counter()
            self.sleep(delay)
            self.mode = self.window_upper = None
            try:
                event["reconnect_attempt"] = self.native.client.reconnect()
                self.native.shot_executor.recover_safe_state(self.native.client)
                frame = self._acquire(mode,upper,trim,code,pixels,**options)
            except Exception as retry:
                self.mode = self.window_upper = None
                if self.compact:
                    self.native._upo_state_uncertain = True
                retry.campaign_operations = dict(self.ops)
                retry.campaign_recovery_events = [event]
                if lost is not None:
                    retry.campaign_lost_shot = lost
                raise
            if self.profiler:
                self.profiler.interval("recovery_including_retry",time.perf_counter()-restore_started)
            frame.details["adapter_recovery_events"] = [event]
            if lost is not None:
                frame.details["adapter_lost_shot"] = lost
                frame.details["get_pixel_requests"] += lost["get_pixel_requests"]
                frame.details["upo_acquisition_attempt_count"] = (
                    frame.details.get("upo_acquisition_attempt_count",1)
                    + lost.get("upo_acquisition_attempt_count",1))
            return frame

    def _acquire(self,mode,upper,trim,code,pixels,*,amplitude,signal,tile,settle,joint_trims=None):
        from comparator_characterization.hardware import ShotRequest

        if not set(pixels) <= set(self.pixels) or not set(tile) <= set(self.pixels):
            raise ValueError("Запрос содержит исключенный или неактивный пиксель")
        config_started = time.perf_counter()
        self.configure(*mode, upper)
        spec = SPECS[mode[0]]
        values = tuple(trim)
        # Only documented comparator trim fields are modified. Stage all
        # selected maps before the single acknowledged matrix commit.
        if joint_trims is not None:
            wanted={c:tuple(int(k) for k in a) for c,a in joint_trims.items()}
            if (mode[0] not in wanted or wanted[mode[0]]!=values or
                not set(wanted)<=set(SPECS) or any(len(a)!=len(self.pixels) or
                any(k<0 or k>31 for k in a) for a in wanted.values())):
                raise ValueError("Invalid joint trim configuration")
        else:
            wanted=None
        if wanted != self.joint_trims:
            fields={c:(16,)*len(self.pixels) for c in (self.joint_trims or {})}
            fields.update(wanted or {})
            fields[mode[0]]=values
            edits=list(fields.items())
            for index,(c,a) in enumerate(edits):
                self.native.program_trim_map(SPECS[c],self.pixels,dict(zip(self.pixels,a)),
                                             commit=index==len(edits)-1)
            self.joint_trims=wanted
            self.trim=values
            self.record("joint_trim_map_commit")
            self.sleep(self.limits.map_settle_s)
        if values != self.trim:
            different = [p for p, k, old in zip(self.pixels, values,
                         self.trim if self.trim is not None else (None,) * len(values)) if k != old]
            mapping = dict(zip(self.pixels, values))
            self.native.program_trim_map(spec, different, mapping)
            self.record("trim_map_commit")
            self.trim = values
            self.sleep(self.limits.map_settle_s)
        if tile != self.tile:
            if tile:
                self.native.program_scurve_pixel_configuration(
                    self.limits.pixels, gain_map={p: self.limits.gain for p in self.pixels},
                    active_injection_pixels=tile, tile_mode="tile_measurement")
            elif self.tile:
                self.native.program_noise_pixel_configuration(self.limits.pixels)
            if tile or self.tile:
                self.record("injection_map_commit")
                self.sleep(self.limits.map_settle_s)
            self.tile = tile
        if amplitude is not None and amplitude != self.pulse:
            self.native.configure_test_pulse_amplitude(self.prep["pulses"][amplitude])
            self.record("ref_write_pair")
            self.pulse = amplitude
            self.sleep(self.limits.pulse_settle_s)
        if code != self.threshold:
            self.native.set_threshold(spec, code)
            self.record("threshold_write")
            self.threshold = code
            self.sleep(self.settings.threshold_settling_s)
        if settle is not None:
            self.sleep(settle)
        request = ShotRequest(
            "scurve" if amplitude is not None else "noise",
            "signal" if signal else "background", self.settings.point_exposure_s(amplitude,signal),
            test_pulses=signal, n_injections=self.prep["nominal_n"] if signal else None,
            pulse_amplitude=None if amplitude is None else self.prep["pulses"][amplitude],
            measurement_fclk_mhz=self.prep["config"].measurement_fclk_mhz)
        if self.profiler:
            self.profiler.interval("configuration", time.perf_counter() - config_started)
        self.exposure_dispatched = True
        if self.compact:
            return self._read_selected(pixels, request, spec)
        rows, result = self.native.acquire(pixels, request)
        counts, raw = np.zeros((2, len(pixels)), dtype="<u2")
        flags = np.zeros(len(pixels), np.uint8)
        row_for = {(r["column"], r["row"]): r for r in rows}
        if len(row_for) != len(rows) or not set(row_for) <= set(pixels):
            raise RuntimeError("GET_PIXEL вернул неожиданные координаты или повтор")
        for j, p in enumerate(pixels):
            row = row_for.get(p)
            if row is None:
                flags[j] = READ_ERROR
                continue
            if row["selected_counter_raw"] not in (None, ""):
                raw[j] = int(row["selected_counter_raw"])
                flags[j] |= RAW_PRESENT
            if row["measurement_valid"] and row["counter_decode_valid"]:
                counts[j] = int(row["selected_count"])
                flags[j] |= VALID | (SATURATED if row["counter_saturated"] else 0)
            else:
                flags[j] |= INVALID_DECODE if flags[j] & RAW_PRESENT else READ_ERROR
        if len(pixels) and np.all(flags == READ_ERROR):
            # A fully lost readout is a failed acquisition, even if GET_SHOT
            # succeeded. On restart the run reprograms acknowledged state.
            self.lost_frame = dict(result.details,get_pixel_requests=len(pixels))
            raise ConnectionError("GET_PIXEL: потеряно чтение всех запрошенных пикселей")
        details = dict(result.details)
        details.update(self.ops, actual_injections=result.actual_injections,
                       injection_count_source=result.injection_count_source,
                       counter=spec.inferred_counter_key, nominal_injections=request.n_injections,
                       get_pixel_requests=len(pixels), exposure_s=request.shutter_duration_s)
        return Frame(counts, raw, flags, details)


    def _read_selected(self, pixels, request, spec):
        client = self.native.client
        selected, result = self.native.prepare_readout(pixels, request)
        generation = client.connection_generation
        self.generation = generation
        started = time.perf_counter()
        decoded_time = 0.0
        written_time = 0.0
        counts, raw = np.zeros((2, len(pixels)), dtype="<u2")
        flags = np.full(len(pixels), READ_ERROR, np.uint8)
        shift = {"low": 0, "mid": 16, "high": 32}[spec.inferred_counter_key]
        attempted = 0
        try:
            positions = ({p:j for j,p in enumerate(pixels)} if len(selected) != len(pixels) else None)
            for i, (column, row) in enumerate(selected):
                j = positions[column,row] if positions is not None else i
                attempted += 1
                word = client.get_pixel_word(row, column, retry_safe=False, discard_on_malformed=True)
                if generation != client.connection_generation:
                    raise ConnectionError("GET_PIXEL: изменилось поколение TCP внутри кадра")
                if word is None:
                    continue
                stamp = time.perf_counter() if self.profiler else 0.
                selected_raw = (word >> shift) & 0xFFFF
                count, valid, saturated = self.native._decode_counter(selected_raw)
                after_decode = time.perf_counter() if self.profiler else 0.
                raw[j] = selected_raw
                flags[j] = RAW_PRESENT | (VALID if valid else INVALID_DECODE)
                if valid:
                    counts[j] = count
                    if saturated:
                        flags[j] |= SATURATED
                if self.profiler:
                    decoded_time += after_decode - stamp
                    written_time += time.perf_counter() - after_decode
            if len(pixels) and np.all(flags == READ_ERROR):
                raise ConnectionError("GET_PIXEL: потеряно чтение всех запрошенных пикселей")
        except (OSError, ConnectionError):
            self.lost_frame = dict(result.details, get_pixel_requests=attempted,
                                   connection_generation=generation)
            raise
        finally:
            if self.profiler:
                self.profiler.interval("pixel_readout_total", time.perf_counter() - started)
                self.profiler.interval("counter_decode", decoded_time)
                self.profiler.interval("counter_arrays", written_time)

        details = dict(result.details)
        details.update(self.ops, actual_injections=result.actual_injections,
                       injection_count_source=result.injection_count_source,
                       counter=spec.inferred_counter_key, nominal_injections=request.n_injections,
                       get_pixel_requests=attempted, exposure_s=request.shutter_duration_s)
        return Frame(counts, raw, flags, details)


@contextmanager
def open_stand(prepared, settings, limits, *, profiler=None, tcp_nodelay=False, auto_enable_kipix=True):
    if settings.fixed_clock_profile or settings.noise_exposure_s is not None:
        raise ValueError("Fixed production settings require the v7.5c DIRECT owner")
    from calibration_campaign.preflight import base_pixels
    from comparator_characterization.hardware import MGPDMeasurementBackend, UpoPwmShotExecutor
    from comparator_characterization.models import NoiseScanSettings
    from mgpd import MGPDClient

    class SettledBackend(MGPDMeasurementBackend):
        def _restore_programmed_state_after_reconnect(self):
            super()._restore_programmed_state_after_reconnect()
            time.sleep(settings.threshold_settling_s)

    base = prepared["config"]
    noise = NoiseScanSettings(
        noise_repeats=settings.fast_repeats, shutter_duration_s=settings.exposure_s,
        settling_time_s=settings.threshold_settling_s, counter_mode_bits=16,
        decode_lfsr=True, lfsr_direction="left", configure_get_shot_omr=False,
        continue_after_pixel_read_error=True, empty_matrix_repeats_to_skip_remaining=None)
    counters = Counter()

    def observed(cmd, seconds, sent, response, retry_count):
        counters["calls"] += 1
        counters["sent"] += int(sent)
        counters["responses"] += int(response is not None)
        counters["uncertain"] += int(response is None)
        if profiler:
            profiler.command(cmd, seconds, sent, response, retry_count)

    with MGPDClient(base.host, base.port, timeout=base.timeout_s, auto_retry_commands=False,
                    command_observer=observed, tcp_nodelay=tcp_nodelay,
                    auto_enable_kipix=auto_enable_kipix) as client:
        client.campaign_counters = counters
        native = SettledBackend(
            client, base_pixel_configs=base_pixels(base), counter_key="low",
            noise_settings=noise, shot_executor=UpoPwmShotExecutor(prepared["pwm"]),
            bad_pixel_map=prepared.get("hardware_bad_pixels",prepared["bad_pixel_mask"]))
        failure = False
        try:
            native.differential_tiles = settings.experimental_delta_tiles
            yield Stand(native, prepared, settings, limits, compact=True, profiler=profiler)
        except BaseException:
            failure = True
            raise
        finally:
            if native.safe_for_pixel_cleanup:
                try:
                    native.shot_executor.return_to_idle(client)
                    if native._standard_initialization_complete:
                        native.program_noise_pixel_configuration(limits.pixels)
                except Exception:
                    if not failure:
                        raise


class Emulator:
    """Deterministic synthetic counts. Call trace uses the hardware interface."""
    kind = "emulator"

    def __init__(self, prepared, settings, limits, *, interrupt=None, reconnect_at=None):
        self.prep, self.settings, self.limits = prepared, settings, limits
        self.interrupt, self.reconnect_at = interrupt, reconnect_at
        self.calls = []
        self.previous = None
        self._transient_faults=set()
        self.index = {p: j for j, p in enumerate(p for p in limits.pixels if p not in prepared["masked"])}

    def acquire(self, mode, upper, trim, code, pixels, *, amplitude=None, signal=False,
                tile=(), settle=None, joint_trims=None):
        j = len(self.calls)
        state = (mode, upper, trim, code, amplitude, signal, tile, settle)
        self.calls.append(state)
        if self.interrupt == j:
            raise ConnectionError("Эмулятор: прерывание перед записью результата")
        comp, current = mode
        voltage = self.prep["voltage"][comp]
        v = float(voltage[code])
        midpoint = float(voltage[self.limits.globals[len(self.limits.globals)//2]])
        i = np.array([self.index[p] for p in pixels])
        n = np.asarray(trim)[i]
        steps = (current / 600 * 1.1 + .2)
        adjustment = steps * (n - 16) + .75 * (n % 2 == 0)
        center = midpoint + (i % 7 - 3) * .75 + adjustment
        count = np.rint(200 * (self.settings.point_exposure_s(amplitude,signal)/.010 if self.settings.noise_exposure_s is not None else 1) * np.exp(-.5 * ((v - center) / (1.45 + .07 * (i % 5)))**2))
        if signal:
            level = self.settings.scurve_amplitudes_mv[amplitude] * .18
            count = count + 970 / (1 + np.exp(np.clip((abs(v-center) - level) / .70, -50, 50)))
        count = np.where(np.isfinite(count), count, 0).astype("<u2")
        flags = np.full(len(i), VALID, np.uint8)
        missing = ((i + 11 * n + current) % 97 == 10)
        if self.settings.version8:
            # Simulated transient decode failures: retry the same logical point
            # once, rather than injecting an unrecoverable permanent fault at every G.
            for jx in np.flatnonzero(missing):
                fault=(mode,int(code),int(n[jx]),int(i[jx]),amplitude,signal)
                if fault in self._transient_faults:
                    missing[jx]=False
                else:
                    self._transient_faults.add(fault)
        flags[missing] = INVALID_DECODE
        saturated = (i % 79 == 3) & (n == 31) & (count > 150)
        count[saturated] = 65534
        flags[saturated & ~missing] |= SATURATED
        old = self.previous
        self.previous = state
        ops = {"mode_initialization": int(old is None or old[:1] != state[:1]),
               "window_configuration": int(old is None or old[:2] != state[:2]),
               "trim_map_commit": int(old is None or old[:3] != state[:3]),
               "threshold_write": int(old is None or old[:2] != state[:2] or old[3] != code),
               "ref_write_pair": int(amplitude is not None and (old is None or old[4] != amplitude)),
               "injection_map_commit": int(bool(tile) and (old is None or old[6] != tile)),
               "upo_acquisition_attempt_count": 1 + (j == self.reconnect_at),
               "upo_recovery_events": [{"emulated": True}] if j == self.reconnect_at else [],
               "nominal_injections": self.prep["nominal_n"] if signal else None,
               "actual_injections": None, "exposure_s": self.settings.point_exposure_s(amplitude,signal),
               "get_pixel_requests": len(i), "counter": SPECS[comp].inferred_counter_key}
        return Frame(count, np.zeros(len(i), "<u2"), flags, ops)


def backend_context(prepared, settings, limits, backend=None):
    if backend is None:
        return open_stand(prepared, settings, limits)
    if callable(getattr(backend,"open",None)):
        return backend.open(prepared,settings,limits)
    return nullcontext(backend)
