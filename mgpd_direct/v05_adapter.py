"""KPX v05 integration through its public execute(..., backend=...) seam."""
from collections import Counter as CommandCounts

import numpy as np

from calibration_campaign.backend import Frame, Stand, INVALID_DECODE, RAW_PRESENT, READ_ERROR, SATURATED, VALID
from comparator_characterization.hardware import (
    MGPDMeasurementBackend, UpoPwmShotExecutor, build_standard_characterization_pixel_configs,
)
from comparator_characterization.models import NoiseScanSettings
from calibration_campaign.preflight import base_pixels

from .engine import Mode, SessionState
from .matrix import COUNTERS, OWNED_COLUMN, index, uint
from .protocol import CAMPAIGN_VERSION, SafetyError
from .sequence_plan import BIAS_CODES, PRODUCTION_BIAS_CODES


class _DirectConfigClient:
    """The small acknowledged subset used by v05 Configuration/PixelMatrixConfiguration."""
    def __init__(self, engine):
        self.engine = engine
        self.connection_generation = engine.generation
        self.campaign_counters = CommandCounts()
        self.pending = {}

    @property
    def connected(self):
        return self.engine.state in (SessionState.VALIDATED, SessionState.CONFIGURED)

    @property
    def last_command_trace(self):
        return {'source': 'SIMULATED', 'phase': self.engine.phase,
                'connection_generation': self.connection_generation}

    def read_byte(self, address):
        return self.engine.read_byte(address)

    def write_byte(self, value, address):
        self.engine.write_kipix_byte(address, value)
        return True

    def set_pixel_cfg(self, row, col, value):
        if not self.connected or col < OWNED_COLUMN:
            raise SafetyError('staging refused for the given connection or pixel ownership')
        index(row, col)
        self.pending[row, col] = uint(value, 32, 'configuration word')
        return True

    def write_pixel_cfg_to_chip(self):
        self.engine.stage(self.pending)
        self.engine.commit()
        self.pending.clear()
        return True


class _DirectNative(MGPDMeasurementBackend):
    @staticmethod
    def _contains_transport_error(error):
        # The direct session invalidates itself and the campaign stops. Recovery
        # requires an explicitly restarted offline session, and Store resumes only
        # missing logical points with a new acquisition ID.
        return False

    def initialize_standard_configuration(self, pixels, *, fclk_mhz, measurement_fclk_mhz,
                                          eo_overrides):
        if (fclk_mhz, measurement_fclk_mhz) != ((self.client.engine.plan.clocks.configure,)*2 if getattr(self.client.engine,"production_profile",False) else (100,5)):
            raise SafetyError('v05 FCLK profile mismatch')
        self.validate_pixels(pixels)
        if set(eo_overrides) != {'DAC_CMP_VB5', 'DAC_CMP_BIAS_LSB', 'DAC_CMP_BIAS_LSB_TR'}:
            raise SafetyError('unexpected v05 analogue override')
        vb5 = eo_overrides['DAC_CMP_VB5']
        trim = eo_overrides['DAC_CMP_BIAS_LSB_TR']
        bias = eo_overrides['DAC_CMP_BIAS_LSB']
        engine = self.client.engine
        bias_domain = PRODUCTION_BIAS_CODES if getattr(engine,"production_profile",False) else BIAS_CODES
        if (vb5, trim) != (700, 3) or type(bias) is not int or bias not in bias_domain:
            raise SafetyError('v05 bias profile mismatch')
        engine.program_dac('DAC_CMP_VB5', vb5)
        engine.program_dac('DAC_CMP_BIAS_LSB', bias, trim=trim)
        self._global_field_state.update(eo_overrides)
        # Reuse the native v05 project-half calibration preset and bad-pixel policy.
        disabled = build_standard_characterization_pixel_configs(digital_counting_enabled=False)
        self._current_pixel_configs = dict(disabled)
        self.matrix.set_owned_half(next(iter(disabled.values())))
        baseline = {p: self._base_pixel_configs[p] for p in pixels}
        self.restore_pixel_configs(baseline, commit=True, commit_context='DIRECT v05 MIFI initialization')
        self._standard_initialization_complete = True
        self._main_fclk_mhz, self._measurement_fclk_mhz = fclk_mhz, measurement_fclk_mhz
        return {'source': 'SIMULATED', 'pixel_snapshot': engine.snapshot.digest,
                'unowned_policy': 'preserve_all_words', 'eo_overrides': dict(eo_overrides)}


class DirectAdapter(Stand):
    """Reuse v05 configuration scheduling. Read selected words from one complete frame."""
    client_type = _DirectConfigClient
    native_type = _DirectNative

    def transport_source(self, engine):
        return 'simulated_' + engine.mode.value.lower()

    def __init__(self, engine, prepared, settings, limits, *, profiler=None):
        if engine.mode not in (Mode.DIRECT_COMPAT, Mode.DIRECT_FAST):
            raise ValueError('DirectAdapter requires a DIRECT mode')
        config = prepared['config']
        pwm = prepared['pwm']
        if getattr(engine,"production_profile",False):
            engine.authorize_exposure(settings.exposure_us)
        if (settings.exposure_us, pwm.frequency_khz, pwm.high_time_ns) != (
                getattr(engine.transport, 'authorized_exposure_us', 10000), 100, 5000):
            raise SafetyError('v05 exposure or PWM differs from the r01 profile')
        if (limits.vb5, limits.bias_tr, limits.gain, config.main_fclk_mhz, config.measurement_fclk_mhz) != ((700,3,4,engine.plan.clocks.configure,engine.plan.clocks.configure) if getattr(engine,"production_profile",False) else (700,3,4,100,5)):
            raise SafetyError('v05 physical profile differs from r01')
        if engine.state is SessionState.DISCONNECTED:
            engine.connect()
        if engine.server.version != CAMPAIGN_VERSION:
            raise SafetyError('v05 DIRECT campaigns in r01 target the v2.00 Baget profile')
        self.engine = engine
        self.kind = self.transport_source(engine)
        self.pwm = UpoPwmShotExecutor(pwm)
        native = self.native_type(self.client_type(engine), base_pixel_configs=base_pixels(config),
            counter_key='low', noise_settings=NoiseScanSettings(
                noise_repeats=settings.fast_repeats, shutter_duration_s=settings.exposure_s,
                settling_time_s=settings.threshold_settling_s, counter_mode_bits=16,
                decode_lfsr=True, lfsr_direction='left', configure_get_shot_omr=False,
                upo_reconnect_attempts=0), bad_pixel_map=prepared.get('hardware_bad_pixels',prepared['bad_pixel_mask']))
        native.differential_tiles = settings.experimental_delta_tiles
        super().__init__(native, prepared, settings, limits, sleep=engine.clock.sleep,
                         compact=True, profiler=profiler)

    def acquire(self, mode, upper, trim, code, pixels, **options):
        trim, pixels = tuple(trim), tuple(pixels)
        if len(trim) != len(self.pixels) or len(set(pixels)) != len(pixels):
            raise ValueError('v05 trim map or selected pixel range is inconsistent')
        if not set(pixels) <= set(self.limits.pixels):
            raise ValueError('selected pixels outside v05 campaign footprint')
        client = self.native.client
        before = self.engine.transport.requests
        previous_attempt = self.engine.last_attempt
        try:
            frame = super().acquire(mode, upper, trim, code, pixels, **options)
        except BaseException as error:
            error.campaign_transport = {'direct_control_requests': self.engine.transport.requests - before}
            attempted = self.engine.last_attempt != previous_attempt
            error.campaign_lost_shot = {'attempt_id': self.engine.last_attempt if attempted else None,
                'connection_generation': self.engine.generation, 'get_pixel_requests': 0,
                'upo_acquisition_attempt_count': int(attempted and self.engine.last_shutter_dispatched),
                'origin': self.engine.origin}
            raise
        client.campaign_counters['direct_control_requests'] += self.engine.transport.requests - before
        frame.details['transport'] = {'direct_control_requests': self.engine.transport.requests - before}
        return frame

    def _read_selected(self, pixels, request, spec):
        selected = frozenset(self.native.active_pixels(pixels))
        self.native.validate_pixels(selected)
        nominal = None
        if request.test_pulses:
            nominal, _ = self.pwm.nominal_injections(request.shutter_duration_s, counter_mode_bits=16)
            if nominal != request.n_injections:
                raise SafetyError('v05 nominal injection denominator mismatch')
        full = self.engine.acquire(stimulus=bool(request.test_pulses),
                                   duration_us=round(request.shutter_duration_s*1_000_000))
        retained = bool(self.settings.scurve_fifo_reuse)
        eligible = tuple(self.native.active_pixels(self.tile if self.tile else self.pixels)) if retained else ()
        # Counter words for a signal tile are available before scientific selection.
        # No inactive or hardware-masked cell is an eligible observation.
        counts = np.zeros(len(pixels), dtype='<u2')
        raw = np.zeros(len(pixels), dtype='<u2')
        flags = np.full(len(pixels), READ_ERROR, dtype='u1')
        channel = {'low': COUNTERS[0], 'mid': COUNTERS[1], 'high': COUNTERS[2]}[spec.inferred_counter_key]
        for i, (column, row) in enumerate(pixels):
            if (column, row) in selected:
                value = full.raw(channel, row, column)
                count, valid, saturated = self.native._decode_counter(value)
                raw[i] = value
                flags[i] = RAW_PRESENT | (VALID if valid else INVALID_DECODE) | (SATURATED if saturated else 0)
                if valid:
                    counts[i] = count
        details = dict(full.metadata, **self.ops, actual_injections=None if request.test_pulses else 0,
                       injection_count_source='nominal_v05_no_edge_counter' if request.test_pulses else 'ctrl_idle',
                       counter=spec.inferred_counter_key, nominal_injections=nominal,
                       get_pixel_requests=0, exposure_s=request.shutter_duration_s,
                       injection_enabled=bool(request.test_pulses), upo_acquisition_attempt_count=1)
        physical = None
        if retained:
            coords=tuple(sorted(eligible))
            physical=dict(buffers=full.buffers, eligible=coords, counter=spec.inferred_counter_key)
            if request.test_pulses and self.tile:
                # Decode each eligible sample once; the stored physical payload is
                # separate from the logical mask supplied to the estimator.
                selected_values={tuple(p):(int(c),int(w),int(f)) for p,c,w,f in
                                 zip(pixels,counts,raw,flags)}
                vals=[]
                for column,row in coords:
                    if (column,row) in selected_values:
                        vals.append(selected_values[column,row])
                    else:
                        w=full.raw(channel,row,column)
                        c,valid,saturated=self.native._decode_counter(w)
                        vals.append((c if valid else 0,w,RAW_PRESENT |
                                     (VALID if valid else INVALID_DECODE) |
                                     (SATURATED if saturated else 0)))
                a=np.asarray(vals,dtype=np.uint16).reshape((-1,3))
                physical["samples"]=(a[:,0],a[:,1],a[:,2].astype("u1"))
        return Frame(counts, raw, flags, details, physical)

    def close(self):
        self.engine.close()
