"""Physical settings, resource bounds and native stand preflight."""

from dataclasses import dataclass, fields, replace
from pathlib import Path
import math
import re

import numpy as np

from comparator_characterization.models import WINDOW_SPECS
from comparator_characterization.injection import INJECTION_PATTERN_TILE_SIZE, normalize_bad_pixel_map

ROOT = Path(__file__).resolve().parents[1]
SPECS = {s.comparator: s for s in WINDOW_SPECS.values()}
CURRENTS = (100, 200, 300, 400, 500, 600)  # frozen model training anchors
V8_CURRENT_CODES = range(CURRENTS[0], CURRENTS[-1]+1)
NOMINAL_BIAS_LSB = 300
HISTORICAL_BIAS_LSB = 600
PIXELS = tuple((c, r) for r in range(32) for c in range(16, 32))
FULL = tuple((c, i) for c in SPECS for i in CURRENTS)
MODES = ("fast", "full_single", "full_all", "statistical", "neural", "scurves",
         "verification", "semifull", "allinclusive", "analysis")
TOLERANCES = (.5, 1., 2., 5.)
BUDGETS = (2, 3, 4, 6)
SCHEMA = 1
SOFTWARE_VERSION = "v06"
MEASUREMENT_PROTOCOL = "kpx-v01"
THRESHOLD_ESTIMATOR = "log-quadratic-v01"
SCIENTIFIC_METHOD = "campaign-v01"
RUNTIME_OPTIONS = ("preview_every", "preview_figures", "min_free_mib", "experimental_delta_tiles",
                   "recompute_profiles", "enable_live_gui", "gui_progress_update_s",
                   "gui_matrix_update_s", "gui_analysis_update_s", "gui_low_priority",
                   "gui_workers", "gui_heavy_analysis", "enable_pipeline", "compute_workers",
                   "new_estimator")

MEASUREMENT_PROFILES = ("adaptive", "bounded", "strict")
V04_OPTIONS = (
    "measurement_profile", "noise_profile", "scurve_profile", "count_repeat_policy",
    "noise_individual_pixel_completion", "noise_early_scan_termination", "noise_tail_points",
    "noise_guard_mv", "frame_retry_limit", "injection_pattern",
    "scurve_search_step", "scurve_adaptive_background", "scurve_individual_pixel_completion",
)
V04_NOISE_ESTIMATOR = "measured-lobe-v04"
V05_OPTIONS = ("scurve_protocol","scurve_detail_strategy","scurve_fine_margin_coarse_steps",
               "scurve_plateau_points","scurve_noise_search_step","scurve_fine_repeats",
               "scurve_fine_repeats_max","scurve_continuous_fallback")


@dataclass(frozen=True)
class Settings:
    version8: bool = False
    csa_scan: bool = False
    csa_gain_codes: tuple = ()
    csa_dac_domains: tuple = ()
    sqlite_chain_commit: bool = False
    auto_idle_recovery: bool = False
    scurve_quality_repeats: bool = False
    scurve_repeat_order: str = "passes"
    scurve_fifo_reuse: bool = False
    noise_start_policy: str = "full"
    joint_calibration: bool = False
    joint_signal_verification: bool = False
    joint_tolerance_mv: float = 2.0
    joint_target_mv: float | None = None
    # None uses the existing .env BAD_PIXEL_MASK; explicit tuple overrides it.
    masked_pixels: tuple | None = None
    clock_sclk_mhz: int = 5
    clock_fclk_mhz: int = 25
    model_mode: str = "both"
    comparators: tuple = ()
    current_codes: tuple = ()
    reuse_saved_maps: bool = False
    sample_id: str = "unspecified"
    sensor_material: str = "none"
    sensor_bias_v: float | None = None
    temperature_c: float | None = None
    mode: str = "semifull"
    single_comparator: str = "CMP_D"
    reference_policy: str = "reuse"
    resume: bool = True
    chip_id: str = "KPX"
    results_dir: str | None = None
    campaign_id: str | None = None
    exposure_s: float = .010
    noise_exposure_s: float | None = None
    fixed_clock_profile: bool = False
    voltage_model: str = "raw_lut"
    threshold_settling_s: float = .001
    fast_repeats: int = 3
    full_repeats: int = 2
    verification_repeats: int = 3
    scurve_amplitudes_mv: tuple = (80, 40, 20)
    generate_plots: bool = True
    export_analysis_archive: bool = True
    preview_every: int = 1
    preview_figures: bool = False
    min_free_mib: int = 512
    experimental_delta_tiles: bool = False
    recompute_profiles: bool = False
    reference_global_code_min: int = 400
    reference_global_code_max: int = 750
    reference_global_code_step: int = 1
    reference_trim_code_min: int = 0
    reference_trim_code_max: int = 31
    reference_repeat_policy: str = "adaptive_nonzero"
    reference_empty_repeats: int = 1
    reference_nonzero_repeats: int = 2
    reference_anchor_num: int = 16
    reference_anchor_expand: bool = True
    reference_other_trims_expand: bool = False
    enable_live_gui: bool = True
    gui_progress_update_s: float = 1.
    gui_matrix_update_s: float = 3.
    gui_analysis_update_s: float = 10.
    gui_low_priority: bool = True
    gui_workers: int = 2
    gui_heavy_analysis: bool = False
    measurement_profile: str = "adaptive"
    noise_profile: str | None = None
    scurve_profile: str | None = None
    count_repeat_policy: str | None = None
    noise_individual_pixel_completion: bool = True
    noise_early_scan_termination: bool = True
    noise_tail_points: int = 7
    noise_guard_mv: float = 1.
    frame_retry_limit: int = 1
    injection_pattern: str = "all"
    scurve_search_step: int = 8
    scurve_adaptive_background: bool = True
    scurve_individual_pixel_completion: bool = True
    enable_pipeline: bool = True
    compute_workers: int = 4
    legacy_protocol: bool = False
    new_estimator: bool = False
    scurve_protocol: str = "v05"
    scurve_detail_strategy: str = "auto"
    scurve_fine_margin_coarse_steps: int = 1
    scurve_plateau_points: int = 2
    scurve_noise_search_step: int = 2
    scurve_fine_repeats: int = 2
    scurve_fine_repeats_max: int = 4
    scurve_continuous_fallback: bool = True
    resume_v04: bool = False
    nominal_bias_lsb: int = NOMINAL_BIAS_LSB

    @property
    def nominal_bias(self):
        if self.legacy_protocol or self.resume_v04:
            return HISTORICAL_BIAS_LSB
        return self.nominal_bias_lsb

    @property
    def target_bias(self):
        if self.version8 and self.current_codes and self.nominal_bias not in self.current_codes:
            return self.current_codes[0]
        return self.nominal_bias

    @property
    def exposure_us(self):
        return round(self.exposure_s * 1_000_000)

    @property
    def noise_exposure_us(self):
        return round(self.point_exposure_s(None, False)*1_000_000)

    def point_exposure_s(self, amplitude, signal):
        return self.noise_exposure_s if self.noise_exposure_s is not None and amplitude is None and not signal else self.exposure_s

    @property
    def noise_policy(self):
        return self.noise_profile or self.measurement_profile

    @property
    def signal_policy(self):
        return self.scurve_profile or self.measurement_profile

    @property
    def adaptive_counts(self):
        return (self.count_repeat_policy == "adaptive_nonzero" if self.count_repeat_policy is not None
                else self.measurement_profile == "adaptive") and not self.legacy_protocol

    @classmethod
    def from_user(cls):
        import calibration_campaign_config as user
        values = {f.name: getattr(user, f.name.upper(), f.default) for f in fields(cls)}
        for name in ("scurve_amplitudes_mv","comparators","current_codes"):
            values[name] = tuple(values[name])
        if values["masked_pixels"] is not None:
            values["masked_pixels"] = normalize_bad_pixel_map(values["masked_pixels"])
        return cls(**values)

    def validate(self):
        if self.scurve_repeat_order not in ("passes", "paired"):
            raise ValueError("SCURVE_REPEAT_ORDER: passes or paired")
        if self.noise_start_policy not in ("full", "coarse"):
            raise ValueError("NOISE_START_POLICY: full or coarse")
        if not math.isfinite(self.joint_tolerance_mv) or self.joint_tolerance_mv<=0:
            raise ValueError("joint_tolerance_mv must be positive")
        if self.joint_target_mv is not None and not math.isfinite(self.joint_target_mv):
            raise ValueError("joint_target_mv must be finite")
        if self.version8:
            if len(effective_bad_pixels(self)) == len(PIXELS):
                raise ValueError("Нельзя исключить всю рабочую матрицу")
            if (self.clock_sclk_mhz,self.clock_fclk_mhz) not in ((5,25),(10,50)):
                raise ValueError("Разрешены только 10/50 и 5/25 МГц")
            if self.model_mode not in ("replay","live","both"):
                raise ValueError("MODEL_MODE: replay, live или both")
            if (not self.comparators or not set(self.comparators)<=set(SPECS) or
                len(set(self.comparators))!=len(self.comparators)):
                raise ValueError("Выберите неповторяющиеся CMP_B/C/D")
            if (not self.current_codes or any(type(c) is not int or c not in V8_CURRENT_CODES for c in self.current_codes) or
                len(set(self.current_codes))!=len(self.current_codes)):
                raise ValueError("Введите неповторяющиеся целые коды тока от 100 до 600")
            if any(not isinstance(x,str) or not x.strip() for x in (self.sample_id,self.sensor_material)):
                raise ValueError("Требуются идентификатор образца и описание сенсора")
            if any(x is not None and not math.isfinite(x) for x in (self.sensor_bias_v,self.temperature_c)):
                raise ValueError("Некорректные данные образца")
            if self.fixed_clock_profile and any(n%10 or not 10<=n<=655340 for n in (self.exposure_us,self.noise_exposure_us)):
                raise ValueError("Длительности SHUTTER: 10..655340 мкс с шагом 10")
            if self.legacy_protocol or self.resume_v04:
                raise ValueError("V8 не продолжает кампании прежних версий")
        if any(type(n) is not int or n < 0 for n in (self.preview_every, self.min_free_mib)):
            raise ValueError("PREVIEW_EVERY и MIN_FREE_MIB должны быть целыми и неотрицательными")
        if (any(type(n) is not int for n in (self.reference_global_code_min,self.reference_global_code_max,
                    self.reference_global_code_step,self.reference_trim_code_min,
                    self.reference_trim_code_max,self.reference_anchor_num))
                or not 0 <= self.reference_global_code_min <= self.reference_global_code_max <= 1023
                or self.reference_global_code_step != 1
                or not 0 <= self.reference_trim_code_min <= self.reference_anchor_num <= self.reference_trim_code_max <= 31):
            raise ValueError("Недопустимый диапазон эталона или номинальный NUM")
        if self.reference_repeat_policy not in ("fixed","adaptive_nonzero"):
            raise ValueError("REFERENCE_REPEAT_POLICY должен быть fixed или adaptive_nonzero")
        if (self.reference_empty_repeats,self.reference_nonzero_repeats) != (1,2) or self.reference_other_trims_expand:
            raise ValueError("Эталон поддерживает условные повторы 1/2 и расширение только номинального NUM")
        if any(not math.isfinite(n) or not .1 <= n <= 3600 for n in
               (self.gui_progress_update_s,self.gui_matrix_update_s,self.gui_analysis_update_s)):
            raise ValueError("Интервалы GUI должны быть в пределах 0,1-3600 с")
        if type(self.gui_workers) is not int or not 1 <= self.gui_workers <= 2:
            raise ValueError("GUI_WORKERS должен быть 1 или 2")
        if self.mode not in MODES:
            raise ValueError("Неизвестный режим")
        if self.mode not in ("fast","full_all","allinclusive","analysis") and self.single_comparator not in SPECS:
            raise ValueError("Неизвестный компаратор")
        if self.reference_policy not in ("reuse", "refresh", "require"):
            raise ValueError("REFERENCE_POLICY должен быть reuse, refresh или require")
        for value in (self.chip_id, self.campaign_id):
            if value is not None and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z_0-9-]{0,47}", value):
                raise ValueError("Идентификаторы должны состоять из латинских букв, цифр, - и _")
        if (not math.isfinite(self.exposure_s) or not 1e-6 <= self.exposure_s <= 1
                or not math.isclose(self.exposure_s * 1_000_000, self.exposure_us, abs_tol=1e-8, rel_tol=0)):
            raise ValueError("Экспозиция должна составлять целое число микросекунд от 1 до 1000000")
        if self.noise_exposure_s is not None and (not math.isfinite(self.noise_exposure_s) or not 1e-6 <= self.noise_exposure_s <= 1 or abs(self.noise_exposure_s*1e6-self.noise_exposure_us)>1e-8):
            raise ValueError("Invalid noise exposure")
        if self.voltage_model not in ("raw_lut", "local_linear_21"):
            raise ValueError("Unknown voltage model")
        if self.fixed_clock_profile and not self.version8 and (self.exposure_us,self.noise_exposure_us)!=(10000,2000):
            raise ValueError("Production requires 10 ms signal and 2 ms noise")
        if type(self.nominal_bias_lsb) is not int or self.nominal_bias_lsb not in (V8_CURRENT_CODES if self.version8 else CURRENTS):
            raise ValueError("Номинальный DAC_CMP_BIAS_LSB должен быть допустимым кодом тока")
        if not math.isfinite(self.threshold_settling_s) or self.threshold_settling_s < .001:
            raise ValueError("Пауза установления должна быть не менее 0,001 с")
        for n in (self.fast_repeats, self.full_repeats, self.verification_repeats):
            if type(n) is not int or n < 2:
                raise ValueError("Число повторов должно быть целым и не меньше двух")
        if self.csa_scan:
            from .csa import validate_csa
            validate_csa(self)
        elif tuple(sorted(self.scurve_amplitudes_mv)) != (20,40,80):
            raise ValueError("Протокол S-кривых задает 20, 40 и 80 мВ, порядок настраивается")
        if any(m not in MEASUREMENT_PROFILES for m in (self.measurement_profile,self.noise_policy,self.signal_policy)):
            raise ValueError("Профиль измерений должен быть adaptive, bounded или strict")
        if self.count_repeat_policy not in (None,"fixed","adaptive_nonzero"):
            raise ValueError("Повторы счетных методов должны быть fixed или adaptive_nonzero")
        if self.injection_pattern not in INJECTION_PATTERN_TILE_SIZE:
            raise ValueError("Неизвестная схема тестовой инжекции")
        for value,lower,upper in ((self.noise_tail_points,5,10),(self.frame_retry_limit,0,3),
                                  (self.scurve_search_step,1,16),(self.compute_workers,1,4)):
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError("Недопустимый бюджет подтверждения, повторов или вычислений")
        if not math.isfinite(self.noise_guard_mv) or not .1 <= self.noise_guard_mv <= 10:
            raise ValueError("Запас завершения должен быть в пределах 0,1-10 мВ")
        if self.scurve_protocol not in ("v04","v05") or self.scurve_detail_strategy not in ("auto","separated","continuous"):
            raise ValueError("Недопустимый протокол или стратегия уточнения S-кривых")
        for value,lower,upper in ((self.scurve_fine_margin_coarse_steps,0,3),
                                  (self.scurve_plateau_points,2,3),(self.scurve_noise_search_step,1,4),
                                  (self.scurve_fine_repeats,2,2),(self.scurve_fine_repeats_max,2,4)):
            if type(value) is not int or not lower<=value<=upper:
                raise ValueError("Недопустимый запас, шаг поиска или число повторов S-кривых")


@dataclass(frozen=True)
class Limits:
    # Production ranges are fixed. Smaller grids are permitted only on emulator.
    pixels: tuple = PIXELS
    globals: tuple = tuple(range(1024))
    trims: tuple = tuple(range(32))
    vb5: int = 700
    bias_tr: int = 3
    gain: int = 4
    pilot_points: int = 128
    query_points: int = 64
    verify_points: int = 128
    signal_points: int = 96
    candidate_points: int = 13
    rescue_candidates: int = 2
    signal_repeats: int = 3
    auto_limit_mv: float = 2.
    control_delay_s: float = .020
    mode_settle_s: float = .100
    map_settle_s: float = .010
    pulse_settle_s: float = .100
    tile_pattern: str = "tile_4x4"
    report_interval_s: float = 10.
    # An upper-window pilot compares two nearby high endpoints at sampled points.
    upper_probe_mv: float = 8.
    upper_tolerance_relative: float = .15
    tolerance_mv: float = 2.

    def validate(self):
        if not self.pixels or len(set(self.pixels)) != len(self.pixels) or not set(self.pixels) <= set(PIXELS):
            raise ValueError("Недопустимый список пикселей")
        if (len(self.trims) != len(set(self.trims)) or not {0, 16, 31} <= set(self.trims)
                or not set(self.trims) <= set(range(32))):
            raise ValueError("Недопустимая сетка локальных кодов")
        if not self.globals or tuple(sorted(set(self.globals))) != self.globals or not set(self.globals) <= set(range(1024)):
            raise ValueError("Недопустимая сетка глобальных кодов")
        for value in (self.pilot_points, self.query_points, self.verify_points, self.signal_points,
                      self.candidate_points):
            if type(value) is not int or value < 3:
                raise ValueError("Для скана требуется не менее трех точек")
        if self.query_points > 64 or self.verify_points > 128 or self.candidate_points > 13:
            raise ValueError("Превышен бюджет скана")
        if not 0 <= self.rescue_candidates <= 2 or self.tile_pattern not in INJECTION_PATTERN_TILE_SIZE:
            raise ValueError("Недопустимый бюджет уточнения или режим инжекции")


def full_plan(comparator=None, currents=CURRENTS):
    if comparator is not None and comparator not in SPECS:
        raise ValueError(comparator)
    if not set(currents) <= set(CURRENTS):
        raise ValueError("Недопустимые коды периферийного тока")
    return tuple((c, i) for c, i in FULL if (comparator is None or c == comparator) and i in currents)


def result_root(settings):
    if settings.results_dir is not None:
        return Path(settings.results_dir).expanduser().resolve()
    env = ROOT / ".env"
    if env.is_file():
        from comparator_characterization.high_level.env_paths import load_paths
        paths = load_paths(env, project_root=ROOT)
        if paths.results_dir:
            return Path(paths.results_dir) / "calibration_campaign"
    return ROOT / "results" / "calibration_campaign"


def effective_bad_pixels(settings):
    """Resolve one whole-pixel selection before opening the physical session."""
    if settings.masked_pixels is not None:
        return normalize_bad_pixel_map(settings.masked_pixels)
    if (ROOT / ".env").is_file():
        from comparator_characterization.high_level.env_paths import load_paths
        return normalize_bad_pixel_map(load_paths(ROOT/".env", project_root=ROOT).bad_pixel_mask)
    return ()


def prepare(settings, limits):
    """Reuse DUT LUTs and the native calibrated feasible REF-pair planner."""
    from calibration_comparison.config import ComparisonConfig, preflight
    prior_config = replace(ComparisonConfig(), shutter_s=settings.exposure_s,
                           ref_steps_v=tuple(q / 1000 for q in settings.scurve_amplitudes_mv))
    if settings.fixed_clock_profile:
        prior_config=replace(prior_config,main_fclk_mhz=settings.clock_fclk_mhz,measurement_fclk_mhz=settings.clock_fclk_mhz)
    native = preflight(prior_config, ROOT)
    voltage = {}
    voltage_source = {}
    upper = {}
    for c, spec in SPECS.items():
        lut = native["thresholds"][spec.threshold_dac]
        lookup = [lut.lookup(k) if lut.min_code <= k <= lut.max_code else None for k in range(1024)]
        voltage[c] = np.array([q.voltage * 1000 if q else np.nan for q in lookup])
        voltage_source[c] = ["lut_exact" if q and q.exact_calibration_point else "lut_interpolated"
                             if q else "volts_unavailable" for q in lookup]
        upper[c] = native["thresholds"][spec.upper_threshold_dac].select_upper_non_limiting_endpoint()[0]
    raw_voltage={c:v.copy() for c,v in voltage.items()}
    residual={c:np.zeros_like(v) for c,v in voltage.items()}
    local_rms={c:np.full_like(v,np.nan) for c,v in voltage.items()}
    if settings.voltage_model=="local_linear_21":
        from .voltage_model import local_linear
        for c,v in raw_voltage.items():
            voltage[c],local_rms[c]=local_linear(v)
            residual[c]=v-voltage[c]
            voltage_source[c]=["local_linear_21" if np.isfinite(x) else "volts_unavailable" for x in voltage[c]]
    native.update(voltage_raw=raw_voltage, voltage_residual=residual, voltage_local_rms=local_rms,
                  voltage_model=settings.voltage_model)
    native["document"].update(voltage_model=settings.voltage_model,noise_exposure_s=settings.point_exposure_s(None,False),signal_exposure_s=settings.exposure_s)
    masks = set(effective_bad_pixels(settings) if settings.version8
                else normalize_bad_pixel_map(native["bad_pixel_mask"]))
    native["hardware_bad_pixels"] = tuple(sorted(masks))
    native["document"]["masked_pixels"] = [list(p) for p in sorted(masks)]
    if not any(p not in masks for p in limits.pixels):
        raise ValueError("После маскирования не осталось исследуемых пикселей")
    native.update(voltage=voltage, voltage_source=voltage_source, upper=upper,
                  masked=tuple(p for p in limits.pixels if p in masks))
    return native
