"""Native, simulated and guarded direct acquisition providers."""

from contextlib import contextmanager
from dataclasses import dataclass

from .backend import Emulator, open_stand
from .hardware_owner import physical_owner
from .storage import digest


BACKENDS = ("LEGACY", "DIRECT_COMPAT", "DIRECT_FAST", "SIMULATION")


class StopRequested(RuntimeError):
    """The operator stopped before dispatching the next measurement."""


@dataclass(frozen=True)
class LegacyBackend:
    shutter_us: int = 10000
    pol: int | None = None
    dl: int | None = None
    confirmed: bool = False
    stop: object = None
    kind = "hardware"

    def __post_init__(self):
        if self.pol not in (0, 1, None) or self.dl is not None and not 0 <= self.dl <= 63:
            raise ValueError("Недопустимый POL или DAC_code_DL")

    @property
    def hardware_profile(self):
        return dict(backend="LEGACY", driver=None, window_upo="2.05", shutter_us=self.shutter_us,
                    pol=self.pol, dac_code_dl=self.dl, exposure_source="operator_confirmed_MGPDLab_Auto",
                    profile_confirmation="operator" if self.confirmed else "unrecorded",
                    fclk_mhz={"prepare": 100, "measurement": 5}, sclk_mhz=None, optimizations=[])

    @property
    def hardware_signature(self):
        return digest(self.hardware_profile)

    @contextmanager
    def open(self, prepared, settings, limits, **options):
        if settings.fixed_clock_profile or settings.noise_exposure_s is not None:
            raise ValueError("Fixed production profile requires DIRECT; use start_kpx_v75c.bat")
        if not self.confirmed or settings.exposure_us != self.shutter_us:
            raise ValueError("Подтвердите время Auto и профиль POL/DL в штатном MGPDLab")
        with physical_owner(legacy=True), open_stand(prepared, settings, limits, **options) as stand:
            yield StopAdapter(stand, self.stop, self.kind)


@dataclass(frozen=True)
class SimulationBackend:
    shutter_us: int = 10000
    pol: int = 0
    dl: int = 16
    stop: object = None
    kind = "emulator"
    noise_shutter_us: int | None = None

    @property
    def hardware_profile(self):
        return dict(backend="SIMULATION", driver=None, pol=self.pol, dac_code_dl=self.dl,
                    shutter_us=self.shutter_us, noise_shutter_us=self.noise_shutter_us, exposure_source="synthetic", optimizations=[])

    @property
    def hardware_signature(self):
        return digest(self.hardware_profile)

    @contextmanager
    def open(self, prepared, settings, limits, **options):
        yield StopAdapter(Emulator(prepared, settings, limits), self.stop, self.kind)


class StopAdapter:
    def __init__(self, stand, stop, kind):
        self.stand, self.stop, self.kind = stand, stop, kind

    def acquire(self, *args, **kwargs):
        if self.stop is not None and self.stop.is_set():
            raise StopRequested("Остановка оператором перед следующей экспозицией")
        return self.stand.acquire(*args, **kwargs)


def select_backend(name, **options):
    if name == "LEGACY":
        return LegacyBackend(**options)
    if name == "SIMULATION":
        return SimulationBackend(**options)
    if name not in BACKENDS:
        raise ValueError("Неизвестный аппаратный интерфейс")
    from mgpd_direct.kpx import DirectOwner
    return DirectOwner(mode=name, **options)
