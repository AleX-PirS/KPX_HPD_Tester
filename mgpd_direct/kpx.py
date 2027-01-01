"""One guarded Baget session with a single hardware owner for KPX v06."""

from concurrent.futures import Future
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from queue import Empty, Queue
from threading import Lock, Thread

from calibration_campaign.interfaces import StopRequested
from calibration_campaign.release import verify_release
from calibration_campaign.settings import SOFTWARE_VERSION

from .adaptive import make_adapter
from .commission import Commission
from .engine import Journal
from .protocol import SafetyError
from .registers import DL_MASK, DL_OFFSET
from .sequence_plan import RunOptions, digest_json


@dataclass(frozen=True)
class Controls:
    pol: int = 0
    dac_code_dl: int = 16
    shutter_us: int = 10000

    def __post_init__(self):
        if type(self.pol) is not int or self.pol not in (0, 1):
            raise ValueError("POL должен быть 0 или 1")
        if type(self.dac_code_dl) is not int or not 0 <= self.dac_code_dl <= 63:
            raise ValueError("DAC_code_DL должен быть в диапазоне 0-63")
        if (type(self.shutter_us) is not int or not 10 <= self.shutter_us <= 655340
                or self.shutter_us % 10):
            raise ValueError("Экспозиция должна содержать от 1 до 65534 номинальных периодов CTRL по 10 мкс")


class DirectOwner:
    """Open one control/data pair and serialize all transactions on its thread."""

    def __init__(self, *, work, mode="DIRECT_COMPAT", authorized=False, stop=None):
        self.commission = Commission(Path(work)) if work is not None else None
        self.mode = RunOptions(mode=mode).mode
        self.authorized = authorized
        self.stop = stop
        self._queue = Queue()
        self._ready = Future()
        self._done = Future()
        self._mutex = Lock()
        self._exclusive = Lock()
        self._thread = None
        self._error = None
        self._closing = False
        self._grants = {}
        self._config = None
        self._results = []

    @property
    def failed(self):
        with self._mutex:
            return self._error is not None

    def connect(self):
        if self.authorized is not True:
            raise SafetyError("Подтвердите передачу стенда, завершение FAST v01 и выход из MGPDLab")
        if self._thread is not None:
            raise SafetyError("Этот сеанс уже использован")
        contract = verify_release()
        self._thread = Thread(target=self._serve, args=(contract,), name="kpx-baget-owner")
        self._thread.start()
        return self._ready.result()

    def _serve(self, contract):
        try:
            def factory(stock_identity, grants):
                self._grants = {name: sorted(values) for name,values in grants.items()}
                _, baseline_id, _ = self.commission._baseline()

                def drive(engine, out):
                    self._stock = stock_identity
                    self._baseline_id = baseline_id
                    self._stock_dcr = engine.dcr
                    self._stock_kipix = engine.expected_kipix
                    self._stock_pol = engine._manual_idle().get("POL")
                    if self._stock_pol not in (0, 1):
                        raise SafetyError("ПЛК не вернул подтвержденный POL")
                    self._out = out.resolve()
                    self._contract = contract
                    self._ready.set_result(self._read_state(engine))
                    while True:
                        command, future = self._queue.get()
                        if command is None:
                            self._restore_stock(engine)
                            return {"kpx_v06": {"contract": contract, "campaigns": self._results}}
                        try:
                            result = command(engine)
                        except BaseException as error:
                            with self._mutex:
                                self._error = error
                            future.set_exception(error)
                            raise
                        future.set_result(result)
                return drive

            result = self.commission.run_adaptive(
                authorize="adaptive", options=RunOptions(), factory=factory,
                metadata={"kpx": SOFTWARE_VERSION, "contract_sha256": contract},
            )
        except BaseException as error:
            with self._mutex:
                self._error = error
            if not self._ready.done():
                self._ready.set_exception(error)
            while True:
                try:
                    _, waiting = self._queue.get_nowait()
                except Empty:
                    break
                if waiting is not None:
                    waiting.set_exception(error)
            self._done.set_exception(error)
        else:
            self._done.set_result(result)

    def _call(self, command):
        future = Future()
        with self._mutex:
            if self._error is not None:
                raise SafetyError("Сеанс прерван. Требуется проверка состояния стенда") from self._error
            if not self._ready.done() or self._closing or self._done.done():
                raise SafetyError("Активное подтвержденное соединение отсутствует")
            self._queue.put((command, future))
        return future.result()

    @contextmanager
    def _manual(self):
        if not self._exclusive.acquire(blocking=False):
            raise SafetyError("Ручное управление занято измерительной кампанией")
        try:
            yield
        finally:
            self._exclusive.release()

    def close(self):
        with self._manual():
            if self._thread is None:
                return None
            with self._mutex:
                if not self._closing and not self._done.done() and self._error is None:
                    self._closing = True
                    self._queue.put((None, None))
            try:
                return self._done.result()
            finally:
                self._thread.join()

    def _read_state(self, engine):
        pins = engine._manual_idle()
        return dict(chip_id="C0FFEE02", fsm="SHUTTER_WAIT", server=engine.server.build,
                    pol=pins["POL"], dac_code_dl=engine.dcr[DL_OFFSET] & DL_MASK,
                    shutter_us=engine.link.exposure_us, fclk_mhz=engine.frequency,
                    grants=deepcopy(self._grants))

    def status(self):
        with self._manual():
            return self._call(self._read_state)

    def _restore_measurement(self, engine):
        if (engine.installed_digest is not None or engine.frequency is not None
                or engine.expected_kipix != self._stock_kipix):
            engine.restore(engine.snapshot, expected=engine.expected_kipix, baseline=self._stock_kipix)
        engine._manual_idle()

    def _restore_stock(self, engine):
        if self._config is None:
            engine._manual_idle()
            return
        engine.switch_options(RunOptions())
        self._restore_measurement(engine)
        if engine.dcr != self._stock_dcr:
            engine.set_manual_dl(self._stock_dcr[DL_OFFSET] & DL_MASK)
        if engine.accepted_pins["POL"] != self._stock_pol:
            engine.set_manual_polarity(self._stock_pol)
        engine.authorize_exposure(10000)

    def apply(self, controls, options):
        with self._manual():
            if not isinstance(controls, Controls) or not isinstance(options, RunOptions):
                raise TypeError("Требуется проверенный профиль DIRECT")
            required = {
                "gpio:POL": (controls.pol, self._stock_pol),
                "dcr:DL": (controls.dac_code_dl, self._stock_dcr[DL_OFFSET] & DL_MASK),
                "shutter:duration_us": (controls.shutter_us,10000),
            }
            missing = options.capabilities - self._grants.keys()
            missing |= {name for name,(value,stock) in required.items()
                        if value != stock and value not in self._grants.get(name, ())}
            if missing:
                raise SafetyError("Отсутствуют аппаратные допуски: " + ", ".join(sorted(missing)))

            def apply_on_owner(engine):
                engine.switch_options(RunOptions())
                self._restore_measurement(engine)
                engine.set_manual_polarity(controls.pol)
                engine.set_manual_dl(controls.dac_code_dl)
                engine.authorize_exposure(controls.shutter_us)
                engine.switch_options(options)
                data = self._read_state(engine)
                profile = dict(
                    backend=options.mode, kpx=SOFTWARE_VERSION, driver="MGPD_DIRECT_r04_kpx_v06",
                    exposure_source="baget_v200_timed_shutter_command", clocks=asdict(options.clocks),
                    fclk_measured_mhz=None, pol=data["pol"], dac_code_dl=data["dac_code_dl"],
                    shutter_us=data["shutter_us"], source_base=self._stock, server=data["server"],
                    chip_id=data["chip_id"], niisi_policy="preserve_all_snapshot_words",
                    config_sha256={"matrix":engine.snapshot.digest,
                                   "kipix":sha256(engine.expected_kipix).hexdigest(),
                                   "dcr":sha256(engine.dcr).hexdigest(), "contract":self._contract},
                    accepted_grants=deepcopy(self._grants), baseline_receipt_sha256=self._baseline_id,
                    optimizations=options.optimizations, kipix_latch=options.kipix_latch,
                    pwm={"frequency_khz":100,"high_time_ns":5000,"measured_edges":None},
                )
                Journal(self._out/"kpx_profiles.jsonl", profiler=engine.profiler).append(profile)
                return profile

            self._config = self._call(apply_on_owner)
            return deepcopy(self._config)

    def control_frame(self):
        with self._manual():
            if self._config is None:
                raise SafetyError("Примените профиль перед контрольным кадром")
            def capture(engine):
                engine.point = "manual_background"
                frame = engine.acquire(duration_us=self._config["shutter_us"], stimulus=False)
                return {"attempt_id":frame.metadata["attempt_id"], "fifo_sha256":frame.metadata["buffer_sha256"]}
            return self._call(capture)

    def backend(self):
        if self._config is None:
            raise SafetyError("Примените профиль физического интерфейса")
        return DirectBackend(self, deepcopy(self._config))


@dataclass(frozen=True)
class DirectBackend:
    owner: DirectOwner
    profile: dict

    @property
    def hardware_signature(self):
        provenance = {"accepted_grants","baseline_receipt_sha256"}
        return digest_json({name:value for name,value in self.profile.items() if name not in provenance})

    @property
    def kind(self):
        return "baget_v200_direct_v06_" + self.hardware_signature[:24]

    @property
    def hardware_profile(self):
        return dict(self.profile, evidence_dir=str(self.owner._out))

    @contextmanager
    def open(self, prepared, settings, limits, **options):
        with self.owner._manual():
            if self.profile != self.owner._config or settings.exposure_us != self.profile["shutter_us"]:
                raise SafetyError("Профиль или экспозиция изменились до начала кампании")
            if settings.fixed_clock_profile and settings.noise_exposure_us != self.profile.get("noise_shutter_us"):
                raise SafetyError("Noise exposure profile mismatch")
            if hasattr(self.owner,"masked_pixels") and set(self.owner.masked_pixels)!=set(prepared.get("hardware_bad_pixels",prepared["masked"])):
                raise SafetyError("Маска сеанса расходится с маской научной кампании")
            def attach(engine):
                return make_adapter(engine, self.owner._out, prepared, settings, limits,
                                    self.kind, self.owner._grants)
            adapter = self.owner._call(attach)
            try:
                yield DirectStand(self, adapter)
            finally:
                if self.owner._error is None:
                    self.owner._call(self.owner._restore_measurement)

    def record_result(self, status, path=None):
        entry = dict(status=status, path=str(path) if path else None, source=self.kind)
        self.owner._results.append(entry)


@dataclass(frozen=True)
class DirectStand:
    backend: DirectBackend
    adapter: object

    @property
    def kind(self):
        return self.backend.kind

    def configure_csa(self, mode, gain, fields):
        if self.backend.owner.stop is not None and self.backend.owner.stop.is_set():
            raise StopRequested("Остановка перед новым режимом ЗЧУ")
        return self.backend.owner._call(lambda engine: self.adapter.configure_csa(mode,gain,fields))

    def reuse_generation(self):
        from .engine import SessionState
        def inspect(engine):
            stop=self.backend.owner.stop
            if stop is not None and stop.is_set():
                raise StopRequested("Остановка перед логическим запросом")
            return engine.generation if engine.state==SessionState.CONFIGURED else None
        return self.backend.owner._call(inspect)

    def acquire(self, *args, **kwargs):
        def acquire_point(engine):
            stop = self.backend.owner.stop
            if stop is not None and stop.is_set():
                return None
            frame=self.adapter.acquire(*args, **kwargs)
            if hasattr(self.backend.owner,"_completed_frames"):
                self.backend.owner._completed_frames+=1
            return frame
        frame = self.backend.owner._call(acquire_point)
        if frame is None:
            raise StopRequested("Остановка оператором перед следующей экспозицией")
        return frame
