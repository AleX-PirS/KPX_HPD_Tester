"""Small operator panel. Measurement and hardware workers own all I/O."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from threading import Event
import os
import subprocess
import sys

from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (
    QCheckBox, QComboBox, QFileDialog, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout,
    QLabel, QMainWindow, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from mgpd_direct.kpx import Controls
from mgpd_direct.sequence_plan import CANDIDATE_25_5, OPTIMIZATIONS, REFERENCE_CLOCKS, RunOptions
from .direct_setup import DirectSetup
from .interfaces import BACKENDS, StopRequested, select_backend
from .settings import MODES, ROOT, Settings
from .storage import read_json


class HardwareWindow(QMainWindow):
    def __init__(self, *, work=None, backend="SIMULATION", setup=None, settings=None):
        super().__init__()
        self.setWindowTitle("KPX v06 | Управление стендом")
        self.setMinimumWidth(660)
        self.work = Path(work) if work else None
        self.settings = settings or Settings.from_user()
        self.setup = setup or DirectSetup()
        self.owner = self.bound_backend = None
        self.worker = ThreadPoolExecutor(max_workers=1,thread_name_prefix="kpx-control")
        self.future = None
        self.on_complete = None
        self.stop_event = Event()
        self.measuring = self.exiting = False
        self.applied = None
        self.grants = {}
        self.map_source = self.resume_from = None

        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        status = QGroupBox("Стенд")
        summary = QFormLayout(status)
        self.connection = QLabel("Отключен")
        self.chip = QLabel("-")
        self.fsm = QLabel("-")
        self.acceptance = QLabel("-")
        self.available = QLabel("Требуется подключение")
        for label,field in (("Связь",self.connection),("ASIC",self.chip),("FSM",self.fsm),
                            ("Приемка",self.acceptance),("Готовность",self.available)):
            summary.addRow(label,field)
        layout.addWidget(status)

        config = QGroupBox("Профиль")
        form = QFormLayout(config)
        self.backend = QComboBox()
        for name in (BACKENDS[-1],*BACKENDS[:-1]):
            self.backend.addItem("Симуляция" if name == "SIMULATION" else name,name)
        self.backend.setCurrentIndex(self.backend.findData(backend))
        self.pol = self.spin(0,1,self.setup.controls.pol)
        self.dl = self.spin(0,63,self.setup.controls.dac_code_dl)
        self.shutter = self.spin(10,655340,self.setup.controls.shutter_us)
        self.shutter.setSingleStep(10)
        self.clocks = QComboBox()
        self.clocks.addItem("FCLK 5 МГц / SCLK 1 МГц · подготовка 100 МГц",REFERENCE_CLOCKS)
        self.clock_template = self.setup.options.clocks
        self.clock_candidate = self.setup.options.clocks if self.setup.options.clocks != REFERENCE_CLOCKS else None
        self.flags = {name:QCheckBox(label) for name,label in zip(OPTIMIZATIONS,(
            "Сохранять CFG", "Убрать 500 мс", "Убрать 50 мс", "Удерживать FCLK", "Группировать I2C"))}
        flags = QGridLayout()
        for i,(name,box) in enumerate(self.flags.items()):
            box.setChecked(getattr(self.setup.options,name))
            flags.addWidget(box,i//3,i%3)
        self.mode = QComboBox()
        for name in (*(x for x in MODES if x != "analysis"),"profiling"):
            self.mode.addItem(name.upper(),name)
        self.mode.setCurrentIndex(max(0,self.mode.findData(self.settings.mode)))
        for label,field in (("Интерфейс",self.backend),("Физический POL",self.pol),
                            ("DAC_code_DL",self.dl),("SHUTTER, мкс",self.shutter),
                            ("FCLK и SCLK",self.clocks),("Ускорения",flags),("Кампания",self.mode)):
            form.addRow(label,field)
        layout.addWidget(config)

        self.confirm = QCheckBox()
        layout.addWidget(self.confirm)
        actions = QHBoxLayout()
        self.choose_work = self.button(actions,"Папка приемки",self.pick_work)
        self.wizard = self.button(actions,"Приемка",self.open_wizard)
        self.connect_button = self.button(actions,"Подключить",self.connect_stand)
        self.check_button = self.button(actions,"Проверить",self.check_stand)
        self.apply_button = self.button(actions,"Применить",self.apply)
        layout.addLayout(actions)
        actions = QHBoxLayout()
        self.capture_button = self.button(actions,"Контрольный кадр",self.capture)
        self.save_button = self.button(actions,"Сохранить профиль",self.save_profile)
        self.resume_button = self.button(actions,"Продолжить из…",self.pick_resume)
        self.maps_button = self.button(actions,"Карты из…",self.pick_maps)
        layout.addLayout(actions)
        actions = QHBoxLayout()
        self.start_button = self.button(actions,"Запустить кампанию",self.start)
        self.stop_button = self.button(actions,"Остановить",self.request_stop)
        self.close_button = self.button(actions,"Отключить",self.disconnect)
        layout.addLayout(actions)
        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setMinimumHeight(36)
        layout.addWidget(self.message)

        self.backend.currentIndexChanged.connect(self.update)
        self.backend.currentIndexChanged.connect(self.show_acceptance)
        self.confirm.toggled.connect(self.update)
        for field in (self.pol,self.dl,self.shutter):
            field.valueChanged.connect(self.update)
        self.clocks.currentIndexChanged.connect(self.update)
        for field in self.flags.values():
            field.toggled.connect(self.update)
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(70)
        self.show_acceptance()
        self.update()

    @staticmethod
    def spin(low,high,value):
        widget = QSpinBox()
        widget.setRange(low,high)
        widget.setValue(value)
        return widget

    @staticmethod
    def button(layout,label,callback):
        button = QPushButton(label)
        button.clicked.connect(callback)
        layout.addWidget(button)
        return button

    def request(self):
        backend = self.backend.currentData()
        mode = backend if backend.startswith("DIRECT") else "DIRECT_COMPAT"
        features = {name:box.isChecked() and f"fast:{name}" in self.grants
                    for name,box in self.flags.items()} if mode == "DIRECT_FAST" else {}
        options = RunOptions(
            mode=mode, clocks=self.clocks.currentData(),
            kipix_latch=self.setup.options.kipix_latch and "kipix:latch" in self.grants, **features,
        )
        return DirectSetup(Controls(self.pol.value(),self.dl.value(),self.shutter.value()),options)

    def update(self, *_):
        backend = self.backend.currentData()
        direct = backend.startswith("DIRECT")
        demo = backend == "SIMULATION"
        busy = self.future is not None
        attached = self.owner is not None or self.bound_backend is not None
        faulted = self.owner is not None and self.owner.failed
        self.confirm.setText("FAST v01 завершена, MGPDLab закрыт, стенд передан для DIRECT"
                             if direct else "Значения сверены с MGPDLab. SHUTTER установлен в Auto")
        self.confirm.setVisible(not demo)
        self.confirm.setEnabled(not busy and not attached)
        self.backend.setEnabled(not busy and not attached)
        for field in (self.pol,self.dl,self.shutter,self.mode):
            field.setEnabled(not busy and not faulted)
        for name,box in self.flags.items():
            box.setEnabled(not busy and not faulted and backend == "DIRECT_FAST" and f"fast:{name}" in self.grants)
        self.clocks.setEnabled(not busy and not faulted and direct and self.clocks.count()>1)
        self.choose_work.setEnabled(not busy and direct and not attached)
        self.wizard.setEnabled(not busy and direct and not attached)
        self.connect_button.setEnabled(not busy and not attached and (demo or self.confirm.isChecked())
                                       and (not direct or self.work is not None))
        self.apply_button.setEnabled(not busy and attached and not faulted)
        self.check_button.setEnabled(not busy and attached and not faulted)
        self.close_button.setEnabled(not busy and attached)
        try:
            matched = self.applied is not None and self.request()==self.applied
        except ValueError:
            matched = False
        self.capture_button.setEnabled(not busy and matched and backend != "LEGACY")
        self.save_button.setEnabled(not busy and matched and backend != "LEGACY")
        self.start_button.setEnabled(not busy and matched and not faulted)
        self.stop_button.setEnabled(self.measuring and not self.stop_event.is_set())
        self.resume_button.setEnabled(not busy)
        self.maps_button.setEnabled(not busy)
        readiness = ("Требуется восстановление" if faulted else "Кампания выполняется" if self.measuring
                     else "Профиль применен" if matched else
                     "Примените профиль" if attached else "Требуется подключение")
        self.available.setText(readiness)

    def submit(self,call,success=None):
        if self.future is not None:
            return
        self.future = self.worker.submit(call)
        self.on_complete = success
        self.update()

    def poll(self):
        if self.future is None or not self.future.done():
            return
        was_measuring = self.measuring
        self.measuring = False
        future,callback = self.future,self.on_complete
        self.future = None
        try:
            result = future.result()
        except StopRequested as error:
            self.message.setText(str(error))
        except Exception as error:
            self.message.setText(str(error))
            if self.owner is not None and self.owner.failed:
                self.connection.setText("Соединение прервано")
                self.fsm.setText("Состояние требует подтверждения")
                self.acceptance.setText("Требуется проверка восстановления")
                self.applied = None
                if was_measuring:
                    try:
                        self.owner.backend().record_result("interrupted")
                    except RuntimeError:
                        pass
        else:
            if callback:
                callback(result)
        self.update()
        if self.exiting and self.future is None:
            self.close()

    def pick_work(self):
        path = QFileDialog.getExistingDirectory(self,"Папка аппаратной приемки",str(self.work or ROOT))
        if path:
            self.work = Path(path)
            self.message.setText(str(self.work))
            self.show_acceptance()
            self.update()

    def show_acceptance(self, *_):
        if self.owner is not None or self.bound_backend is not None:
            return
        if not self.backend.currentData().startswith("DIRECT"):
            self.acceptance.setText("-")
            return
        if self.work is None or not (self.work/"bench.json").is_file():
            self.acceptance.setText("Откройте мастер приемки")
            return
        from mgpd_direct.commission import Commission
        try:
            state = Commission(self.work).status()
        except (OSError,ValueError,RuntimeError) as error:
            self.acceptance.setText(str(error))
            return
        text = ("Требуется восстановление" if state.get("recovery_required") else
                "Эталонная последовательность принята" if "adaptive" in state["next"] else
                "Следующий этап " + " / ".join(state["next"]))
        self.acceptance.setText(text)

    def open_wizard(self):
        work = self.work or ROOT/"acceptance"
        if os.name == "nt":
            arguments = [sys.executable,"-m","mgpd_direct","wizard","--work",str(work)]
            subprocess.Popen(arguments,cwd=ROOT,creationflags=subprocess.CREATE_NEW_CONSOLE)
            self.work = work
        self.message.setText(f"Приемка и проверка частот\npython -m mgpd_direct wizard --work \"{work}\"")
        self.show_acceptance()
        self.update()

    def choose_campaign(self,title):
        path = QFileDialog.getExistingDirectory(self,title,str(ROOT))
        if not path:
            return None
        folder = Path(path)
        doc = read_json(folder/"metadata"/"campaign.json")
        if doc is None or not (folder/"raw"/"campaign.sqlite").is_file():
            self.message.setText("Выберите каталог кампании с метаданными и SQLite")
            return None
        return folder,doc

    def pick_resume(self):
        item = self.choose_campaign("Кампания для продолжения")
        if item:
            self.resume_from,doc = item
            self.mode.setCurrentIndex(self.mode.findData(doc["mode"]))
            self.shutter.setValue(round(doc["config"]["exposure_s"]*1e6))
            profile = doc.get("hardware_profile") or {}
            for name,field in (("pol",self.pol),("dac_code_dl",self.dl)):
                if profile.get(name) is not None:
                    field.setValue(profile[name])
            self.message.setText(f"Продолжение кампании {self.resume_from.name}")

    def pick_maps(self):
        item = self.choose_campaign("Кампания с исходными картами")
        if item:
            self.map_source = item[0]
            self.message.setText(f"Карты из {self.map_source.name}")

    def connect_stand(self):
        name = self.backend.currentData()
        if name.startswith("DIRECT"):
            try:
                owner = select_backend(name,work=self.work,authorized=self.confirm.isChecked(),stop=self.stop_event)
            except (OSError,ValueError) as error:
                self.message.setText(str(error))
                return

            def connect():
                return owner.connect()
            def connected(state):
                self.owner = owner
                self.grants = state["grants"]
                for name,box in self.flags.items():
                    if f"fast:{name}" not in self.grants:
                        box.setChecked(False)
                for clocks in (CANDIDATE_25_5,self.clock_candidate):
                    if (clocks is not None and f"clock:{clocks.digest}" in self.grants
                            and self.clocks.findData(clocks) < 0):
                        text = (f"FCLK {clocks.exposure} МГц / SCLK {clocks.sclk.fifo} МГц"
                                if clocks == CANDIDATE_25_5 else "Подтвержденный расширенный профиль")
                        self.clocks.addItem(text,clocks)
                index = self.clocks.findData(self.clock_template)
                self.clocks.setCurrentIndex(max(0,index))
                self.display(state)
            self.submit(connect,connected)
        else:
            self.bound_backend = name
            demo = name == "SIMULATION"
            self.connection.setText("Автономная симуляция" if demo else "Штатное окно MGPDLab")
            self.chip.setText("C0FFEE02 (модель)" if demo else self.settings.chip_id)
            self.fsm.setText("SHUTTER_WAIT (модель)" if demo else "В окне MGPDLab")
            self.acceptance.setText("Симуляция" if demo else "Подтвержден оператором")
            self.update()

    def display(self,state):
        self.connection.setText(f"Подключен · {state['server']}")
        self.chip.setText(state["chip_id"])
        self.fsm.setText(state["fsm"])
        self.acceptance.setText("Эталонная последовательность принята")
        self.message.setText(f"Обратное чтение POL={state['pol']}, DAC_code_DL={state['dac_code_dl']}")

    def check_stand(self):
        if self.owner:
            self.submit(self.owner.status,self.display)
        else:
            self.message.setText(self.connection.text())

    def apply(self):
        try:
            profile = self.request()
        except ValueError as error:
            self.message.setText(str(error))
            return
        if self.owner:
            def accepted(data):
                self.applied = profile
                self.message.setText(f"Профиль применен. POL={data['pol']}, DAC_code_DL={data['dac_code_dl']}, "
                                     f"SHUTTER={data['shutter_us']} мкс")
            self.submit(lambda:self.owner.apply(profile.controls,profile.options),accepted)
        else:
            self.applied = profile
            self.message.setText(f"Профиль сохранен для запуска. SHUTTER {profile.controls.shutter_us} мкс")
            self.update()

    def capture(self):
        if self.owner:
            self.submit(self.owner.control_frame,lambda data:self.message.setText(
                f"Контрольный кадр {data['attempt_id'][:12]}. Сохранены три FIFO."))
        else:
            from .settings import Limits, prepare
            settings = replace(self.settings,exposure_s=self.applied.controls.shutter_us/1e6)
            def capture_demo():
                limits = Limits()
                prep = prepare(settings,limits)
                pixels = tuple(p for p in limits.pixels if p not in prep["masked"])
                with select_backend("SIMULATION",shutter_us=settings.exposure_us).open(prep,settings,limits) as stand:
                    return stand.acquire(("CMP_B",settings.nominal_bias),prep["upper"]["CMP_B"],
                                         (16,)*len(pixels),512,pixels)
            self.submit(capture_demo,lambda frame:self.message.setText(
                f"Синтетический контрольный кадр, пикселей {len(frame.count)}"))

    def save_profile(self):
        name,_ = QFileDialog.getSaveFileName(self,"Сохранить профиль","kpx_direct_setup.json","JSON (*.json)")
        if name:
            try:
                self.applied.save(name)
            except OSError as error:
                self.message.setText(str(error))
            else:
                self.message.setText(f"Сохранен профиль {Path(name).name}")

    def start(self):
        from run_calibration_campaign import launch_monitor
        from .campaign import execute
        from .profiling import profile

        self.stop_event.clear()
        name = self.backend.currentData()
        controls = self.applied.controls
        settings = replace(self.settings,exposure_s=controls.shutter_us/1e6)
        mode = self.mode.currentData()
        backend = self.owner.backend() if self.owner else select_backend(
            name,shutter_us=controls.shutter_us,pol=controls.pol,dl=controls.dac_code_dl,stop=self.stop_event,
            **({"confirmed":self.confirm.isChecked()} if name == "LEGACY" else {}),
        )
        self.measuring = True
        def run():
            if mode == "profiling":
                if self.resume_from is not None:
                    raise ValueError("Профилирование всегда начинает новую серию")
                path = profile(settings,backend=backend)
            else:
                path = execute(mode,config=settings,backend=backend,source_path=self.map_source,
                               resume_from=self.resume_from,monitor=launch_monitor)
            if self.owner:
                backend.record_result("complete",path)
            return path
        def complete(path):
            self.resume_from = None
            self.message.setText(f"Кампания завершена. {path}")
        self.submit(run,complete)

    def request_stop(self):
        self.stop_event.set()
        self.message.setText("Остановка после текущего кадра")
        self.update()

    def disconnect(self):
        def disconnected(_=None):
            self.owner = self.bound_backend = self.applied = None
            self.grants = {}
            self.clocks.setCurrentIndex(0)
            while self.clocks.count()>1:
                self.clocks.removeItem(1)
            self.connection.setText("Отключен")
            self.chip.setText("-")
            self.fsm.setText("-")
            self.show_acceptance()
            self.update()
        if self.owner:
            owner = self.owner
            def close():
                try:
                    owner.close()
                except Exception as error:
                    return error
                return None
            def finished(error):
                disconnected()
                self.message.setText("Сеанс закрыт, эталонный профиль восстановлен" if error is None else str(error))
            self.submit(close,finished)
        else:
            disconnected()

    def closeEvent(self,event):
        if self.future is not None or self.owner is not None:
            self.exiting = True
            if self.measuring:
                self.request_stop()
            elif self.future is None:
                self.disconnect()
            event.ignore()
            return
        self.worker.shutdown(wait=False)
        event.accept()
