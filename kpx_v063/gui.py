"""Daily hardware operations, with details and experimental controls on demand."""

from concurrent.futures import Future
from dataclasses import replace
from ipaddress import IPv4Address
import json
from pathlib import Path
from queue import Empty, Queue
import shutil
import sys
from time import monotonic

from PyQt6.QtCore import QSettings, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDialog, QFileDialog, QGroupBox, QHBoxLayout, QLabel,
    QInputDialog, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout,
)

from calibration_campaign.direct_setup import DirectSetup
from calibration_campaign.hardware_gui import HardwareWindow
from calibration_campaign.interfaces import StopRequested, select_backend
from calibration_campaign.settings import Limits, ROOT, prepare
from calibration_campaign.storage import fresh_id, read_json, write_json
from mgpd_direct.kpx import Controls
from mgpd_direct.protocol import SafetyError
from . import VERSION
from .check import run_check
from .diagnostics import DiagnosticRun, attach, note, observe_owner, redact
from .fixed_comparison import compare_fixed, estimate
from .legacy import SnapshotLegacy, commit_working_cfg, read_legacy_reference, recover_local_legacy
from .preconfigured import capture_background, capture_series
from .qualification import LABELS, candidate, qualify
from .session import BASE, FULL_COMPAT, FULL_FAST, CFG_RISK, QuickOwner, WorkingMatrix, app_home, check_vendor_closed
from .vendor import executable, process_identity, start_vendor


STATUS={"not_run":"Не выполнено","running":"Выполняется","passed":"Успешно",
        "inconclusive":"Отклик не подтвержден","unconfirmed":"Не подтверждено",
        "stopped":"Остановлено","failed":"Ошибка"}


class HardwareWindowV063(HardwareWindow):
    def __init__(self):
        self._ui_ready=False
        super().__init__(backend="DIRECT_COMPAT",setup=DirectSetup(Controls(),BASE))
        self.setWindowTitle(f"KPX HPD Tester {VERSION}")
        self.setMinimumWidth(740)
        self.resize(960,800)
        self.saved=QSettings("KPX", "HPD Tester v06.3")
        self.events=Queue()
        self.details={}
        self.last_receipt=None
        self.legacy_stock=None
        previous_folder=self.saved.value("last_session_folder")
        self.last_folder=Path(previous_folder) if previous_folder else None
        self.last_failure=None
        recent=self.saved.value("last_diagnostic")
        self.last_diagnostic=Path(recent) if recent else None
        self.vendor_path=self.saved.value("mgpdlab_exe")
        self.cfg_path=self.saved.value("working_cfg_path")
        self.vendor_confirmation=None
        self.operation_started=None
        self.campaign_path=None
        self.last_progress_read=0.
        self.last_progress_utc=None
        self.preconfigured_available=False
        self.preconfigured_series_available=False
        self.comparison_estimate=None
        self.working=None
        self.working_path=app_home()/"working_matrix.json"
        if self.working_path.is_file():
            try:
                self.working=WorkingMatrix.restore(self.working_path)
            except (KeyError,TypeError,ValueError,OSError) as error:
                self.message.setText(str(error))
        for button in (self.choose_work,self.wizard,self.confirm,self.save_button):
            button.hide()
        fast_index=self.backend.findData("DIRECT_FAST")
        self.backend.setItemText(fast_index,"DIRECT_FAST")
        self.backend.setCurrentIndex(self.backend.findData(self.saved.value("backend","DIRECT_COMPAT")))
        if self.backend.currentIndex()<0:
            self.backend.setCurrentIndex(self.backend.findData("DIRECT_COMPAT"))
        groups=self.centralWidget().findChildren(QGroupBox)
        summary,form=(group.layout() for group in groups[:2])
        summary.labelForField(self.acceptance).setText("Проверка")
        self.acceptance.setText("Не выполнена")
        groups[1].setTitle("Настройки измерения")
        self.ip=QLineEdit(str(self.saved.value("ipv4","10.3.69.106")))
        self.ip.setMaximumWidth(185)
        row=QHBoxLayout()
        row.addWidget(self.ip)
        self.matrix_button=self.button(row,"Рабочий CFG…",self.choose_matrix)
        self.matrix_label=QLabel()
        row.addWidget(self.matrix_label,1)
        self.vendor_button=self.button(row,"MGPDLab…",self.choose_vendor)
        if self.vendor_path:
            self.vendor_button.setToolTip(str(self.vendor_path))
        summary.insertRow(0,"IPv4 ПЛК",row)
        self.update_matrix_label()
        for key,field,default in (("pol",self.pol,0),("dl",self.dl,16),("shutter",self.shutter,10000)):
            field.setValue(self.saved.value(key,default,type=int))
            field.valueChanged.connect(self.save_preferences)
        self.ip.editingFinished.connect(self.save_preferences)
        self.backend.currentIndexChanged.connect(self.save_preferences)
        form.removeRow(self.clocks)
        for index in reversed(range(form.rowCount())):
            label=form.itemAt(index,form.ItemRole.LabelRole)
            if label and label.widget().text()=="Ускорения":
                form.removeRow(index)
        self.clock_profile=QComboBox()
        self.clock_profile.addItem("FCLK 100 (CFG) / 25 (кадр), SCLK 5 МГц", "25_5")
        self.clock_profile.addItem("Консервативный · 100 / 5 / 1 МГц", "base")
        self.exp_button=QPushButton("Проверить выбранный профиль")
        self.exp_button.clicked.connect(self.speed_check)
        self.exp_button.hide()  # No prior qualification required for the tested clocks.
        exp=QHBoxLayout()
        exp.addWidget(self.clock_profile,1)
        exp.addWidget(self.exp_button)
        form.insertRow(form.rowCount()-1,"FCLK и SCLK",exp)
        self.clock_profile.currentIndexChanged.connect(self.update)
        self.check_button.setText("Проверка стенда")
        self.check_button.setMinimumHeight(42)
        self.check_button.setStyleSheet("font-weight: 600; padding: 6px 12px;")
        self.apply_button.setText("Применить настройки")
        self.start_button.setText("Запустить научный тест")
        actions=QHBoxLayout()
        self.background_button=self.button(actions,"Фон по текущему CFG",self.capture_preconfigured)
        self.compare_button=self.button(actions,"Сравнение интерфейсов",self.open_comparison)
        self.detail_button=self.button(actions,"Подробности проверки",self.show_details)
        self.recover_button=self.button(actions,"Восстановить стенд",self.recover)
        layout=self.centralWidget().layout()
        layout.insertLayout(layout.indexOf(self.message),actions)
        log_actions=QHBoxLayout()
        self.copy_button=self.button(log_actions,"Скопировать диагностику",self.copy_diagnostics)
        self.folder_button=self.button(log_actions,"Открыть папку проверки",self.open_session_folder)
        self.archive_button=self.button(log_actions,"Сохранить архив диагностики",self.save_diagnostic)
        self.elapsed=QLabel()
        layout.insertWidget(layout.indexOf(self.message)+1,self.elapsed)
        layout.addLayout(log_actions)
        measurement_actions=QHBoxLayout()
        self.series_button=self.button(measurement_actions,"Серия DIRECT",self.capture_direct_series)
        self.legacy_dark_button=self.button(measurement_actions,"Фон LEGACY",lambda:self.capture_legacy(False))
        self.legacy_injection_button=self.button(measurement_actions,"Инжекция LEGACY",lambda:self.capture_legacy(True))
        self.legacy_cfg_button=self.button(measurement_actions,"Записать CFG через MGPDLab",self.write_legacy_cfg)
        layout.insertLayout(layout.indexOf(self.message),measurement_actions)
        direct_actions=QHBoxLayout()
        self.spatial_button=self.button(direct_actions,"Проверка записи CFG и координат",self.check_coordinates)
        self.direct_injection_button=self.button(direct_actions,"Инжекция DIRECT",lambda:self.capture_scientific_direct(True))
        self.direct_dark_button=self.button(direct_actions,"Фон DIRECT",lambda:self.capture_scientific_direct(False))
        layout.insertLayout(layout.indexOf(self.message),direct_actions)
        # TEMPORARY_EXPERIMENTS_V74C: remove this group and its two handlers before production release.
        self.experimental_group=QGroupBox("ВРЕМЕННЫЕ ИСПЫТАНИЯ v7.4c (удалить перед релизом)")
        trial_layout=QVBoxLayout(self.experimental_group)
        trial_actions=QHBoxLayout()
        self.dl_experiment_button=self.button(trial_actions,"DL 16/63 × экспозиция 10/5/2 мс",lambda:self.run_noise_experiment("dl_exposure"))
        self.clock_experiment_button=self.button(trial_actions,"Ширина шума: 4 пары SCLK/FCLK",lambda:self.run_noise_experiment("clock_noise"))
        trial_layout.addLayout(trial_actions)
        trial_note=QLabel("Только DIRECT_FAST. CD, NUM=16, ток 300, POL=0. Частотный тест: 16 опорных пикселей, ±20 кодов, DL и экспозиция из полей выше. SCLK 10/20 МГц - экспериментальные.")
        trial_note.setWordWrap(True);trial_layout.addWidget(trial_note)
        layout.insertWidget(layout.indexOf(self.message),self.experimental_group)
        self.compatibility_notice=QLabel(CFG_RISK)
        self.compatibility_notice.setWordWrap(True)
        layout.insertWidget(layout.indexOf(self.message),self.compatibility_notice)
        self.diagnostic_text=QPlainTextEdit()
        self.diagnostic_text.setReadOnly(True)
        self.diagnostic_text.setFixedHeight(155)
        self.diagnostic_text.hide()
        layout.addWidget(self.diagnostic_text)
        layout.addStretch()
        self._ui_ready=True
        self.update()

    def save_preferences(self,*_):
        if not hasattr(self,"ip"):
            return
        for key,val in (("ipv4",self.ip.text().strip()),("backend",self.backend.currentData()),
                        ("pol",self.pol.value()),("dl",self.dl.value()),("shutter",self.shutter.value())):
            self.saved.setValue(key,val)
        self.saved.sync()

    def show_acceptance(self,*_):
        # The old engineering workflow is available through its own entry point.
        return

    def request(self):
        feature=self.clock_profile.currentData()
        name=self.backend.currentData()
        if name.startswith("DIRECT"):
            options=FULL_FAST if name=="DIRECT_FAST" else FULL_COMPAT
            if feature=="base":
                options=replace(options,clocks=BASE.clocks)
        else:
            options=BASE
        return DirectSetup(Controls(self.pol.value(),self.dl.value(),self.shutter.value()),options)

    def update(self,*_):
        if not self._ui_ready:
            return
        busy=self.future is not None
        name=self.backend.currentData()
        direct=name in ("DIRECT_COMPAT","DIRECT_FAST")
        attached=self.owner is not None or self.bound_backend is not None
        faulted=bool(self.owner and self.owner.failed)
        checked=bool(self.owner and self.owner._checks and self.owner._checks["status"]=="passed" and not faulted)
        marker=self.marker_path()
        unresolved=bool(marker and marker.is_file() and (self.owner is None or not self.owner._tracked or faulted))
        try:
            wanted=self.request()
        except ValueError:
            wanted=None
        feature=self.clock_profile.currentData()
        valid_options=wanted is not None
        matched=self.applied is not None and wanted==self.applied
        self.backend.setEnabled(not busy and not attached)
        self.ip.setEnabled(not busy and not attached)
        self.vendor_button.setEnabled(not busy and not attached)
        self.matrix_button.setEnabled(not busy and (not attached or
                                      bool(self.owner and not faulted and not self.owner._tracked)))
        self.connect_button.setEnabled(not busy and not attached and (name!="LEGACY" or self.working is not None))
        self.check_button.setEnabled(not busy and direct and not faulted and not unresolved)
        direct_ready=bool(direct and self.working and wanted and not faulted and not unresolved)
        self.apply_button.setEnabled(not busy and valid_options and (direct_ready if direct else attached))
        self.capture_button.setEnabled(not busy and matched and not faulted and name!="LEGACY")
        legacy_ready=bool(self.working and wanted and wanted.controls==Controls())
        scientific_ready=matched if name=="SIMULATION" else direct_ready if direct else legacy_ready
        self.start_button.setText("Запустить научный тест")
        self.start_button.setEnabled(not busy and scientific_ready and not faulted and not unresolved)
        self.spatial_button.setEnabled(not busy and direct_ready)
        experimental_ready=bool(not busy and direct_ready and name=="DIRECT_FAST" and wanted.controls.pol==0)
        self.dl_experiment_button.setEnabled(experimental_ready)
        self.clock_experiment_button.setEnabled(experimental_ready and wanted.controls.shutter_us in (2000,5000,10000))
        self.direct_injection_button.setEnabled(not busy and direct_ready)
        self.direct_dark_button.setEnabled(not busy and direct_ready)
        self.compatibility_notice.setVisible(direct)
        self.close_button.setEnabled(not busy and attached)
        self.stop_button.setEnabled(self.measuring and not self.stop_event.is_set())
        self.compare_button.setEnabled(not busy and not faulted and not unresolved)
        self.series_button.setEnabled(not busy and direct_ready)
        for button in (self.legacy_dark_button,self.legacy_injection_button,self.legacy_cfg_button):
            button.setEnabled(not busy and name!="SIMULATION" and legacy_ready and not faulted and not unresolved)
        available=self.preconfigured_series_available if name=="DIRECT_FAST" else self.preconfigured_available
        self.background_button.setEnabled(not busy and direct and available and not faulted
                                          and not unresolved and self.owner is not None)
        self.detail_button.setEnabled(bool(self.details))
        self.copy_button.setEnabled(bool(self.diagnostic_text.toPlainText()))
        self.folder_button.setEnabled(bool(self.last_folder and self.last_folder.is_dir()))
        self.archive_button.setEnabled(bool(self.last_diagnostic and self.last_diagnostic.is_file()))
        self.recover_button.setEnabled(not busy and unresolved and self.working is not None)
        self.clock_profile.setEnabled(not busy and direct)
        self.exp_button.setEnabled(not busy and checked and bool(feature))
        for field in (self.mode,self.pol,self.dl,self.shutter,self.resume_button,self.maps_button):
            field.setEnabled(not busy and not faulted)
        ready=("Требуется восстановление" if unresolved or (faulted and self.owner._tracked) else
               "Сеанс завершен с ошибкой" if faulted else "Серия выполняется" if self.measuring else
               "Готов к измерениям" if matched else "Примените настройки" if checked or self.bound_backend else
               "Примените настройки или запустите измерение" if attached else "Укажите IPv4 и рабочий CFG")
        self.available.setText(ready)

    def update_matrix_label(self):
        if self.working is None:
            self.matrix_label.setText("Профиль не выбран")
        else:
            self.matrix_label.setText(f"1024 слова · {self.working.matrix.digest[:10]}")
            self.matrix_label.setToolTip("Выбранный рабочий образ. Побитовое чтение ASIC недоступно.")

    def choose_matrix(self):
        name,_=QFileDialog.getOpenFileName(self,"Штатный экспорт MGPDLab",str(ROOT),
                                          "Профили (*.cfg *.bin *.payload);;Все файлы (*)")
        if not name:
            return
        try:
            proposed=WorkingMatrix.load(name)
            n=sum(bool(word) for i,word in enumerate(proposed.matrix.words) if i%32<16)
            answer=QMessageBox.question(self,"Рабочий профиль",
                f"{Path(name).name}\n1024 слова, ненулевых слов НИИСИ {n} из 512.\n\n"
                "Использовать этот образ при записи и восстановлении матрицы? "
                "Совпадение с текущим состоянием матрицы ASIC не определялось.",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,QMessageBox.StandardButton.Cancel)
            if answer!=QMessageBox.StandardButton.Yes:
                return
            proposed.store(self.working_path)
        except (ValueError,OSError,RuntimeError) as error:
            self.message.setText(str(error))
            return
        self.working=proposed
        self.cfg_path=str(Path(name).resolve())
        self.saved.setValue("working_cfg_path",self.cfg_path)
        self.saved.sync()
        self.vendor_confirmation=None
        self.last_receipt=None
        self.legacy_stock=None
        self.update_matrix_label()
        if self.owner:
            self.submit(lambda:self.owner.adopt_matrix(proposed),self.display)
        else:
            self.update()

    def choose_vendor(self):
        path,_=QFileDialog.getOpenFileName(self,"Оригинальный MGPDLab",str(self.vendor_path or ROOT),
                                          "Приложения Windows (*.exe)")
        if not path:
            return
        try:
            self.vendor_path=str(executable(path))
        except (OSError,ValueError) as error:
            self.message.setText(str(error))
            return
        self.saved.setValue("mgpdlab_exe",self.vendor_path)
        self.saved.sync()
        self.vendor_button.setToolTip(self.vendor_path)
        self.vendor_confirmation=None

    def marker_path(self):
        if self.owner is not None and self.owner._marker is not None:
            return self.owner._marker
        try:
            ip=str(IPv4Address(self.ip.text().strip()))
        except ValueError:
            return None
        return Path.home()/".mgpd-direct-r02"/f"{ip}.unverified.json"

    def submit(self,call,success=None,*,interface=None):
        if self.future is not None:
            return
        self.operation_started=monotonic()
        self.campaign_path=None
        self.last_progress_utc=None
        run=DiagnosticRun(app_home(),profile=dict(version=VERSION,interface=interface or self.backend.currentData(),
                          mode=self.mode.currentData()),working=self.working,marker=self.marker_path(),
                          progress=lambda label:self.events.put(("stage",label)))
        if self.owner is not None:
            run.owners.append(self.owner)
        def work():
            with run.scope():
                try:
                    return call()
                except StopRequested:
                    raise
                except Exception as error:
                    try:
                        path,report=run.archive(error,ROOT)
                        error.check_diagnostics=report
                        self.events.put(("diagnostic",(path,report)))
                    except Exception as archive_error:
                        report=getattr(error,"check_diagnostics",None) or {}
                        report.update(operation=report.get("operation",run.stage),
                                      failed_condition=redact(error),expected="Штатное завершение операции",
                                      next_action=f"Ошибка экспорта диагностики: {redact(archive_error)}")
                        error.check_diagnostics=report
                    raise
        return super().submit(work,success)

    def save_diagnostic(self):
        if self.last_diagnostic is None or not self.last_diagnostic.is_file():
            return
        path,_=QFileDialog.getSaveFileName(self,"Сохранить архив диагностики",
                                          str(Path.home()/self.last_diagnostic.name),"Архив ZIP (*.zip)")
        if not path:
            return
        source=self.last_diagnostic
        target=Path(path)
        if source.resolve()==target.resolve():
            return
        self.submit(lambda:shutil.copyfile(source,target),
                    lambda saved:self.message.setText(f"Диагностика сохранена. {saved}"))

    def _connect_direct(self,owner):
        self.vendor_confirmation=None
        check_vendor_closed(self.vendor_path)
        return owner.connect()

    def _new_owner(self):
        self.save_preferences()
        return QuickOwner(ipv4=str(IPv4Address(self.ip.text().strip())),working=self.working,stop=self.stop_event,
                          selected_vendor=self.vendor_path,enable_stock_cfg=True)

    def connect_stand(self):
        name=self.backend.currentData()
        if name not in ("DIRECT_COMPAT","DIRECT_FAST"):
            self.bound_backend=name
            self.connection.setText("Локальная симуляция" if name=="SIMULATION" else "LEGACY · MGPDLab")
            self.chip.setText("C0FFEE02 (модель)" if name=="SIMULATION" else "C0FFEE02")
            self.acceptance.setText("Симуляция" if name=="SIMULATION" else "Проверка при запуске")
            if name=="LEGACY" and self.dl.value()==16 and self.pol.value()==0 and self.shutter.value()==10000:
                self.applied=self.request()
            self.update()
            return
        try:
            owner=self._new_owner()
        except ValueError as error:
            self.message.setText(str(error))
            return
        self.owner=owner
        self.clear_error()
        self.submit(lambda:self._connect_direct(owner),self.display)

    def remember_folder(self,path):
        if path is not None:
            self.last_folder=Path(path)
            self.saved.setValue("last_session_folder",str(self.last_folder))

    def display(self,state):
        self.connection.setText(f"Подключен · {state['server']} · адаптер 1")
        self.chip.setText(state["chip_id"])
        self.preconfigured_available=state.get("preconfigured_background_available",False)
        self.preconfigured_series_available=state.get("preconfigured_series_available",False)
        observed=state["status_icr"]
        self.fsm.setText(f"{state['fsm']} · ICR={observed['icr']} · FIFO={observed['buffers']} · "
                         f"INIT_COMPLETE={observed['init_complete']}")
        self.acceptance.setText(STATUS.get(state["checks"],"Не выполнена"))
        self.remember_folder(getattr(self.owner,"_out",None))
        if self.owner and self.working and not state["recovery_required"]:
            try:
                self.legacy_stock=self.owner.stock_reference()
            except SafetyError:
                self.legacy_stock=None
        message=f"Считано POL={state['pol']}, DL={state['dac_code_dl']}"
        if self.preconfigured_available:
            message+=". Доступен один фоновый кадр по текущему CFG."
        self.message.setText(message)

    def check_stand(self):
        fresh=self.owner is None
        if fresh:
            try:
                self.owner=self._new_owner()
            except ValueError as error:
                self.message.setText(str(error))
                return
        owner=self.owner
        self.stop_event.clear()
        self.clear_error()
        self.applied=None
        self.last_receipt=None
        self.details={}
        self.measuring=True
        self.acceptance.setText("Выполняется")
        def run():
            if fresh:
                self.events.put(("state",self._connect_direct(owner)))
            return dict(status="diagnostic",detail=owner.diagnose())
        def finished(report):
            self.details=report
            if report["status"]=="diagnostic":
                self.acceptance.setText("Диагностика завершена")
                self.message.setText("Подтверждены идентификатор, регистры и состояние ожидания.")
                self.remember_folder(report["detail"]["session_folder"])
                return
            self.acceptance.setText(STATUS[report["status"]])
            frames=report["steps"][-1].get("frames",0)
            self.message.setText(f"{STATUS[report['status']]} · {frames} кадров · {report['elapsed_s']:.1f} с")
            if report["status"]=="passed":
                self.last_receipt=owner.receipt()
                if (self.pol.value(),self.dl.value(),self.shutter.value(),self.clock_profile.currentData())==(0,16,10000,None) and owner._config is not None:
                    self.applied=DirectSetup(Controls(),BASE)
        self.submit(run,finished)

    def _submit_direct_operation(self, operation, success=None, *, apply=True, close_after=False):
        try:
            request=self.request()
            if not self.working:
                raise ValueError("Выберите рабочий CFG")
            fresh=self.owner is None
            owner=self._new_owner() if fresh else self.owner
        except (ValueError,SafetyError) as error:
            self.message.setText(str(error))
            self.measuring=False
            self.update()
            return
        self.owner=owner
        self.clear_error()
        self.stop_event.clear()
        self.measuring=True
        def run():
            if fresh:
                self.events.put(("state",self._connect_direct(owner)))
            if apply:
                owner.apply(request.controls,request.options)
            result=operation(owner,request)
            if close_after:
                owner.close()
            return result
        def done(result):
            if close_after:
                self.owner=self.bound_backend=self.applied=None
                self.preconfigured_available=self.preconfigured_series_available=False
                self.connection.setText("Отключен · профиль восстановлен")
                self.fsm.setText("-")
            else:
                self.applied=request if apply else None
                self.remember_folder(owner._out)
            if success:
                success(result)
        self.submit(run,done,interface=request.options.mode)

    def apply(self):
        if not self.backend.currentData().startswith("DIRECT"):
            if self.bound_backend=="LEGACY" and self.request().controls!=Controls():
                self.message.setText("Для LEGACY установите в MGPDLab POL=0, DL=16 и Auto 10000 мкс.")
                return
            return super().apply()
        self._submit_direct_operation(lambda owner,request:owner.status(),
            lambda state:self.message.setText("Рабочий CFG и настройки применены. "
                                             f"POL={state['pol']}, DL={state['dac_code_dl']}"))

    def check_coordinates(self):
        from .spatial import run_spatial, archive_session
        settings=self.settings
        def run(owner,request):
            report=run_spatial(owner,settings,request.controls,request.options,
                               lambda label:self.events.put(("stage",label)))
            return report,owner._out
        def done(data):
            report,folder=data
            # The owner has already restored and closed. All session files are stable.
            archive=archive_session(folder)
            self.last_diagnostic=archive
            self.saved.setValue("last_diagnostic",str(archive))
            self.remember_folder(folder)
            self.details=report
            verdict=report.get("analysis",{}).get("status",report["state"])
            self.message.setText(f"Проверка CFG: {verdict}. Архив: {archive.name}")
        self._submit_direct_operation(run,done,apply=False,close_after=True)

    def run_noise_experiment(self,kind):
        from .experimental_noise import run_clock_noise, run_dl_exposure, archive_experiment
        controls=self.request().controls
        if kind=="clock_noise":
            explanation=(f"16 опорных пикселей CD, DL={controls.dac_code_dl}, экспозиция {controls.shutter_us/1000:g} мс. "
                "SCLK/FCLK 1/5, 5/25, 10/50, 20/100 МГц и повтор 1/5. "
                "Высокие SCLK еще не проверены на стенде. При ошибке операция остановится, штатное восстановление может потребоваться.")
        else:
            explanation=("Шум CD на половине МИФИ: DL=16/63 и экспозиции 10/5/2 мс, "
                "GLOBAL 464-560, шаг 1, два повтора. Контроль инжекции 80 мВ при 10 мс. "
                "В этом временном тесте настройки DL и экспозиции из основных полей не используются.")
        if QMessageBox.question(self,"Временное испытание",explanation+"\nЗапустить?")!=QMessageBox.StandardButton.Yes:
            return
        operation=run_clock_noise if kind=="clock_noise" else run_dl_exposure
        settings=self.settings
        def run(owner,request):
            return operation(owner,settings,request.controls,lambda label:self.events.put(("stage",label)))
        def done(data):
            report,folder=data
            archive=archive_experiment(folder,kind)
            self.last_diagnostic=archive;self.saved.setValue("last_diagnostic",str(archive))
            self.remember_folder(folder);self.details=report
            self.message.setText(f"Временное испытание: {report['state']}; кадров {report['confirmed_frames']}. Архив: {archive.name}")
        self._submit_direct_operation(run,done,apply=False,close_after=True)

    def capture_scientific_direct(self,stimulus):
        from numpy import savez_compressed
        settings=self.settings
        def run(owner,request):
            cfg=replace(settings,exposure_s=request.controls.shutter_us/1e6,experimental_delta_tiles=False)
            limits=Limits()
            prepared=prepare(cfg,limits)
            mode=(cfg.single_comparator,cfg.nominal_bias_lsb)
            pixels=tuple(p for p in limits.pixels if p not in prepared["masked"])
            if not pixels:
                raise ValueError("После маски плохих пикселей выборка пуста")
            path=owner._out/("scientific_frame_"+fresh_id())
            path.mkdir()
            with owner.backend().open(prepared,cfg,limits) as stand:
                frame=stand.acquire(mode,prepared["upper"][mode[0]],(16,)*len(pixels),512,pixels,
                                    signal=stimulus,amplitude=0 if stimulus else None,tile=pixels if stimulus else ())
            savez_compressed(path/"frame.npz",pixels=pixels,count=frame.count,raw=frame.raw,flags=frame.flags)
            report=dict(comparator=mode[0],bias=mode[1],global_code=512,num=16,signal=stimulus,
                        actual_injections=frame.details.get("actual_injections"),details=frame.details)
            write_json(path/"frame.json",report)
            return report,path
        def done(data):
            report,path=data
            self.remember_folder(path)
            self.details=report
            self.message.setText("Научный кадр DIRECT сохранен. GLOBAL=512, NUM=16")
        self._submit_direct_operation(run,done)

    def capture_preconfigured(self):
        value,ok=QInputDialog.getItem(self,"Фон по текущему CFG",
            "MGPDLab должен быть закрыт после применения выбранного CFG. "
            "Операция получает один фоновый кадр без перезаписи матрицы. Выберите SCLK, МГц.",
            ("5","1"),0,False)
        if not ok:
            return
        self.stop_event.clear()
        self.clear_error()
        self.details={}
        self.measuring=True
        owner=self.owner
        fast=self.backend.currentData()=="DIRECT_FAST"
        def run():
            result=(capture_series(owner,1,int(value),fast_poll=True) if fast
                    else capture_background(owner,int(value)))
            return result,owner.status()
        def finish(data):
            result,state=data
            self.display(state)
            self.details=result
            self.acceptance.setText("Фоновый кадр получен")
            self.message.setText("Получен 1 фоновый кадр" if fast else
                                 f"Получен 1 фоновый кадр · {self.counts(result)}")
        self.submit(run,finish)

    def capture_direct_series(self):
        value,ok=QInputDialog.getText(self,"Серия DIRECT","Количество фоновых кадров")
        if not ok:
            return
        try:
            count=int(value)
        except ValueError:
            count=0
        if count<=0:
            self.message.setText("Укажите положительное целое число кадров.")
            return
        def run(owner,request):
            path=owner._out/("series_"+fresh_id()+".jsonl")
            from .diagnostics import WireJournal
            journal=WireJournal(path)
            received=0
            for i in range(count):
                if self.stop_event.is_set():break
                result=owner.control_frame()
                journal.append(dict(number=i+1,**result))
                received+=1
                self.events.put(("progress",("Фоновая серия DIRECT",received,count)))
            return dict(completed=received,requested=count,stopped=received<count,path=str(path))
        def done(result):
            self.details=result
            self.message.setText(f"Сохранено кадров {result['completed']} из {count}")
        self._submit_direct_operation(run,done)

    def legacy_backend(self, *, resume=None, ipv4=None):
        if not self.handoff("LEGACY"):
            raise StopRequested("Запуск LEGACY отменен")
        ip=ipv4 or str(IPv4Address(self.ip.text().strip()))
        cached=read_legacy_reference(ip,self.working)
        if resume is not None:
            content=read_json(Path(resume)/"metadata"/"campaign.json",{})
            cached=(content.get("hardware_profile") or {}).get("snapshot")
        if not cached or cached["ipv4"]!=ip or cached["matrix_sha256"]!=self.working.matrix.digest:
            raise RuntimeError("Для продолжения нужны исходный CFG и профиль LEGACY")
        return SnapshotLegacy(working=self.working,stock=cached,stop=self.stop_event)

    def submit_legacy(self,operation,success=None,*,resume=None):
        try:
            ip=str(IPv4Address(self.ip.text().strip()))
        except ValueError as error:
            self.measuring=False
            self.message.setText(str(error))
            self.update()
            return
        original=self.owner
        def run():
            if original:
                observe_owner(original)
                try:
                    original.close()
                finally:
                    self.events.put(("detach_on_error",None))
            backend=self.legacy_backend(resume=resume,ipv4=ip)
            self.events.put(("legacy_ready",None))
            return operation(backend)
        self.submit(run,success,interface="LEGACY")

    def write_legacy_cfg(self):
        path=app_home()/"cfg_commits"/fresh_id()
        self.clear_error()
        self.stop_event.clear()
        def run(backend):
            attach(path)
            return commit_working_cfg(backend.working,backend.stock,path)
        def done(data):
            self.details=data
            self.remember_folder(path)
            self.message.setText("MGPDLab подтвердил запись CFG. ASIC в SHUTTER_WAIT, FIFO пусты.")
        self.submit_legacy(run,done)

    def capture_legacy(self,stimulus):
        self.clear_error()
        self.stop_event.clear()
        self.measuring=True
        settings=replace(self.settings,exposure_s=.010,experimental_delta_tiles=False)
        path=app_home()/"legacy_frames"/fresh_id()
        def run(backend):
            attach(path)
            from numpy import savez_compressed
            limits=Limits()
            prepared=prepare(settings,limits)
            mode=(settings.single_comparator,settings.nominal_bias_lsb)
            pixels=tuple(p for p in limits.pixels if p not in prepared["masked"])
            if not pixels:
                raise RuntimeError("После маски плохих пикселей выборка пуста")
            with backend.open(prepared,settings,limits) as stand:
                frame=stand.acquire(mode,prepared["upper"][mode[0]],(16,)*len(pixels),512,pixels,
                                    signal=stimulus,amplitude=0 if stimulus else None,
                                    tile=pixels if stimulus else ())
            path.mkdir(parents=True,exist_ok=False)
            savez_compressed(path/"frame.npz",pixels=pixels,count=frame.count,raw=frame.raw,flags=frame.flags)
            record=dict(comparator=mode[0],bias=mode[1],global_code=512,num=16,signal=stimulus,
                        injection_nominal=1000 if stimulus else 0,hardware=backend.hardware_profile,
                        actual_injections=frame.details.get("actual_injections"))
            write_json(path/"frame.json",record)
            return record
        def finish(record):
            self.remember_folder(path)
            self.details=record
            self.message.setText("Кадр LEGACY с инжекцией сохранен." if stimulus else "Фоновый кадр LEGACY сохранен.")
        self.submit_legacy(run,finish)

    def speed_check(self):
        key=self.clock_profile.currentData()
        self.stop_event.clear()
        self.measuring=True
        self.applied=None
        self.details={}
        def done(result):
            self.details=result
            self.message.setText(STATUS[result["status"]]+f" · {LABELS[key]}")
            self.last_receipt=self.owner.receipt()
        self.submit(lambda:qualify(self.owner,key,self.settings,
                                   lambda row:self.events.put(("check",row))),done)

    def recover(self):
        marker=self.marker_path()
        try:
            saved=read_json(marker,{})
        except (OSError,ValueError) as error:
            self.message.setText(str(error))
            return
        local=saved.get("source")=="LEGACY_LOCAL" and bool(saved.get("kipix_before"))
        if local and not saved.get("recovery_cfg_dispatched"):
            self.recover_via_legacy(marker)
            return
        automatic=saved.get("source")=="preconfigured_background" and not saved.get("recovery_init_dispatched")
        if not automatic:
            confirmation=QMessageBox.question(self,"Восстановление стенда",
                "Подтвердите, что исходный рабочий CFG и настройки применены в MGPDLab, "
                "а все клиенты ПЛК закрыты. KPX проверит регистры и GPIO.",
                QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,QMessageBox.StandardButton.Cancel)
            if confirmation!=QMessageBox.StandardButton.Yes:
                return
        previous=self.owner
        try:
            owner=self._new_owner()
        except ValueError as error:
            self.message.setText(str(error))
            return
        self.clear_error()
        self.stop_event.clear()
        self.applied=None
        self.bound_backend=None
        self.backend.setCurrentIndex(self.backend.findData("DIRECT_COMPAT"))
        def run():
            if previous is not None:
                observe_owner(previous)
                if previous.failed:
                    previous._thread.join()
                else:
                    previous.close()
            self._connect_direct(owner)
            return owner.recover(automatic=automatic,progress=note)
        def done(state):
            self.display(state)
            self.message.setText("Рабочий профиль проверен. Можно продолжить измерения.")
        self.owner=owner
        self.submit(run,done)

    def recover_via_legacy(self,marker):
        previous=self.owner
        path=app_home()/"recoveries"/fresh_id()
        self.owner=self.bound_backend=self.applied=None
        self.backend.setCurrentIndex(self.backend.findData("LEGACY"))
        self.clear_error()
        self.stop_event.clear()
        def run():
            attach(path)
            if previous is not None:
                observe_owner(previous)
                if previous.failed:
                    previous._thread.join()
                else:
                    previous.close()
            if not self.handoff("LEGACY"):
                raise StopRequested("Восстановление LEGACY отменено")
            return recover_local_legacy(marker,self.working,path)
        def done(result):
            self.bound_backend="LEGACY"
            self.applied=self.request() if self.request().controls==Controls() else None
            self.connection.setText("LEGACY · MGPDLab")
            self.details=result
            self.remember_folder(path)
            self.message.setText("MGPDLab восстановил рабочий CFG. Можно продолжить кампанию.")
        self.submit(run,done)

    def clear_error(self):
        self.last_failure=None
        self.diagnostic_text.clear()
        self.diagnostic_text.hide()

    def show_error(self,report):
        self.last_failure=report
        self.details["error"]=report
        exchange=report.get("exchange",{})
        names={"empty":"пуст","full":"полон","nonempty":"непуст","contradictory":"противоречие"}
        fifo=", ".join(f"{key} {names.get(value,value)}" for key,value in report.get("fifo",{}).items())
        lines=[
            f"Операция: {report['operation']}",
            f"Последняя команда: {exchange.get('command','не отправлена')}",
            f"Ответ: {exchange.get('response','отсутствует')} ({exchange.get('response_bytes',0)} байт)",
            f"Ожидаемое эхо: {exchange.get('expected_echo','не определено')}",
            f"ICR: {report.get('icr','нет чтения')} | FSM: {report.get('fsm','нет чтения')} | "
            f"FIFO: {report.get('buffers','нет чтения')} | INIT_COMPLETE: {report.get('init_complete','нет чтения')}",
            f"Буферы: {fifo or 'нет подтвержденного чтения'}",
            f"OMR: {report.get('omr') or 'нет чтения'} | DCR: {report.get('dcr') or 'нет чтения'}",
            f"Получено кадров: {report.get('completed_frames',0)}",
            f"Ожидалось: {report['expected']}",
            f"Причина: {report['failed_condition']}",
            f"Действие: {report['next_action']}",
        ]
        if exchange.get("observed_cfg_echo_anomaly"):
            lines.append("Зафиксирована известная аномалия эха CFG. Состояние матрицы по ответу не установлено.")
        self.diagnostic_text.setPlainText("\n".join(lines))
        self.diagnostic_text.show()
        self.remember_folder(report.get("session_folder"))
        self.update()

    def copy_diagnostics(self):
        suffix="\n\n"+json.dumps(self.details,indent=2,ensure_ascii=False)
        QApplication.clipboard().setText(self.diagnostic_text.toPlainText()+suffix)
        self.message.setText("Диагностика скопирована")

    def open_session_folder(self):
        if self.last_folder and self.last_folder.is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.last_folder.resolve())))

    def show_details(self):
        dialog=QDialog(self)
        dialog.setWindowTitle("Результаты операций")
        dialog.resize(780,570)
        layout=QVBoxLayout(dialog)
        data=QPlainTextEdit()
        data.setReadOnly(True)
        data.setPlainText(json.dumps(self.details,indent=2,ensure_ascii=False))
        layout.addWidget(data)
        dialog.exec()

    @staticmethod
    def counts(row):
        return "  ".join(f"{key} {cell['positive']} пикс."
                         for key,cell in sorted(row.get("channels",{}).items()))

    def poll(self):
        while self._ui_ready:
            try:
                kind,row=self.events.get_nowait()
            except Empty:
                break
            if kind=="state":
                self.display(row)
            elif kind=="comparison_closed":
                self.connection.setText("Отключен")
            elif kind=="detach_on_error":
                self.owner=self.bound_backend=self.applied=None
                self.preconfigured_available=self.preconfigured_series_available=False
                self.connection.setText("Отключен")
            elif kind=="legacy_ready":
                self.backend.setCurrentIndex(self.backend.findData("LEGACY"))
                self.bound_backend="LEGACY"
                self.applied=self.request()
                self.connection.setText("LEGACY · MGPDLab")
                self.chip.setText("C0FFEE02")
            elif kind=="receipt":
                self.last_receipt=row
            elif kind=="stage":
                self.message.setText(row)
            elif kind=="diagnostic":
                self.last_diagnostic,report=row
                self.saved.setValue("last_diagnostic",str(self.last_diagnostic))
                if self.campaign_path is not None:
                    self.resume_from=self.campaign_path
                self.show_error(report)
            elif kind=="campaign_path":
                self.campaign_path=row
                self.remember_folder(row)
            elif kind=="handoff":
                name,response=row
                cfg=f"Рабочий CFG: {self.cfg_path or self.matrix_label.text()}."
                instructions={
                    "LEGACY":"Откройте MGPDLab для этого стенда. Установите SHUTTER Auto 10000 мкс, POL=0, DL=16. "
                             f"Оставьте MGPDLab открытым. {cfg}",
                    "LEGACY_SCIENCE":"Откройте MGPDLab для этого стенда. Установите Auto 10000 мкс, POL=0, DL=16, SCLK 1 МГц. "
                                     "Оставьте MGPDLab открытым. Настройки матрицы будут записаны через API.",
                    "LEGACY_FIXED":"Откройте MGPDLab для этого стенда. Установите SHUTTER Auto 10000 мкс, POL=0, DL=16, "
                                   "SCLK 5 МГц. Оставьте MGPDLab открытым.",
                    "DIRECT_FIXED":"MGPDLab подтвердил запись рабочего CFG и готовность счетчиков. "
                                    "Закройте MGPDLab и остальные клиенты ПЛК. Не выполняйте новых измерений.",
                }
                msg=instructions.get(name,"Закройте MGPDLab и другие клиенты PLC.")
                response.set_result(not self.stop_event.is_set() and QMessageBox.question(
                    self,f"Переключение на {name}",msg,
                    QMessageBox.StandardButton.Ok|QMessageBox.StandardButton.Cancel)==QMessageBox.StandardButton.Ok)
            elif kind=="progress":
                label,n,total=row
                if label.startswith("План сохранен."):
                    self.comparison_estimate=label.split(". ",1)[1]
                    self.details["comparison_plan"]=dict(frames=total,estimate=self.comparison_estimate)
                suffix=f" · {self.comparison_estimate}" if self.comparison_estimate and not label.startswith("План сохранен.") else ""
                self.message.setText(f"{label} · {n}/{total}{suffix}")
                self.detail_button.setEnabled(bool(self.details))
            else:
                status=STATUS[row["status"]]
                self.details.setdefault("steps",{})[row["operation"]]=row
                self.acceptance.setText(status)
                seconds=f" · {row['seconds']:.1f} с" if "seconds" in row else ""
                self.message.setText(f"{row['operation']} · {status}{seconds} · {self.counts(row)}")
                self.detail_button.setEnabled(True)
        future=self.future
        if future is not None and self.operation_started is not None:
            elapsed=int(monotonic()-self.operation_started)
            self.elapsed.setText(f"С начала операции {elapsed//60:d}:{elapsed%60:02d}")
        self.poll_campaign()
        super().poll()
        if self.owner and self.owner.failed:
            self.acceptance.setText("Ошибка")
            report=self.owner.diagnostics
            if report is not None and self.last_failure is None:
                self.show_error(report)
        elif future is not None and self.future is None and future.done():
            error=future.exception()
            if error is not None and not isinstance(error,StopRequested) and self.last_failure is None:
                report=getattr(error,"check_diagnostics",None)
                self.show_error(report or dict(operation="Управление стендом",failed_condition=str(error),
                    expected="Штатный ответ интерфейса",next_action="Проверьте выбранный профиль и состояние стенда."))

    def poll_campaign(self):
        if self.campaign_path is None or self.future is None or monotonic()-self.last_progress_read<1:
            return
        self.last_progress_read=monotonic()
        try:
            progress=read_json(self.campaign_path/"metadata"/"progress.json",{})
        except (OSError,ValueError):
            return
        if not progress or progress.get("utc")==self.last_progress_utc:
            return
        self.last_progress_utc=progress.get("utc")
        eta=progress.get("campaign_eta_s")
        if eta is None:
            eta=progress.get("eta_s")
            label="текущий скан"
        else:
            label="кампания"
        remaining=f" · осталось около {eta/60:.1f} мин ({label})" if eta is not None else ""
        self.message.setText(f"{progress['phase']} · {progress['comparator']}/{progress['bias_code']} "
                             f"· G={progress['global_code']} · {progress['committed']}/{progress['total']}{remaining}")

    def capture(self):
        if self.owner is None:
            super().capture()
            return
        def done(result):
            self.details=result
            self.message.setText(f"Контрольный кадр · {self.counts(result)}")
        self.submit(self.owner.control_frame,done)

    def handoff(self,name):
        if name in ("LEGACY","LEGACY_FIXED","LEGACY_SCIENCE"):
            note("LEGACY · подготовка штатного клиента")
            identity=start_vendor(self.vendor_path)
            key=(name,identity,self.cfg_path)
            if identity is not None and key==self.vendor_confirmation:
                return True
        else:
            self.vendor_confirmation=None
        response=Future()
        self.events.put(("handoff",(name,response)))
        accepted=response.result()
        if accepted and name in ("LEGACY","LEGACY_FIXED","LEGACY_SCIENCE") and self.vendor_path and identity is not None:
            confirmed=process_identity(executable(self.vendor_path))
            if confirmed is None or confirmed[0]!=identity[0]:
                raise SafetyError("Не подтвержден выбранный процесс MGPDLab")
            self.vendor_confirmation=(name,confirmed,self.cfg_path)
        if accepted and name.startswith("DIRECT"):
            check_vendor_closed(self.vendor_path)
        return accepted

    def open_comparison(self):
        dialog=QDialog(self)
        dialog.setWindowTitle("Сравнение интерфейсов")
        layout=QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"Стенд {self.ip.text()} · {self.matrix_label.text()}"))
        levels=QComboBox()
        levels.addItems(["QUICK","STANDARD","EXTENDED"])
        source=QComboBox()
        if self.working is not None:
            source.addItem("Стенд · полное научное сравнение LEGACY / DIRECT","full")
            source.addItem("Стенд · научный эталон через MGPDLab","reference")
            source.addItem("Стенд · сравнение фона при фиксированном CFG","fixed")
        source.addItem("Симуляция · изменения CFG, шум, инжекция и калибровка","synthetic")
        fast=QCheckBox("Добавить DIRECT_FAST с опросом ICR через 1 мс")
        fast.setChecked(True)
        summary=QLabel()
        summary.setWordWrap(True)
        try:
            previous=read_json(app_home()/"comparisons"/"performance_latest.json",{})
        except (ValueError,OSError):
            previous={}
        observation=previous.get("latest_fixed_comparison") or {}
        evidence={"id":observation.get("run_id"),"blocks":{
                  key:{"elapsed_ms":[t*1000 for t in row["times_s"]]}
                  for key,row in observation.get("blocks",{}).items()}} if observation else None
        resume_label=QLabel()
        resume_path=None
        full_resume_path=None
        def choose_full():
            nonlocal full_resume_path
            selected=QFileDialog.getExistingDirectory(dialog,"Незавершенное полное сравнение",
                                                        str(app_home()/"comparisons"))
            if not selected:return
            record=read_json(Path(selected)/"comparison.json",{})
            if (record.get("scope")!="full_physical_science" or record.get("state") not in ("running","interrupted")
                    or record.get("profile") not in ("QUICK","STANDARD","EXTENDED")):
                resume_label.setText("Укажите незавершенный каталог полного сравнения");return
            full_resume_path=Path(selected)
            source.setCurrentIndex(source.findData("full"))
            levels.setCurrentText(record["profile"])
            fast.setChecked("DIRECT_FAST" in record.get("comparison",[]))
            resume_label.setText("Продолжение: "+full_resume_path.name)
        def choose_reference():
            nonlocal resume_path
            selected=QFileDialog.getExistingDirectory(dialog,"Незавершенный эталон LEGACY",
                                                        str(app_home()/"science_references"))
            if not selected:
                return
            record=read_json(Path(selected)/"reference.json",{})
            if record.get("scope")!="legacy_reference" or record.get("profile") not in ("QUICK","STANDARD","EXTENDED"):
                resume_label.setText("Укажите каталог эталона LEGACY")
                return
            resume_path=Path(selected)
            source.setCurrentIndex(source.findData("reference"))
            levels.setCurrentText(record["profile"])
            resume_label.setText(resume_path.name)
        def preview(*_):
            if source.currentData()=="full":
                fast.setEnabled(True)
                summary.setText("Общий пилот, изменение GLOBAL/NUM/токов, шум, инжекция, S-кривые и Maj. "
                                "Одинаковые FCLK 100/5, SCLK 1 МГц. Это более длительный тест, чем проверка CFG. "
                                "При необходимости программа запросит переключение MGPDLab.")
                return
            if source.currentData()=="reference":
                fast.setEnabled(False)
                summary.setText("Пилот по фактическому отклику, два научных блока LEGACY и сокращенная "
                                "калибровка. Все измерения выполняются в одном сеансе MGPDLab.")
                return
            if source.currentData()=="synthetic":
                fast.setEnabled(False)
                summary.setText("Сравнение использует синтетические данные. Стенд не подключается.")
                return
            fast.setEnabled(True)
            plan=estimate(levels.currentText(),include_fast=fast.isChecked(),observation=evidence)
            summary.setText(f"{plan['exposures']} экспозиций · около {plan['seconds_low']:.0f}-"
                            f"{plan['seconds_high']:.0f} с для кадров. С одним долгим кадром около {plan['seconds_with_one_a2_tail']:.0f} с. Переключения, подготовка "
                            "и проверки регистров учитываются отдельно. Сравнение охватывает фон.")
        levels.currentTextChanged.connect(preview)
        source.currentIndexChanged.connect(preview)
        fast.toggled.connect(preview)
        layout.addWidget(source)
        layout.addWidget(levels)
        layout.addWidget(fast)
        layout.addWidget(summary)
        preview()
        actions=QHBoxLayout()
        reopen_full=self.button(actions,"Продолжить сравнение…",choose_full)
        reopen_full.setEnabled(self.working is not None)
        reopen=self.button(actions,"Продолжить эталон…",choose_reference)
        reopen.setEnabled(self.working is not None)
        layout.addWidget(resume_label)
        self.button(actions,"Запустить",dialog.accept)
        self.button(actions,"Отмена",dialog.reject)
        layout.addLayout(actions)
        if dialog.exec()!=QDialog.DialogCode.Accepted:
            return
        if source.currentData()=="full":
            self.run_full_comparison(levels.currentText(),fast.isChecked(),full_resume_path)
            return
        if source.currentData()=="reference":
            self.run_science_reference(levels.currentText(),resume_path)
            return
        if source.currentData()=="synthetic":
            self.run_simulated_comparison(levels.currentText())
            return
        try:
            ipv4=str(IPv4Address(self.ip.text().strip()))
        except ValueError as error:
            self.message.setText(str(error))
            return
        original=self.owner
        working=self.working
        profile=levels.currentText()
        include_fast=fast.isChecked()
        path=app_home()/"comparisons"/fresh_id()
        self.stop_event.clear()
        self.clear_error()
        self.details={}
        self.measuring=True
        self.applied=None
        self.connection.setText("Сравнение фона")
        def run():
            try:
                if original:
                    observe_owner(original)
                    original.close()
                return compare_fixed(path,ipv4=ipv4,working=working,stop=self.stop_event,
                         handoff=self.handoff,profile=profile,include_fast=include_fast,
                         owner_factory=lambda **opts:QuickOwner(**opts,selected_vendor=self.vendor_path),
                         progress=lambda *row:self.events.put(("progress",row)))
            finally:
                self.events.put(("comparison_closed",None))
        def complete(folder):
            self.remember_folder(folder)
            self.details=read_json(folder/"comparison.json",{})
            self.message.setText(f"Результаты сравнения фона сохранены. {folder}")
        self.owner=self.bound_backend=None
        self.submit(run,complete)

    def run_full_comparison(self,profile,include_fast,resume_path=None):
        from .full_comparison import PhysicalStudy, run_full_comparison
        try:
            ip=str(IPv4Address(self.ip.text().strip()))
        except ValueError as error:
            self.message.setText(str(error))
            return
        original=self.owner
        working=self.working
        vendor=self.vendor_path
        path=resume_path or app_home()/"comparisons"/fresh_id()
        self.clear_error()
        self.stop_event.clear()
        self.measuring=True
        self.applied=None
        self.owner=self.bound_backend=None
        def run():
            try:
                if original:
                    observe_owner(original)
                    original.close()
                if not self.handoff("LEGACY_SCIENCE"):
                    raise StopRequested("Сравнение отменено")
                stock=read_legacy_reference(ip,working)
                def legacy():
                    if not self.handoff("LEGACY_SCIENCE"):
                        raise StopRequested("Сравнение отменено")
                    return SnapshotLegacy(working=working,stock=stock,stop=self.stop_event)
                def handoff(name):
                    try:
                        check_vendor_closed(vendor)
                    except SafetyError:
                        if not self.handoff(name):raise StopRequested("Сравнение отменено")
                provider=PhysicalStudy(stock=stock,legacy=legacy,
                    direct=lambda:QuickOwner(ipv4=ip,working=working,stop=self.stop_event,
                                            selected_vendor=vendor,enable_stock_cfg=True),
                    handoff=handoff,stop=self.stop_event)
                return run_full_comparison(path,profile,provider,
                    lambda *row:self.events.put(("progress",row)),include_fast=include_fast,resume=resume_path is not None)
            finally:
                self.events.put(("comparison_closed",None))
        def done(report):
            self.remember_folder(path)
            self.message.setText(f"Полное сравнение сохранено. {report}")
        self.submit(run,done,interface="FULL_COMPARISON")

    def run_science_reference(self,profile,path=None):
        from .science_reference import run_reference
        path=path or app_home()/"science_references"/fresh_id()
        self.clear_error()
        self.stop_event.clear()
        self.measuring=True
        def run(backend):
            return run_reference(path,profile,backend,lambda *row:self.events.put(("progress",row)))
        def complete(report):
            self.remember_folder(path)
            self.message.setText(f"Научный эталон LEGACY сохранен. {report}")
        self.submit_legacy(run,complete)

    def run_simulated_comparison(self,profile):
        self.clear_error()
        self.stop_event.clear()
        self.measuring=True
        path=app_home()/"simulation_comparisons"/fresh_id()
        def run():
            from .science_reference import run_simulated_study
            return run_simulated_study(path,profile,self.stop_event,
                                       lambda *row:self.events.put(("progress",row)))
        def done(report):
            self.remember_folder(path)
            self.message.setText(f"Отчет симуляции сохранен. {report}")
        self.submit(run,done)

    def start(self):
        if self.backend.currentData()=="SIMULATION":
            super().start()
            return
        from calibration_campaign.campaign import execute
        from calibration_campaign.profiling import profile
        from run_calibration_campaign import launch_monitor
        mode=self.mode.currentData()
        resume=self.resume_from
        direct=self.backend.currentData().startswith("DIRECT")
        exposure=self.request().controls.shutter_us/1e6 if direct else .010
        settings=replace(self.settings,exposure_s=exposure,experimental_delta_tiles=False)
        self.stop_event.clear()
        self.clear_error()
        self.campaign_path=None
        self.measuring=True
        def monitor(path,root):
            attach(path)
            self.events.put(("campaign_path",path))
            if settings.enable_live_gui:
                launch_monitor(path,root)
        def run(backend):
            if resume is not None:
                attach(resume)
            if mode=="profiling":
                return profile(settings,backend=backend)
            return execute(mode,config=replace(settings,enable_live_gui=True),backend=backend,source_path=self.map_source,
                           resume_from=resume,monitor=monitor)
        def done(path):
            self.remember_folder(path)
            self.resume_from=None
            self.message.setText(f"Кампания завершена. {path}")
        if direct:
            self._submit_direct_operation(lambda owner,request:run(owner.backend()),done)
        else:
            self.submit_legacy(run,done,resume=resume)

    def disconnect(self):
        def done(result):
            self.owner=self.bound_backend=self.applied=None
            self.preconfigured_available=False
            self.preconfigured_series_available=False
            self.connection.setText("Отключен")
            self.chip.setText("-")
            self.fsm.setText("-")
            self.acceptance.setText("Не выполнена")
            self.message.setText(str(result))
            self.update()
        if self.owner:
            owner=self.owner
            def close():
                if owner.failed:
                    owner._thread.join()
                    return "Сеанс с ошибкой закрыт. Диагностика сохранена."
                try:
                    result=owner.close()
                except Exception:
                    self.events.put(("detach_on_error",None))
                    raise
                return ("Рабочий профиль восстановлен. Сеанс закрыт." if result and result["verified_working_profile"]
                        else "Диагностический сеанс закрыт.")
            self.submit(close,done)
        else:
            done("Сеанс закрыт.")


def launch():
    app=QApplication([sys.argv[0]])
    window=HardwareWindowV063()
    window.show()
    return app.exec()
