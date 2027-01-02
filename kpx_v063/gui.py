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
    QInputDialog, QLineEdit, QMessageBox, QPlainTextEdit, QPushButton, QVBoxLayout, QScrollArea, QTabWidget,
)

from calibration_campaign.direct_setup import DirectSetup
from calibration_campaign.hardware_gui import HardwareWindow
from calibration_campaign.interfaces import StopRequested, select_backend
from calibration_campaign.settings import Limits, ROOT, prepare, effective_bad_pixels, PIXELS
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
from .production import ProductionOwner, working_matrix, controls, STANDARD_FAST, STANDARD_COMPAT, production_options
from calibration_campaign.settings import Settings, CURRENTS, SPECS


STATUS={"not_run":"Не выполнено","running":"Выполняется","passed":"Успешно",
        "inconclusive":"Отклик не подтвержден","unconfirmed":"Не подтверждено",
        "stopped":"Остановлено","failed":"Ошибка"}


class HardwareWindowV063(HardwareWindow):
    def __init__(self):
        self._ui_ready=False
        cfg=Settings.from_user()
        cfg.validate()
        super().__init__(backend="DIRECT_FAST",setup=DirectSetup(controls(cfg),production_options(cfg)[1]),settings=cfg)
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
        self.masked_pixels=effective_bad_pixels(cfg)
        self.working=working_matrix(self.masked_pixels)
        self.working_path=app_home()/"standard_matrix_v75c.json"
        self.cfg_path=None
        for button in (self.choose_work,self.wizard,self.confirm,self.save_button):
            button.hide()
        fast_index=self.backend.findData("DIRECT_FAST")
        self.backend.setItemText(fast_index,"DIRECT_FAST")
        self.backend.removeItem(self.backend.findData("LEGACY"))
        self.backend.setCurrentIndex(self.backend.findData("DIRECT_FAST"))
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
        self.matrix_button.hide(); self.matrix_label.hide()
        self.vendor_button.hide()
        for key,field,default in (("pol",self.pol,0),("dl",self.dl,controls(self.settings).dac_code_dl),("shutter",self.shutter,self.settings.exposure_us)):
            field.setValue(default)
            field.valueChanged.connect(self.save_preferences)
        self.ip.editingFinished.connect(self.save_preferences)
        self.backend.currentIndexChanged.connect(self.save_preferences)
        form.removeRow(self.clocks)
        for index in reversed(range(form.rowCount())):
            label=form.itemAt(index,form.ItemRole.LabelRole)
            if label and label.widget().text()=="Ускорения":
                form.removeRow(index)
        form.labelForField(self.shutter).setText("SHUTTER сигнал, мкс (шум 2000)")
        self.clock_profile=QComboBox()
        self.clock_profile.addItem("SCLK/FCLK 10/50 МГц (основной)", (10,50))
        self.clock_profile.addItem("SCLK/FCLK 5/25 МГц (резервный)", (5,25))
        self.clock_profile.setCurrentIndex(0 if self.settings.clock_sclk_mhz==10 else 1)
        self.scope_comps=QComboBox()
        for subset in (tuple(SPECS),("CMP_B",),("CMP_C",),("CMP_D",),("CMP_B","CMP_C"),("CMP_B","CMP_D"),("CMP_C","CMP_D")):
            self.scope_comps.addItem(", ".join(subset),subset)
        self.scope_comps.setCurrentIndex(max(0,self.scope_comps.findData(self.settings.comparators)))
        self.scope_currents=QLineEdit(",".join(map(str,self.settings.current_codes)))
        self.scope_currents.setToolTip("Целые коды тока 100..600 через запятую, например 150,250,350. Один код для фиксированного тока. Для промежуточных кодов параметры моделей интерполируются.")
        self.model_mode=QComboBox()
        for name,value in (("REPLAY: эмуляция по первичным данным","replay"),("LIVE: прямые измерения","live"),("BOTH: оба режима","both")):
            self.model_mode.addItem(name,value)
        self.model_mode.setCurrentIndex(self.model_mode.findData(self.settings.model_mode))
        self.measurement_mode=QComboBox()
        for lbl,val in (("Адаптивный (проверенный v05)","adaptive"),("Ограниченная сетка","bounded"),("Строгая полная сетка","strict")):
            self.measurement_mode.addItem(lbl,val)
        self.measurement_mode.setCurrentIndex(self.measurement_mode.findData(self.settings.measurement_profile))
        self.monitor_auto=QCheckBox("Автоматически открывать монитор")
        self.monitor_auto.setChecked(self.settings.enable_live_gui)
        self.clear_maps_button=QPushButton("Новые карты / сброс источника")
        self.clear_maps_button.clicked.connect(self.clear_map_source)
        self.reference_policy=QComboBox()
        for name,value in (("Новый эталон","refresh"),("Использовать совместимый эталон","reuse"),("Только существующий совместимый","require")):
            self.reference_policy.addItem(name,value)
        self.reference_policy.setCurrentIndex(self.reference_policy.findData(self.settings.reference_policy))
        self.joint_check=QCheckBox("Общий базовый порог и проверка целого канала")
        self.joint_check.setChecked(self.settings.joint_calibration)
        self.joint_check.setToolTip("Выбирает одну цель для всех выбранных компараторов и адресов по максимальному числу каналов в допуске. Проверяет совместно установленные NUM; рабочие окна отдельно.")
        self.joint_signal=QCheckBox("S-кривые на совместной карте NUM")
        self.joint_signal.setChecked(self.settings.joint_signal_verification)
        self.joint_signal.setToolTip("Дополнительная сигнальная проверка общей карты в ALLINCLUSIVE. Увеличивает число измерений.")
        self.joint_target=QLineEdit("" if self.settings.joint_target_mv is None else str(self.settings.joint_target_mv))
        self.joint_target.setPlaceholderText("Автоматически")
        self.joint_target.setToolTip("Общий эффективный порог, мВ. Пустое поле: автоматический выбор. Допуск в calibration_campaign_config.py.")
        self.sample=QLineEdit(self.settings.sample_id)
        self.sample_chip=QLineEdit(self.settings.chip_id)
        self.maps_reuse=QCheckBox("Автоматически искать совместимые сохраненные карты")
        self.maps_reuse.setChecked(self.settings.reuse_saved_maps)
        self.sensor=QLineEdit(self.settings.sensor_material)
        self.sensor_bias=QLineEdit("" if self.settings.sensor_bias_v is None else str(self.settings.sensor_bias_v))
        self.temperature=QLineEdit("" if self.settings.temperature_c is None else str(self.settings.temperature_c))
        for title,field in (("Компараторы",self.scope_comps),("Коды тока",self.scope_currents),("Методы",self.model_mode),
                            ("Научный профиль",self.measurement_mode),("Совместная калибровка",self.joint_check),("Общий порог, мВ",self.joint_target),("Совместный сигнал",self.joint_signal),("Полный эталон",self.reference_policy),("Карты",self.maps_reuse),("Источник карт",self.clear_maps_button),("Монитор",self.monitor_auto),("Микросхема",self.sample_chip),("Образец",self.sample),("Сенсор",self.sensor),
                            ("Смещение сенсора, В (если известно)",self.sensor_bias),("Температура, °C (если известна)",self.temperature)):
            form.addRow(title,field)
        self.maps_reuse.toggled.connect(self.update)
        self.joint_check.toggled.connect(self.update)
        self.joint_target.textChanged.connect(self.update)
        self.mask_button=QPushButton()
        self.mask_button.setToolTip("Выбор целых пикселей до подключения или запуска. Для изменения отключите текущий сеанс.")
        self.mask_button.clicked.connect(self.edit_mask)
        form.addRow("Маска матрицы",self.mask_button)
        self.refresh_mask()
        self.plan_label=QLabel()
        form.addRow("План кампании",self.plan_label)
        for field in (self.pol,self.dl,self.shutter):
            form.labelForField(field).hide()
            field.hide()
        for field in (self.scope_comps,self.model_mode,self.measurement_mode,self.reference_policy,self.mode):
            field.currentIndexChanged.connect(self.update)
        for field in (self.scope_currents,self.sample,self.sample_chip,self.sensor,self.sensor_bias,self.temperature):
            field.textChanged.connect(self.update)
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
        self.folder_button=self.button(log_actions,"Открыть диагностику",self.open_session_folder)
        self.monitor_button=self.button(log_actions,"Открыть монитор",self.open_monitor)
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
        for button in (self.background_button,self.compare_button,self.recover_button,
                       self.legacy_dark_button,self.legacy_injection_button,self.legacy_cfg_button,self.series_button,self.direct_injection_button,self.direct_dark_button):
            button.hide()
        self.compatibility_notice=QLabel(CFG_RISK)
        self.compatibility_notice.setWordWrap(True)
        self.compatibility_notice.hide()
        self.spatial_button.hide()
        self.acceptance.hide()
        summary.labelForField(self.acceptance).hide()
        self.check_button.hide()
        layout.insertWidget(layout.indexOf(self.message),self.compatibility_notice)
        self.diagnostic_text=QPlainTextEdit()
        self.diagnostic_text.setReadOnly(True)
        self.diagnostic_text.setFixedHeight(155)
        self.diagnostic_text.hide()
        layout.addWidget(self.diagnostic_text)
        layout.addStretch()
        body=self.takeCentralWidget()
        scroll=QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        from .csa_gui import CsaTab
        from .paper_gui import PaperTab
        tabs=QTabWidget()
        tabs.addTab(scroll,"Компараторы")
        self.csa_tab=CsaTab(self)
        tabs.addTab(self.csa_tab,"ЗЧУ")
        self.paper_tab=PaperTab(self)
        tabs.addTab(self.paper_tab,"Верификация научных методик")
        self.setCentralWidget(tabs)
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

    def refresh_mask(self):
        self.mask_button.setText(f"Маскирование: {len(self.masked_pixels)} исключено, {len(PIXELS)-len(self.masked_pixels)} активно")

    def edit_mask(self):
        from .mask_gui import MaskDialog
        if self.future is not None or self.owner is not None or self.bound_backend is not None:
            self.message.setText("Отключите текущий сеанс перед изменением маски.")
            return
        dialog=MaskDialog(self,self.masked_pixels)
        if dialog.exec()==QDialog.DialogCode.Accepted:
            new=dialog.result_mask()
            if new!=self.masked_pixels:
                self.masked_pixels=new
                self.working=working_matrix(new)
                self.resume_from=None
                self.map_source=None
                self.applied=None
                self.refresh_mask()
                self.message.setText("Маска обновлена. Изменение выборки требует совместимого эталона и новых карт.")
                self.update()

    def selected_settings(self):
        if not hasattr(self,"scope_comps"):
            return self.settings
        s,f=self.clock_profile.currentData()
        currents=tuple(int(x.strip()) for x in self.scope_currents.text().split(",") if x.strip())
        cfg=replace(self.settings,masked_pixels=self.masked_pixels,clock_sclk_mhz=s,clock_fclk_mhz=f,comparators=tuple(self.scope_comps.currentData()),
                    current_codes=currents,model_mode=self.model_mode.currentData(),reference_policy=self.reference_policy.currentData(),
                    joint_calibration=self.joint_check.isChecked(),joint_signal_verification=self.joint_signal.isChecked(),
                    joint_target_mv=float(self.joint_target.text().strip()) if self.joint_target.text().strip() else None,
                    measurement_profile=self.measurement_mode.currentData(),enable_live_gui=self.monitor_auto.isChecked(),
                    sample_id=self.sample.text().strip(),chip_id=self.sample_chip.text().strip(),reuse_saved_maps=self.maps_reuse.isChecked(),sensor_material=self.sensor.text().strip(),
                    sensor_bias_v=float(self.sensor_bias.text()) if self.sensor_bias.text().strip() else None,
                    temperature_c=float(self.temperature.text()) if self.temperature.text().strip() else None)
        cfg.validate()
        return cfg

    def qualification_key(self):
        cfg=self.selected_settings()
        return (self.ip.text().strip(),self.backend.currentData(),cfg.clock_sclk_mhz,cfg.clock_fclk_mhz,
                cfg.exposure_us,cfg.noise_exposure_us,cfg.chip_id,cfg.sample_id,cfg.sensor_material,cfg.sensor_bias_v,cfg.temperature_c)

    def request(self):
        cfg=self.selected_settings()
        compat,fast=production_options(cfg)
        return DirectSetup(controls(cfg),compat if self.backend.currentData()=="DIRECT_COMPAT" else fast)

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
        unresolved=False  # new owner verifies physical idle before automatic standard initialization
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
        if wanted is not None:
            cfg=self.selected_settings()
            n=len(cfg.comparators)*len(cfg.current_codes)
            s=len(cfg.comparators) if len(cfg.current_codes)>1 else 0
            counts={"allinclusive":5*n+s,"fast":2*n+s,"full_all":n,"full_single":n,
                    "statistical":3*n,"neural":3*n,"scurves":n,"verification":n}
            if cfg.joint_calibration and len(cfg.comparators)>1:
                for name in ("allinclusive","fast","statistical","neural"):
                    counts[name]+=len(cfg.current_codes)
            self.plan_label.setText(f"{counts.get(self.mode.currentData(),'переменный')} этапов; {n} режимов" if self.mode.currentData()!="profiling" else "Диагностический профиль")
        else:
            self.plan_label.setText("Проверьте параметры")
        scientific_ready=matched if name=="SIMULATION" else direct_ready if direct else legacy_ready
        self.start_button.setText("Запустить научный тест")
        self.start_button.setEnabled(not busy and scientific_ready and not faulted and not unresolved)
        self.spatial_button.setEnabled(not busy and direct_ready)
        self.direct_injection_button.setEnabled(not busy and direct_ready)
        self.direct_dark_button.setEnabled(not busy and direct_ready)
        self.compatibility_notice.hide()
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
        self.folder_button.setEnabled(bool(self.campaign_path or (self.last_folder and self.last_folder.is_dir()) or (self.owner and getattr(self.owner,"_out",None))))
        self.monitor_button.setEnabled(bool(self.campaign_path or self.last_folder))
        self.archive_button.setEnabled(bool(self.last_diagnostic and self.last_diagnostic.is_file()))
        self.recover_button.setEnabled(not busy and unresolved and self.working is not None)
        self.mask_button.setEnabled(not busy and not attached)
        self.clock_profile.setEnabled(not busy and not attached)
        for field in (self.scope_comps,self.scope_currents,self.model_mode,self.measurement_mode,self.reference_policy,self.sample,self.sample_chip,self.sensor,self.sensor_bias,self.temperature,self.maps_reuse,self.monitor_auto,self.clear_maps_button,self.joint_check,self.joint_target,self.joint_signal):
            field.setEnabled(not busy and not attached)
        self.exp_button.setEnabled(not busy and checked and bool(feature))
        for field in (self.mode,self.pol,self.dl,self.shutter,self.resume_button,self.maps_button):
            field.setEnabled(not busy and not faulted)
        for field in (self.pol,self.dl,self.shutter):
            field.setEnabled(False)
        ready=("Сбой: отключите сеанс; при новом подключении проверяется FSM" if faulted else
               "Сеанс завершен с ошибкой" if faulted else "Серия выполняется" if self.measuring else
               "Готов к измерениям" if matched else "Готов к запуску; настройки применяются автоматически" if direct_ready else
               "Примените настройки или запустите измерение" if attached else "Укажите IPv4 ПЛК")
        self.available.setText(ready)
        if hasattr(self,"csa_tab"):
            self.csa_tab.refresh_state()
        if hasattr(self,"paper_tab"):
            self.paper_tab.refresh_state()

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

    def submit(self,call,success=None,*,interface=None,archive_success=True):
        if self.future is not None:
            return
        self.operation_started=monotonic()
        self.last_diagnostic=None
        self.saved.remove("last_diagnostic")
        self.campaign_path=None
        self.last_progress_utc=None
        run=DiagnosticRun(app_home(),profile=dict(version=VERSION,interface=interface or self.backend.currentData(),
                          mode=self.csa_tab.preset.currentText() if hasattr(self,"csa_tab") and self.csa_tab.active else self.mode.currentData()),working=self.working,marker=self.marker_path(),
                          progress=lambda label:self.events.put(("stage",label)))
        if self.owner is not None:
            run.owners.append(self.owner)
        def work():
            with run.scope():
                try:
                    result=call()
                    if archive_success:
                        try:
                            path,report=run.archive(None,ROOT)
                            self.events.put(("diagnostic_success",(path,report)))
                        except Exception as e:
                            self.events.put(("stage",f"Операция завершена, ошибка экспорта: {redact(e)}"))
                    return result
                except StopRequested as error:
                    try:
                        path,report=run.archive(error,ROOT)
                        self.events.put(("diagnostic_success",(path,report)))
                    except Exception as exc:
                        self.events.put(("stage",f"Ошибка архива остановки: {redact(exc)}"))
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
                    lambda saved:self.message.setText(f"Диагностика сохранена. {saved}"),archive_success=False)

    def _connect_direct(self,owner):
        self.vendor_confirmation=None
        check_vendor_closed(self.vendor_path)
        return owner.connect()

    def _new_owner(self):
        self.save_preferences()
        return ProductionOwner(ipv4=str(IPv4Address(self.ip.text().strip())),stop=self.stop_event,selected_vendor=self.vendor_path,settings=self.selected_settings())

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
        self.preconfigured_available=False
        self.preconfigured_series_available=False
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

    def _submit_direct_operation(self, operation, success=None, *, apply=True, close_after=False, recover=None,settings_override=None):
        try:
            if settings_override is not None:
                if self.owner is not None or self.bound_backend is not None:
                    raise ValueError("Закройте предыдущий сеанс перед тестом ЗЧУ")
                cfg=settings_override
                compat,fast=production_options(cfg)
                request=DirectSetup(controls(cfg),compat if self.backend.currentData()=="DIRECT_COMPAT" else fast)
            else:
                request=self.request()
            if not self.working:
                raise ValueError("Не удалось сформировать стандартную матрицу")
            fresh=self.owner is None
            owner=(ProductionOwner(ipv4=str(IPv4Address(self.ip.text().strip())),stop=self.stop_event,
                   selected_vendor=self.vendor_path,settings=settings_override) if settings_override is not None
                   else self._new_owner() if fresh else self.owner)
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
            nonlocal owner
            if fresh:
                self.events.put(("state",self._connect_direct(owner)))
            if apply:
                owner.apply(request.controls,request.options)
            try:
                result=operation(owner,request)
            except TimeoutError as error:
                # A new TCP session, not a resend on a desynchronized socket.
                # A fresh physical idle/GPIO/register gate in ProductionOwner
                # is still mandatory, and scientific resume pins the same DB.
                lost=getattr(error,"campaign_lost_shot",{}) or {}
                known_no_exposure=(lost.get("upo_acquisition_attempt_count")==0 and
                                   lost.get("attempt_id") is None)
                if (recover is None or not recover() or self.stop_event.is_set() or
                        not owner.failed or not known_no_exposure):
                    raise
                old=owner
                from kpx_v063.diagnostics import note
                note("V9: тайм-аут до экспозиции; одна попытка нового сеанса с проверкой idle")
                try:
                    old.close()
                except Exception:
                    if not old.failed: raise
                import time
                time.sleep(1.0)
                if self.stop_event.is_set(): raise
                owner=ProductionOwner(ipv4=old.ipv4,stop=self.stop_event,logs=old.logs,
                    leases=old.leases,selected_vendor=old.selected_vendor,settings=old.settings)
                self.owner=owner
                self.events.put(("state",self._connect_direct(owner)))
                owner.apply(request.controls,request.options)
                result=operation(owner,request)
            if close_after:
                owner.close()
            return result
        def done(result):
            if close_after:
                self.owner=self.bound_backend=self.applied=None
                self.preconfigured_available=self.preconfigured_series_available=False
                self.connection.setText("Отключен · стандарт установлен")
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
            lambda state:self.message.setText("Стандартные настройки применены. "
                                             f"POL={state['pol']}, DL={state['dac_code_dl']}"))

    def check_coordinates(self):
        from .spatial import run_spatial, archive_session
        settings=self.selected_settings()
        def run(owner,request):
            owner.apply(request.controls,request.options)
            frame=owner.control_frame()
            report=run_spatial(owner,settings,request.controls,request.options,
                               lambda label:self.events.put(("stage",label)))
            report["control_frame"]=frame
            write_json(owner._out/"v8_acceptance.json",report)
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
            channels=report.get("control_frame",{}).get("channels",{})
            passed=(verdict=="functional_match" and report.get("restored") and report.get("state")=="complete"
                    and len(channels)==3 and all(c["bytes"]>0 and c["invalid"]==0 for c in channels.values()))
            self.acceptance.setText("Успешно" if passed else "Не пройдена")
            self.message.setText(f"Приемка: {'успешно' if passed else verdict}. Архив: {archive.name}")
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
        self.message.setText("Отключите сеанс. При новом подключении DIRECT проверит FSM и установит стандартные параметры.")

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
        folder=getattr(self.owner,"_out",None) or self.campaign_path or self.last_folder
        if folder and Path(folder).is_dir():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(Path(folder).resolve())))

    def clear_map_source(self):
        self.map_source=None
        self.maps_reuse.setChecked(False)
        self.message.setText("Карты будут рассчитаны заново")

    def open_monitor(self):
        from run_calibration_campaign import launch_monitor
        path=self.campaign_path or self.last_folder
        if not path or not (Path(path)/"metadata"/"campaign.json").is_file():
            path=QFileDialog.getExistingDirectory(self,"Выберите каталог кампании")
        if path and (Path(path)/"metadata"/"campaign.json").is_file():
            path=Path(path)
            if read_json(path/"metadata"/"campaign.json",{}).get("mode")=="paper_validation":
                self.paper_tab.path=path;self.centralWidget().setCurrentWidget(self.paper_tab);self.paper_tab.poll()
            else:launch_monitor(path,path.parent.parent)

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
            elif kind=="diagnostic_success":
                self.last_diagnostic,report=row
                self.saved.setValue("last_diagnostic",str(self.last_diagnostic))
            elif kind=="diagnostic":
                self.last_diagnostic,report=row
                self.saved.setValue("last_diagnostic",str(self.last_diagnostic))
                if self.campaign_path is not None:
                    self.resume_from=self.campaign_path
                self.show_error(report)
            elif kind=="campaign_path":
                self.campaign_path=row
                if hasattr(self,"csa_tab") and self.csa_tab.active:
                    self.csa_tab.path=row
                if hasattr(self,"paper_tab") and self.paper_tab.active:
                    self.paper_tab.path=row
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
        label_text=f"{progress['phase']} · {progress['comparator']}/{progress['bias_code']} · G={progress['global_code']} · {progress['committed']}/{progress['total']}{remaining}"
        if "completed_stages" in progress and "gain" in progress:
            label_text+=f" · GAIN={progress.get('gain')} · RES_FB={(progress.get('csa_fields') or {}).get('DAC_CSA_RES_FB')} · этапы {progress['completed_stages']}/{progress['total_stages']}"
        self.message.setText(label_text)
        if hasattr(self,"csa_tab") and self.csa_tab.active:
            self.csa_tab.status.setText(label_text)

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
        self.message.setText("Историческое сравнение LEGACY завершено. В v7.6c используются постоянные частоты DIRECT.")

    def pick_resume(self):
        item=self.choose_campaign("Кампания V10.5 для продолжения")
        if not item: return
        folder,doc=item
        cfg=doc.get("config",{})
        if doc.get("software_version")!="v10.5" or not cfg.get("version8"):
            self.message.setText("Кампании прежних версий: продолжайте исходным релизом, V10.5 только для анализа.")
            return
        if self.owner is not None:
            self.message.setText("Отключите текущий сеанс перед выбором кампании.")
            return
        if (cfg.get("exposure_s"),cfg.get("noise_exposure_s"))!=(self.settings.exposure_s,self.settings.noise_exposure_s):
            self.message.setText("Экспозиции отличаются: восстановите настройки в calibration_campaign_config.py и перезапустите V10.5.")
            return
        from comparator_characterization.pixel_masks import normalize_bad_pixel_map
        self.masked_pixels=normalize_bad_pixel_map(doc.get("masked",[]))
        self.working=working_matrix(self.masked_pixels)
        self.refresh_mask()
        self.resume_from=folder
        self.mode.setCurrentIndex(self.mode.findData(doc["mode"]))
        self.clock_profile.setCurrentIndex(0 if cfg.get("clock_sclk_mhz")==10 else 1)
        self.scope_comps.setCurrentIndex(max(0,self.scope_comps.findData(tuple(cfg.get("comparators",SPECS)))))
        self.scope_currents.setText(",".join(map(str,cfg.get("current_codes",(300,)))))
        self.joint_check.setChecked(cfg.get("joint_calibration",False))
        self.joint_signal.setChecked(cfg.get("joint_signal_verification",False))
        self.joint_target.setText("" if cfg.get("joint_target_mv") is None else str(cfg["joint_target_mv"]))
        self.model_mode.setCurrentIndex(self.model_mode.findData(cfg.get("model_mode","replay")))
        self.measurement_mode.setCurrentIndex(self.measurement_mode.findData(cfg.get("measurement_profile","adaptive")))
        self.reference_policy.setCurrentIndex(self.reference_policy.findData(cfg.get("reference_policy","refresh")))
        self.sample.setText(cfg.get("sample_id","unspecified"))
        self.sample_chip.setText(cfg.get("chip_id",self.settings.chip_id))
        self.sensor.setText(cfg.get("sensor_material","none"))
        self.sensor_bias.setText("" if cfg.get("sensor_bias_v") is None else str(cfg["sensor_bias_v"]))
        self.temperature.setText("" if cfg.get("temperature_c") is None else str(cfg["temperature_c"]))
        self.maps_reuse.setChecked(bool(cfg.get("reuse_saved_maps",False)))
        self.message.setText(f"Продолжение кампании {folder.name}. Настройки будут восстановлены при запуске.")
        self.update()

    def resume_preflight(self,settings,folder):
        from EO_cfg import DEFAULT_FIELD_VALUES,DAC_code_DL
        from pixel_matrix import PX_DEFAULT_FIELD_VALUES
        doc=read_json(Path(folder)/"metadata"/"campaign.json",{})
        if doc.get("software_version")!="v10.5":
            raise ValueError("Продолжение кампании прежней версии запрещено")
        saved=doc.get("config",{})
        if {tuple(p) for p in doc.get("masked",[])} != set(effective_bad_pixels(settings)):
            raise ValueError("Маска отличается от исходной кампании")
        from dataclasses import asdict
        now=asdict(settings)
        fields=("version8","clock_sclk_mhz","clock_fclk_mhz","model_mode","comparators","current_codes","chip_id",
                  "sample_id","sensor_material","sensor_bias_v","temperature_c","exposure_s","noise_exposure_s",
                  "reference_policy","reuse_saved_maps","measurement_profile","joint_calibration","joint_target_mv",
                  "joint_tolerance_mv","joint_signal_verification","scurve_quality_repeats",
                  "scurve_repeat_order","scurve_fifo_reuse","noise_start_policy")
        for field in fields:
            v=now[field]
            if isinstance(v,tuple): v=list(v)
            if saved.get(field)!=v:
                raise ValueError("Параметры продолжения отличаются: "+field)
        hw=doc.get("hardware_profile") or {}
        if hw and (hw.get("dac_code_dl")!=DAC_code_DL or hw.get("standard_fields")!=dict(DEFAULT_FIELD_VALUES)
                   or hw.get("pixel_fields")!=dict(PX_DEFAULT_FIELD_VALUES)):
            raise ValueError("Аналоговая/матричная конфигурация отличается от исходной кампании")

    def start(self):
        if self.backend.currentData()=="SIMULATION":
            self.settings=self.selected_settings()
            super().start()
            return
        from calibration_campaign.campaign import execute
        from calibration_campaign.profiling import profile
        from run_calibration_campaign import launch_monitor
        mode=self.mode.currentData()
        resume=self.resume_from
        direct=self.backend.currentData().startswith("DIRECT")
        exposure=self.request().controls.shutter_us/1e6 if direct else .010
        settings=replace(self.selected_settings(),exposure_s=exposure,experimental_delta_tiles=False)
        if resume is not None:
            try:
                self.resume_preflight(settings,resume)
            except ValueError as exc:
                self.message.setText(str(exc))
                return
        self.stop_event.clear()
        self.clear_error()
        self.campaign_path=None
        self.measuring=True
        resume_state={"path":resume,"opened":False}
        def monitor(path,root):
            resume_state["path"]=path
            attach(path)
            self.events.put(("campaign_path",path))
            if settings.enable_live_gui and not resume_state["opened"]:
                launch_monitor(path,root)
                resume_state["opened"]=True
        def run(backend):
            if resume_state["path"] is not None:
                attach(resume_state["path"])
            if mode=="profiling":
                return profile(settings,backend=backend)
            return execute(mode,config=replace(settings,enable_live_gui=True),backend=backend,source_path=self.map_source,
                           resume_from=resume_state["path"],monitor=monitor)
        def done(path):
            self.remember_folder(path)
            self.resume_from=None
            self.message.setText(f"Кампания завершена. {path}")
        if direct:
            self._submit_direct_operation(lambda owner,request:run(owner.backend()),done,
                recover=lambda: settings.auto_idle_recovery and mode!="profiling" and resume_state["path"] is not None)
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
                return ("Стандартный профиль установлен. Сеанс закрыт." if result and result["verified_working_profile"]
                        else "Диагностический сеанс закрыт.")
            self.submit(close,done)
        else:
            done("Сеанс закрыт.")


def launch():
    app=QApplication([sys.argv[0]])
    window=HardwareWindowV063()
    window.show()
    return app.exec()
