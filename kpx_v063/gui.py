"""Daily hardware operations, with details and experimental controls on demand."""

from concurrent.futures import Future
from dataclasses import replace
from ipaddress import IPv4Address
import json
from pathlib import Path
from queue import Empty, Queue
import sys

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
from . import VERSION
from .check import run_check
from .fixed_comparison import compare_fixed, estimate
from .legacy import SnapshotLegacy, read_legacy_reference
from .preconfigured import capture_background, capture_series
from .qualification import LABELS, candidate, qualify
from .session import BASE, QuickOwner, WorkingMatrix, app_home


STATUS={"not_run":"Не выполнено","running":"Выполняется","passed":"Успешно",
        "inconclusive":"Отклик не подтвержден","unconfirmed":"Не подтверждено",
        "stopped":"Остановлено","failed":"Ошибка"}


class HardwareWindowV063(HardwareWindow):
    def __init__(self):
        self._ui_ready=False
        super().__init__(backend="DIRECT_COMPAT",setup=DirectSetup(Controls(),BASE))
        self.setWindowTitle(f"KPX HPD Tester {VERSION}")
        self.setMinimumWidth(740)
        self.resize(900,690)
        self.saved=QSettings("KPX", "HPD Tester v06.3")
        self.events=Queue()
        self.details={}
        self.last_receipt=None
        self.legacy_stock=None
        previous_folder=self.saved.value("last_session_folder")
        self.last_folder=Path(previous_folder) if previous_folder else None
        self.last_failure=None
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
        self.backend.removeItem(self.backend.findData("DIRECT_FAST"))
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
        self.clock_profile.addItem("Базовый · 100 / 5 / 1 МГц",None)
        for key,label in LABELS.items():
            self.clock_profile.addItem(label,key)
        self.exp_button=QPushButton("Проверить выбранный профиль")
        self.exp_button.clicked.connect(self.speed_check)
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
        self.recover_button=self.button(actions,"Проверить восстановление",self.recover)
        layout=self.centralWidget().layout()
        layout.insertLayout(layout.indexOf(self.message),actions)
        log_actions=QHBoxLayout()
        self.copy_button=self.button(log_actions,"Скопировать диагностику",self.copy_diagnostics)
        self.folder_button=self.button(log_actions,"Открыть папку проверки",self.open_session_folder)
        layout.addLayout(log_actions)
        measurement_actions=QHBoxLayout()
        self.series_button=self.button(measurement_actions,"Серия по текущему CFG",self.capture_direct_series)
        self.legacy_dark_button=self.button(measurement_actions,"Фон LEGACY",lambda:self.capture_legacy(False))
        self.legacy_injection_button=self.button(measurement_actions,"Инжекция LEGACY",lambda:self.capture_legacy(True))
        layout.insertLayout(layout.indexOf(self.message),measurement_actions)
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
        options=candidate(feature) if feature and self.backend.currentData().startswith("DIRECT") else BASE
        return DirectSetup(Controls(self.pol.value(),self.dl.value(),self.shutter.value()),options)

    def update(self,*_):
        if not self._ui_ready:
            return
        busy=self.future is not None
        name=self.backend.currentData()
        direct=name=="DIRECT_COMPAT"
        attached=self.owner is not None or self.bound_backend is not None
        faulted=bool(self.owner and self.owner.failed)
        checked=bool(self.owner and self.owner._checks and self.owner._checks["status"]=="passed" and not faulted)
        unresolved=bool(self.owner and self.owner._marker and self.owner._marker.exists()
                        and not self.owner._tracked and not faulted)
        try:
            wanted=self.request()
        except ValueError:
            wanted=None
        feature=self.clock_profile.currentData()
        valid_options=wanted is not None and (not feature or not direct or
                          (checked and wanted.options in self.owner._accepted_options.values()))
        matched=self.applied is not None and wanted==self.applied
        self.backend.setEnabled(not busy and not attached)
        self.ip.setEnabled(not busy and not attached)
        self.matrix_button.setEnabled(not busy and (not attached or
                                      bool(self.owner and not faulted and not self.owner._tracked)))
        self.connect_button.setEnabled(not busy and not attached and (name!="LEGACY" or self.working is not None))
        self.check_button.setEnabled(not busy and direct and not faulted and not unresolved)
        self.apply_button.setEnabled(not busy and valid_options and (checked if direct else attached))
        self.capture_button.setEnabled(not busy and matched and not faulted and name!="LEGACY")
        self.start_button.setEnabled(not busy and matched and not faulted)
        self.close_button.setEnabled(not busy and attached)
        self.stop_button.setEnabled(self.measuring and not self.stop_event.is_set())
        self.compare_button.setEnabled(not busy and self.working is not None and not faulted and not unresolved)
        self.series_button.setEnabled(not busy and direct and self.preconfigured_series_available and not faulted
                                      and not unresolved and self.owner is not None)
        for button in (self.legacy_dark_button,self.legacy_injection_button):
            button.setEnabled(not busy and matched and self.bound_backend=="LEGACY")
        self.background_button.setEnabled(not busy and direct and self.preconfigured_available and not faulted
                                          and not unresolved and self.owner is not None)
        self.detail_button.setEnabled(bool(self.details))
        self.copy_button.setEnabled(bool(self.diagnostic_text.toPlainText()))
        self.folder_button.setEnabled(bool(self.last_folder and self.last_folder.is_dir()))
        self.recover_button.setVisible(unresolved)
        self.recover_button.setEnabled(not busy and unresolved and self.working is not None)
        self.clock_profile.setEnabled(not busy and direct)
        self.exp_button.setEnabled(not busy and checked and bool(feature))
        for field in (self.mode,self.pol,self.dl,self.shutter,self.resume_button,self.maps_button):
            field.setEnabled(not busy and not faulted)
        ready=("Требуется восстановление" if unresolved or (faulted and self.owner._tracked) else
               "Сеанс завершен с ошибкой" if faulted else "Серия выполняется" if self.measuring else
               "Готов к измерениям" if matched else "Примените настройки" if checked or self.bound_backend else
               "Запустите проверку стенда" if attached else "Укажите IPv4 и рабочий CFG")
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
        self.last_receipt=None
        self.legacy_stock=None
        self.update_matrix_label()
        if self.owner:
            self.submit(lambda:self.owner.adopt_matrix(proposed),self.display)
        else:
            self.update()

    def _new_owner(self):
        self.save_preferences()
        return QuickOwner(ipv4=str(IPv4Address(self.ip.text().strip())),working=self.working,stop=self.stop_event)

    def connect_stand(self):
        name=self.backend.currentData()
        if name!="DIRECT_COMPAT":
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
        self.submit(owner.connect,self.display)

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
                self.events.put(("state",owner.connect()))
            if not owner.status()["cfg_transfer_available"] or owner.working is None:
                return dict(status="diagnostic",detail=owner.diagnose())
            return run_check(owner,self.settings,lambda row:self.events.put(("check",row)))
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
        def run():
            result=capture_background(owner,int(value))
            return result,owner.status()
        def finish(data):
            result,state=data
            self.display(state)
            self.details=result
            self.acceptance.setText("Фоновый кадр получен")
            self.message.setText(f"Получен 1 фоновый кадр · {self.counts(result)}")
        self.submit(run,finish)

    def capture_direct_series(self):
        value,ok=QInputDialog.getText(self,"Серия по текущему CFG","Количество фоновых кадров")
        try:
            count=int(value) if ok else 0
        except ValueError:
            count=0
        if not ok:
            return
        if count<=0:
            self.message.setText("Укажите положительное целое число кадров.")
            return
        sclk,ok=QInputDialog.getItem(self,"Серия по текущему CFG","SCLK, МГц",("5","1"),0,False)
        if not ok:
            return
        self.clear_error()
        self.stop_event.clear()
        self.measuring=True
        owner=self.owner
        def run():
            received=0
            def progress(_result,_raw):
                nonlocal received
                received+=1
                self.events.put(("progress",("Фоновая серия DIRECT",received,count)))
            result=capture_series(owner,count,int(sclk),on_frame=progress)
            return result,owner.status()
        def finish(data):
            result,state=data
            self.display(state)
            self.details=result
            self.acceptance.setText("Серия остановлена" if result["stopped"] else "Фоновая серия завершена")
            self.message.setText(f"Сохранено кадров {result['completed']} из {count}")
        self.submit(run,finish)

    def legacy_backend(self, *, resume=None):
        if not self.handoff("LEGACY"):
            raise StopRequested("Запуск LEGACY отменен")
        ip=str(IPv4Address(self.ip.text().strip()))
        cached=self.legacy_stock
        if resume is not None:
            content=read_json(Path(resume)/"metadata"/"campaign.json",{})
            cached=(content.get("hardware_profile") or {}).get("snapshot")
        if not cached or cached["ipv4"]!=ip or cached["matrix_sha256"]!=self.working.matrix.digest:
            if resume is not None:
                raise RuntimeError("Для продолжения нужны исходный CFG и профиль LEGACY")
            cached=read_legacy_reference(ip,self.working)
        return SnapshotLegacy(working=self.working,stock=cached,stop=self.stop_event)

    def capture_legacy(self,stimulus):
        self.clear_error()
        self.stop_event.clear()
        self.measuring=True
        settings=replace(self.settings,exposure_s=.010,experimental_delta_tiles=False)
        path=app_home()/"legacy_frames"/fresh_id()
        def run():
            from numpy import savez_compressed
            limits=Limits()
            prepared=prepare(settings,limits)
            mode=(settings.single_comparator,settings.nominal_bias_lsb)
            pixels=tuple(p for p in limits.pixels if p not in prepared["masked"])
            if not pixels:
                raise RuntimeError("После маски плохих пикселей выборка пуста")
            backend=self.legacy_backend()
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
        self.submit(run,finish)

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
        confirmation=QMessageBox.question(self,"Восстановление стенда",
            "После отключения DIRECT откройте рабочий CFG в MGPDLab, выполните штатную запись настроек в ASIC "
            "и закройте MGPDLab. Затем подключите DIRECT и подтвердите, что эта операция выполнена. "
            "Программа перечитает регистры и GPIO.",
            QMessageBox.StandardButton.Yes|QMessageBox.StandardButton.Cancel,QMessageBox.StandardButton.Cancel)
        if confirmation==QMessageBox.StandardButton.Yes and self.owner:
            self.clear_error()
            self.submit(self.owner.recover,self.display)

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
            elif kind=="receipt":
                self.last_receipt=row
            elif kind=="handoff":
                name,response=row
                instructions={
                    "LEGACY":"Откройте MGPDLab для этого стенда. Установите SHUTTER Auto 10000 мкс, POL=0, DL=16. "
                             "Оставьте MGPDLab открытым.",
                    "LEGACY_FIXED":"Откройте MGPDLab для этого стенда. Установите SHUTTER Auto 10000 мкс, POL=0, DL=16, "
                                   "SCLK 5 МГц. Оставьте MGPDLab открытым.",
                    "DIRECT_FIXED":"В MGPDLab примените тот же рабочий CFG и FCLK 25 МГц. Кадр в MGPDLab не запускайте. "
                                    "Затем закройте MGPDLab и остальные клиенты ПЛК.",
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
        super().poll()
        if self.owner and self.owner.failed:
            self.acceptance.setText("Ошибка")
            report=self.owner.diagnostics
            if report is not None and report is not self.last_failure:
                self.show_error(report)
        elif future is not None and self.future is None and future.done():
            error=future.exception()
            if error is not None and not isinstance(error,StopRequested) and self.last_failure is None:
                report=getattr(error,"check_diagnostics",None)
                self.show_error(report or dict(operation="Управление стендом",failed_condition=str(error),
                    expected="Штатный ответ интерфейса",next_action="Проверьте выбранный профиль и состояние стенда."))

    def capture(self):
        if self.owner is None:
            super().capture()
            return
        def done(result):
            self.details=result
            self.message.setText(f"Контрольный кадр · {self.counts(result)}")
        self.submit(self.owner.control_frame,done)

    def apply(self):
        if self.bound_backend=="LEGACY" and self.request().controls!=Controls():
            self.message.setText("Для LEGACY установите в MGPDLab POL=0, DL=16 и Auto 10000 мкс.")
            return
        super().apply()

    def handoff(self,name):
        response=Future()
        self.events.put(("handoff",(name,response)))
        return response.result()

    def open_comparison(self):
        dialog=QDialog(self)
        dialog.setWindowTitle("Сравнение фона с неизменным CFG")
        layout=QVBoxLayout(dialog)
        layout.addWidget(QLabel(f"Стенд {self.ip.text()} · {self.matrix_label.text()}"))
        levels=QComboBox()
        levels.addItems(["QUICK","STANDARD","EXTENDED"])
        fast=QCheckBox("Добавить DIRECT_FAST с опросом ICR через 1 мс")
        fast.setChecked(True)
        summary=QLabel()
        summary.setWordWrap(True)
        def preview(*_):
            plan=estimate(levels.currentText(),include_fast=fast.isChecked())
            summary.setText(f"{plan['exposures']} экспозиций · около {plan['seconds_low']:.0f}-"
                            f"{plan['seconds_high']:.0f} с для кадров. Переходы между клиентами, подготовка "
                            "и проверки регистров учитываются отдельно. Сравнение охватывает фон.")
        levels.currentTextChanged.connect(preview)
        fast.toggled.connect(preview)
        layout.addWidget(levels)
        layout.addWidget(fast)
        layout.addWidget(summary)
        preview()
        actions=QHBoxLayout()
        self.button(actions,"Запустить",dialog.accept)
        self.button(actions,"Отмена",dialog.reject)
        layout.addLayout(actions)
        if dialog.exec()!=QDialog.DialogCode.Accepted:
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
                    original.close()
                return compare_fixed(path,ipv4=ipv4,working=working,stop=self.stop_event,
                         handoff=self.handoff,profile=profile,include_fast=include_fast,
                         progress=lambda *row:self.events.put(("progress",row)))
            finally:
                self.events.put(("comparison_closed",None))
        def complete(folder):
            self.remember_folder(folder)
            self.details=read_json(folder/"comparison.json",{})
            self.message.setText(f"Результаты сравнения фона сохранены. {folder}")
        self.owner=self.bound_backend=None
        self.submit(run,complete)

    def start(self):
        if self.bound_backend!="LEGACY":
            super().start()
            return
        from calibration_campaign.campaign import execute
        from calibration_campaign.profiling import profile
        from run_calibration_campaign import launch_monitor
        mode=self.mode.currentData()
        resume=self.resume_from
        settings=replace(self.settings,exposure_s=.010,experimental_delta_tiles=False)
        self.stop_event.clear()
        self.measuring=True
        def run():
            backend=self.legacy_backend(resume=resume)
            if mode=="profiling":
                return profile(settings,backend=backend)
            return execute(mode,config=settings,backend=backend,source_path=self.map_source,
                           resume_from=self.resume_from,monitor=launch_monitor)
        def done(path):
            self.resume_from=None
            self.message.setText(f"Кампания завершена. {path}")
        self.submit(run,done)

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
                try:
                    result=owner.close()
                except Exception as error:
                    return error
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
