"""Temporary publication verification tab; shares the unique DIRECT owner."""
from dataclasses import replace
from pathlib import Path
import math

from PyQt6.QtCore import QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QLabel,QGroupBox,
    QComboBox,QLineEdit,QPushButton,QFileDialog,QCheckBox,QTableWidget,QTableWidgetItem,
    QHeaderView,QProgressBar,QScrollArea)

from calibration_campaign import paper_validation as pv
from calibration_campaign.settings import result_root
from calibration_campaign.storage import read_json
from .diagnostics import attach


class PaperTab(QWidget):
    def __init__(self,window):
        super().__init__()
        self.window=window;self.active=False;self.starting=False;self.path=None;self.resume=None
        self.last_stamp=None;self.source_path=None
        outer=QVBoxLayout(self)
        scroll=QScrollArea();scroll.setWidgetResizable(True)
        body=QWidget();layout=QVBoxLayout(body);scroll.setWidget(body);outer.addWidget(scroll)
        note=QLabel("Временная кампания для верификации четырех статей. Используются исходные "
                    "кадры и карты завершенного ALLINCLUSIVE; повторного пилота и полного перебора NUM нет. "
                    "Рабочая точка аналогового тракта, образец, маска и частоты задаются на основной вкладке.")
        note.setWordWrap(True);layout.addWidget(note)
        group=QGroupBox("Источники и условия");form=QFormLayout(group);layout.addWidget(group)
        self.current=QLineEdit("300");self.current.setToolTip("Один код тока DAC_CMP_BIAS_LSB; B, C, D одновременно в плане.")
        form.addRow("Код тока",self.current)
        self.target=QLineEdit("539.7");self.target.setToolTip("Единая цель в мВ для сравнения совместных карт. Не является рабочим порядком энергетических порогов.")
        form.addRow("Общий эффективный порог, мВ",self.target)
        form.addRow("Амплитуды инжекции",QLabel("20, 40, 80 мВ"))
        self.source=QComboBox()
        row=QHBoxLayout();row.addWidget(self.source,1)
        self.browse=QPushButton("Обзор…");self.browse.clicked.connect(self.browse_source);row.addWidget(self.browse)
        self.refresh=QPushButton("Обновить");self.refresh.clicked.connect(self.refresh_sources);row.addWidget(self.refresh)
        form.addRow("Завершенный ALLINCLUSIVE",row)
        self.confirm=QCheckBox("Подтверждаю: тот же физический образец и та же аналоговая рабочая точка")
        self.confirm.toggled.connect(self.refresh_state);form.addRow(self.confirm)
        plan=QGroupBox("Состав кампании");pl=QVBoxLayout(plan);layout.addWidget(plan)
        for msg in (
            "Шкала пороговых ЦАП: 3 независимых способа оценки + диагностическое преобразование прежнего результата (по сохраненным кадрам).",
            "Калибровка: 7/8 опорных кодов и интерполяция, полный эталон, две счетные карты; 8 общих физических измерений на компаратор.",
            "Нейросетевой и статистический методы: до 4 запросов: общие NUM16/8/24 и один выбор; статистика по другим столбцам, независимая верификация.",
            "Согласование B/C/D: одна цель, индивидуальный выбор и совместные карты, две шкалы и робастный вариант.",
            "Двуполярная калибровка: N и K на каждой из трех амплитуд, с учетом ограничения шумового порога.",
            "Автоматизация: сравнение начала шумового скана и повторного использования FIFO по схеме A/B/A при одинаковых условиях CMP_D."
        ):
            label=QLabel(msg);label.setWordWrap(True);pl.addWidget(label)
        self.resume_label=QLabel("Новая кампания");self.resume_label.setWordWrap(True);layout.addWidget(self.resume_label)
        row=QHBoxLayout();layout.addLayout(row)
        self.start=QPushButton("Запустить все тесты");self.start.clicked.connect(self.start_campaign);row.addWidget(self.start)
        self.stop=QPushButton("Остановить");self.stop.clicked.connect(self.stop_campaign);row.addWidget(self.stop)
        self.continue_button=QPushButton("Продолжить…");self.continue_button.clicked.connect(self.choose_resume);row.addWidget(self.continue_button)
        self.new=QPushButton("Новая кампания");self.new.clicked.connect(self.new_campaign);row.addWidget(self.new)
        self.disconnect=QPushButton("Закрыть сеанс");self.disconnect.clicked.connect(window.disconnect);row.addWidget(self.disconnect)
        self.status=QLabel("Выберите эталон.");self.status.setWordWrap(True);layout.addWidget(self.status)
        self.bar=QProgressBar();self.bar.setRange(0,0);layout.addWidget(self.bar)
        self.scan_bar=QProgressBar();self.scan_bar.setRange(0,0);layout.addWidget(self.scan_bar)
        self.table=QTableWidget(0,4);self.table.setHorizontalHeaderLabels(["Завершенный этап","Кадры","Наблюдения","Время, с"])
        self.table.horizontalHeader().setSectionResizeMode(0,QHeaderView.ResizeMode.Stretch)
        self.table.setMinimumHeight(190);layout.addWidget(self.table)
        row=QHBoxLayout();layout.addLayout(row)
        self.open=QPushButton("Открыть результаты");self.open.clicked.connect(self.open_folder);row.addWidget(self.open)
        self.archive=QPushButton("Архив результатов для чата");self.archive.clicked.connect(self.open_archive);row.addWidget(self.archive)
        self.current.editingFinished.connect(self.refresh_sources)
        self.source.currentIndexChanged.connect(self.source_changed)
        self.timer=QTimer(self);self.timer.timeout.connect(self.poll);self.timer.start(1000)
        self.refresh_sources();self.refresh_state()

    def current_value(self):
        value=int(self.current.text().strip())
        if not 100<=value<=600:raise ValueError("Код тока 100..600")
        return value

    def add_source(self,path,doc):
        path=str(Path(path).resolve())
        if self.source.findData(path)<0:
            res=doc.get("hardware_profile",{}).get("standard_fields",{}).get("DAC_CSA_RES_FB","?")
            self.source.addItem(f"{Path(path).name} · {doc['config'].get('chip_id','')} · RES_FB={res}",path)

    def refresh_sources(self):
        preferred=self.source.currentData() or self.source_path
        self.source.blockSignals(True)
        self.source.clear();self.source.addItem("Выберите эталон",None)
        try:
            current=self.current_value()
            for path,doc in pv.candidates(result_root(self.window.settings),current):self.add_source(path,doc)
            if preferred:
                d=pv.source_metadata(Path(preferred),current);self.add_source(preferred,d)
                self.source.setCurrentIndex(self.source.findData(str(Path(preferred).resolve())))
        except (ValueError,OSError) as e:self.status.setText(str(e))
        finally:self.source.blockSignals(False)
        self.source_changed()

    def source_changed(self,*_):
        self.source_path=self.source.currentData();self.confirm.setChecked(False)
        self.refresh_state()

    def browse_source(self):
        name=QFileDialog.getExistingDirectory(self,"Папка завершенной ALLINCLUSIVE",str(result_root(self.window.settings)))
        if not name:return
        try:
            d=pv.source_metadata(Path(name),self.current_value());self.add_source(name,d)
            self.source.setCurrentIndex(self.source.findData(str(Path(name).resolve())))
        except Exception as e:self.status.setText(str(e))

    def settings(self):
        w=self.window;current=self.current_value()
        cfg=replace(w.selected_settings(),mode="allinclusive",comparators=pv.COMPS,single_comparator="CMP_D",
                    current_codes=(current,),nominal_bias_lsb=current,reference_policy="require",
                    measurement_profile="adaptive",noise_profile="adaptive",scurve_profile="adaptive",
                    scurve_protocol="v05",scurve_amplitudes_mv=pv.AMPS,injection_pattern="all",
                    joint_calibration=False,joint_signal_verification=False,experimental_delta_tiles=False,
                    reuse_saved_maps=False,enable_live_gui=True,export_analysis_archive=True,csa_scan=False,
                    scurve_fifo_reuse=True,scurve_repeat_order="paired",scurve_quality_repeats=True)
        cfg.validate();return cfg

    def refresh_state(self):
        w=self.window
        busy=w.future is not None
        attached=w.owner is not None or w.bound_backend is not None
        ready=not busy and not attached
        direct=w.backend.currentData() in ("DIRECT_FAST","DIRECT_COMPAT")
        self.start.setEnabled(ready and direct and bool(self.source.currentData()) and self.confirm.isChecked())
        self.stop.setEnabled(busy and self.active and not w.stop_event.is_set())
        self.disconnect.setEnabled(not busy and attached)
        for widget in (self.current,self.target,self.source,self.browse,self.refresh,self.confirm,self.continue_button,self.new):
            widget.setEnabled(ready)
        self.open.setEnabled(bool(self.path))
        self.archive.setEnabled(bool(self.path and (self.path/"analysis_for_chat.zip").is_file()))
        if self.active and not busy and not self.starting:
            self.active=False
            if self.path:
                self.resume=self.path;self.resume_label.setText("Можно продолжить: "+str(self.resume))
            w.resume_from=None
            self.status.setText(w.message.text())

    def start_campaign(self):
        w=self.window
        try:
            cfg=self.settings();target=float(self.target.text().replace(",","."))
            if not math.isfinite(target):raise ValueError("Некорректная цель")
            source=Path(self.source.currentData())
            cfg,_,_,_,_,_=pv.inspect_source(source,cfg)
        except Exception as e:self.status.setText(str(e));return
        self.active=True;self.starting=True;self.path=self.resume
        self.last_stamp=None
        w.resume_from=None
        self.status.setText("Подготовка физического сеанса…")
        state={"path":self.resume}
        def notify(path):
            state["path"]=path;attach(path);w.events.put(("campaign_path",path))
        def run(owner,request):
            return pv.execute(cfg,owner.backend(),source,target,resume_from=state["path"],notify=notify)
        def done(path):
            self.path=path;self.active=False;self.resume=None;w.resume_from=None
            self.resume_label.setText("Новая кампания");w.remember_folder(path)
            self.status.setText("Верификация завершена: "+str(path));self.poll();self.refresh_state()
        w._submit_direct_operation(run,done,settings_override=cfg,close_after=True,
              recover=lambda:cfg.auto_idle_recovery and state["path"] is not None)
        self.starting=False;self.refresh_state()

    def stop_campaign(self):
        self.window.stop_event.set()
        self.status.setText("Остановка после подтвержденной операции; SQLite сохраняется.")
        self.refresh_state()

    def choose_resume(self):
        name=QFileDialog.getExistingDirectory(self,"Прерванная верификация",str(result_root(self.window.settings)/"paper_validation"))
        if not name:return
        try:
            path=Path(name);d=read_json(path/"metadata"/"campaign.json")
            if d.get("schema")!=pv.SCHEMA or (d.get("analysis_status")=="complete" and (path/"analysis_for_chat.zip").is_file()):raise ValueError("Нужна прерванная кампания верификации")
            self.current.setText(str(d["config"]["current_codes"][0]));self.target.setText(str(d["target_mv"]))
            self.source_path=d["source"];self.refresh_sources()
            source=Path(d["source"]);self.add_source(source,pv.source_metadata(source,self.current_value()))
            self.source.setCurrentIndex(self.source.findData(str(source.resolve())))
            self.path=self.resume=path;self.resume_label.setText("Продолжение: "+name+" (настройки должны совпадать)")
            self.last_stamp=None;self.poll()
        except Exception as e:self.status.setText(str(e))

    def new_campaign(self):
        self.resume=None;self.resume_label.setText("Новая кампания")

    def poll(self):
        if not self.path:return
        try:
            doc=read_json(self.path/"metadata"/"campaign.json",{})
            d=read_json(self.path/"metadata"/"progress.json",{})
            stamp=(d.get("utc"),doc.get("acquisition_status"),doc.get("analysis_status"),len(doc.get("stages",{})))
            if stamp==self.last_stamp:return
            self.last_stamp=stamp
            stages=doc.get("stages",{})
            total=d.get("total_stages",0)
            if total:
                self.bar.setRange(0,total);self.bar.setValue(min(len(stages),total))
            else:self.bar.setRange(0,0)
            n=d.get("total",0)
            if n:self.scan_bar.setRange(0,n);self.scan_bar.setValue(min(n,d.get("committed",0)))
            else:self.scan_bar.setRange(0,0)
            eta=d.get("eta_s")
            msg=f"{d.get('phase','Подготовка')} · {len(stages)}/{total or '?'} этапов · {d.get('physical_frames',0)} физических кадров"
            if eta is not None:msg+=f" · текущий скан ~{eta/60:.1f} мин"
            if d.get("campaign_eta_s") is not None:msg+=f" · кампания ~{d['campaign_eta_s']/60:.1f} мин"
            if doc.get("analysis_status")=="complete":msg="Верификация завершена. Архив готов.";self.bar.setRange(0,1);self.bar.setValue(1)
            elif doc.get("acquisition_status")=="interrupted":msg="Прервано: "+doc.get("error","")
            self.status.setText(msg)
            self.table.setRowCount(len(stages))
            for i,(name,stage) in enumerate(stages.items()):
                for j,v in enumerate((name,stage["frames"],stage["logical_frames"],f"{stage['seconds']:.1f}")):
                    self.table.setItem(i,j,QTableWidgetItem(str(v)))
            self.refresh_state()
        except (ValueError,OSError,TypeError):pass

    def open_folder(self):
        if self.path:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path.resolve())))

    def open_archive(self):
        if self.path and (self.path/"analysis_for_chat.zip").is_file():
            QDesktopServices.openUrl(QUrl.fromLocalFile(str((self.path/"analysis_for_chat.zip").resolve())))
