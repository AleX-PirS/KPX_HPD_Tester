"""Independent operator tab for CSA studies. The hardware owner remains unique."""
from dataclasses import replace
from pathlib import Path
import math
from PyQt6.QtCore import QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QFormLayout,QGroupBox,QLabel,
                             QComboBox,QLineEdit,QPushButton,QFileDialog,QScrollArea,QCheckBox)
import EO_cfg
from calibration_campaign import csa
from calibration_campaign.settings import result_root
from calibration_campaign.storage import read_json
from .diagnostics import attach


class CsaTab(QWidget):
    def __init__(self,window):
        super().__init__()
        self.window=window;self.active=False;self.starting=False;self.path=None;self.resume=None
        self.sources={};self.selected_paths={};self.last_status=""
        outer=QVBoxLayout(self)
        scroll=QScrollArea();scroll.setWidgetResizable(True)
        body=QWidget();layout=QVBoxLayout(body);scroll.setWidget(body);outer.addWidget(scroll)
        note=QLabel("Исследование ЗЧУ на сохраненных картах NUM. Подключение, частоты, образец и дополнительная маска задаются на вкладке компараторов.")
        note.setWordWrap(True);layout.addWidget(note)
        group=QGroupBox("Измерительный план");form=QFormLayout(group);layout.addWidget(group)
        self.preset=QComboBox()
        for p in csa.PRESETS: self.preset.addItem(p)
        self.preset.setToolTip("FAST: одна амплитуда. STANDARD: три точки. FULL: расширенная передаточная характеристика.")
        form.addRow("Режим",self.preset)
        self.comparator=QComboBox();self.comparator.addItems(["CMP_D","CMP_C","CMP_B"])
        form.addRow("Компаратор",self.comparator)
        self.currents=QLineEdit("300");self.currents.setToolTip("Целые коды DAC_CMP_BIAS_LSB через пробел. Для каждого требуется завершенный ALLINCLUSIVE.")
        form.addRow("Код тока компаратора",self.currents)
        self.gains=QLineEdit(" ".join(map(str,csa.GAIN_CODES)));self.gains.setToolTip("Коды GAIN от 1 до 31. Код 0 исключен. Можно задать подмножество для повторной диагностики.")
        form.addRow("GAIN",self.gains)
        self.amps=QLineEdit("120");self.amps.setToolTip("Амплитуды в мВ, разделенные пробелами. Одни и те же амплитуды для каждого GAIN. Фактический шаг берется из измеренных LUT REF1/REF2.")
        form.addRow("Инжекция, мВ",self.amps)
        self.count=QLabel();self.count.setWordWrap(True);form.addRow("Объем работ",self.count)
        self.reference=QGroupBox("Завершенные ALLINCLUSIVE");self.source_form=QFormLayout(self.reference)
        self.source_note=QLabel("Выбираются кампании с тем же компаратором и током. RES_FB может отличаться. Убедитесь, что измеряется тот же физический образец.")
        self.source_note.setWordWrap(True);self.source_form.addRow(self.source_note)
        layout.addWidget(self.reference)
        root_row=QHBoxLayout()
        self.source_root=QLineEdit(str(result_root(window.settings)))
        self.source_root.setToolTip("Корень старых результатов calibration_campaign или папка campaigns")
        self.source_root.editingFinished.connect(self.refresh_sources)
        root_row.addWidget(self.source_root,1)
        self.root_browse=QPushButton("Папка эталонов…");self.root_browse.clicked.connect(self.browse_root);root_row.addWidget(self.root_browse)
        layout.addLayout(root_row)
        self.refresh=QPushButton("Обновить список");self.refresh.clicked.connect(self.refresh_sources);layout.addWidget(self.refresh)
        fields=QGroupBox("DAC ЗЧУ");ff=QFormLayout(fields);layout.addWidget(fields)
        self.fields={}
        for name in csa.CSA_FIELDS:
            if name.endswith("_TR"):continue
            default=EO_cfg.DEFAULT_FIELD_VALUES[name]
            e=QLineEdit(str(default));e.setToolTip(f"EO_cfg: {default}. Допуск 0..{csa.field_limit(name)}. Несколько кодов через пробел образуют перебор.")
            self.fields[name]=e;ff.addRow(name,e);e.textChanged.connect(self.update_count)
        self.reset=QPushButton("Сбросить значения из EO_cfg");self.reset.clicked.connect(self.reset_fields);layout.addWidget(self.reset)
        self.resume_label=QLabel("Новая кампания");self.resume_label.setWordWrap(True);layout.addWidget(self.resume_label)
        row=QHBoxLayout();layout.addLayout(row)
        self.resume_button=QPushButton("Продолжить CSA…");self.resume_button.clicked.connect(self.choose_resume);row.addWidget(self.resume_button)
        self.clear_resume=QPushButton("Новая кампания");self.clear_resume.clicked.connect(self.new_campaign);row.addWidget(self.clear_resume)
        row=QHBoxLayout();layout.addLayout(row)
        self.start=QPushButton("Запустить тест ЗЧУ");self.start.clicked.connect(self.start_campaign);row.addWidget(self.start)
        self.stop=QPushButton("Остановить");self.stop.clicked.connect(self.stop_campaign);row.addWidget(self.stop)
        self.disconnect=QPushButton("Закрыть сеанс");self.disconnect.clicked.connect(window.disconnect);row.addWidget(self.disconnect)
        self.open=QPushButton("Открыть результаты");self.open.clicked.connect(self.open_folder);row.addWidget(self.open)
        row=QHBoxLayout();layout.addLayout(row)
        self.monitor_auto=QCheckBox("Автоматически открывать монитор");self.monitor_auto.setChecked(True);row.addWidget(self.monitor_auto)
        self.monitor=QPushButton("Открыть монитор ЗЧУ");self.monitor.clicked.connect(self.open_monitor);row.addWidget(self.monitor)
        self.reanalyse=QPushButton("Пересчитать завершенный CSA…");self.reanalyse.clicked.connect(self.reprocess);row.addWidget(self.reanalyse)
        self.chat_archive=QPushButton("Архив результатов для чата");self.chat_archive.clicked.connect(self.open_archive);row.addWidget(self.chat_archive)
        self.status=QLabel("Выберите эталон.");self.status.setWordWrap(True);layout.addWidget(self.status)
        layout.addStretch()
        self.preset.currentTextChanged.connect(self.preset_changed)
        self.comparator.currentTextChanged.connect(self.refresh_sources)
        self.currents.editingFinished.connect(self.refresh_sources)
        for e in (self.currents,self.gains,self.amps):e.textChanged.connect(self.update_count)
        self.refresh_sources();self.update_count()

    def preset_changed(self,name):
        self.amps.setText(" ".join(map(str,csa.PRESETS[name])))

    def reset_fields(self):
        for name,e in self.fields.items(): e.setText(str(EO_cfg.DEFAULT_FIELD_VALUES[name]))

    def current_values(self):
        return csa.parse_codes(self.currents.text(),100,600)

    def refresh_sources(self,*_):
        for current,combo in self.sources.items():
            if combo.currentData(): self.selected_paths[current]=combo.currentData()
        while self.source_form.rowCount()>1:self.source_form.removeRow(1)
        self.sources={}
        try:currents=self.current_values()
        except ValueError:return
        root=Path(self.source_root.text()).expanduser()
        for current in currents:
            combo=QComboBox();combo.addItem("Выберите завершенный ALLINCLUSIVE",None)
            for path,doc in csa.source_candidates(root,self.comparator.currentText(),(current,)):
                self.add_source(combo,path,doc)
            preferred=self.selected_paths.get(current)
            if preferred:
                p=Path(preferred)
                try:
                    d=csa.metadata(p,self.comparator.currentText(),(current,))
                    if combo.findData(str(p))<0:self.add_source(combo,p,d)
                    combo.setCurrentIndex(combo.findData(str(p)))
                except (ValueError,OSError,AttributeError):pass
            row=QHBoxLayout();row.addWidget(combo,1)
            browse=QPushButton("Обзор…")
            browse.clicked.connect(lambda _,i=current:self.browse(i));row.addWidget(browse)
            self.source_form.addRow(str(current),row);self.sources[current]=combo
            combo.currentIndexChanged.connect(self.update_count)
        self.update_count()

    def browse_root(self):
        name=QFileDialog.getExistingDirectory(self,"Корень результатов ALLINCLUSIVE",self.source_root.text())
        if name:
            self.source_root.setText(name);self.refresh_sources()

    def add_source(self,combo,path,doc):
        fields=doc.get("hardware_profile",{}).get("standard_fields",{})
        label=f"{path.name} · RES_FB={fields.get('DAC_CSA_RES_FB','?')} · {doc.get('config',{}).get('chip_id','')}"
        combo.addItem(label,str(path.resolve()))

    def browse(self,current):
        name=QFileDialog.getExistingDirectory(self,"Папка завершенной ALLINCLUSIVE",str(result_root(self.window.settings)))
        if not name:return
        try:
            p=Path(name);doc=csa.metadata(p,self.comparator.currentText(),(current,))
            combo=self.sources[current]
            if combo.findData(str(p))<0:self.add_source(combo,p,doc)
            combo.setCurrentIndex(combo.findData(str(p)))
        except Exception as e:self.status.setText(str(e))

    def settings(self):
        w=self.window
        currents=self.current_values();gains=csa.parse_codes(self.gains.text(),1,31)
        amps=tuple(float(x.replace(",",".")) for x in self.amps.text().split())
        if self.preset.currentText()=="CSA_FAST" and len(amps)!=1:
            raise ValueError("CSA_FAST: одна фиксированная амплитуда")
        if self.preset.currentText()!="CSA_FAST" and len(amps)<3:
            raise ValueError("Расширенный режим: не менее трех амплитуд")
        domains=tuple((name,csa.parse_codes(self.fields[name].text(),0,csa.field_limit(name)) if name in self.fields else (EO_cfg.DEFAULT_FIELD_VALUES[name],)) for name in csa.CSA_FIELDS)
        s,f=w.clock_profile.currentData();cmp=self.comparator.currentText()
        cfg=replace(w.settings,csa_scan=True,csa_gain_codes=gains,csa_dac_domains=domains,
                    comparators=(cmp,),single_comparator=cmp,current_codes=currents,nominal_bias_lsb=currents[0],
                    clock_sclk_mhz=s,clock_fclk_mhz=f,masked_pixels=w.masked_pixels,
                    measurement_profile="adaptive",noise_profile="adaptive",scurve_profile="adaptive",
                    scurve_protocol="v05",scurve_amplitudes_mv=amps,injection_pattern="all",
                    joint_calibration=False,joint_signal_verification=False,enable_live_gui=self.monitor_auto.isChecked(),export_analysis_archive=True,
                    experimental_delta_tiles=False,
                    sample_id=w.sample.text().strip(),chip_id=w.sample_chip.text().strip(),
                    sensor_material=w.sensor.text().strip(),
                    sensor_bias_v=float(w.sensor_bias.text()) if w.sensor_bias.text().strip() else None,
                    temperature_c=float(w.temperature.text()) if w.temperature.text().strip() else None)
        cfg.validate();return cfg

    def update_count(self,*_):
        try:
            cfg=self.settings()
            n=csa.plan_size(cfg)
            self.count.setText(f"{n} рабочих режимов: {n} шумовых сканов + {n*len(cfg.scurve_amplitudes_mv)} S-сканов. Повторной калибровки NUM нет.")
        except (ValueError,TypeError) as e:
            self.count.setText(str(e))
        self.refresh_state()

    def refresh_state(self):
        w=self.window
        busy=w.future is not None
        attached=w.owner is not None or w.bound_backend is not None
        direct=w.backend.currentData() in ("DIRECT_FAST","DIRECT_COMPAT")
        ready=bool(self.sources) and all(c.currentData() for c in self.sources.values())
        self.start.setEnabled(not busy and not attached and direct and ready)
        self.stop.setEnabled(busy and self.active and not w.stop_event.is_set())
        self.disconnect.setEnabled(not busy and attached)
        self.open.setEnabled(self.path is not None)
        self.monitor.setEnabled(bool(self.path and not read_json(self.path/"metadata"/"campaign.json",{}).get("reanalysis_only")))
        self.reanalyse.setEnabled(not busy and not attached)
        self.chat_archive.setEnabled(bool(self.path and any((self.path/f).is_file() for f in ("analysis_for_chat.zip","analysis_recomputed.zip"))))
        for field in (self.preset,self.comparator,self.currents,self.gains,self.amps,self.reference,self.refresh,
                      self.reset,self.resume_button,self.clear_resume,self.source_root,self.root_browse,*self.fields.values()):
            field.setEnabled(not busy and not attached)
        if self.active and (busy or w.last_failure):
            self.status.setText(w.message.text())
        if self.active and not busy and not self.starting:
            if self.path:
                self.resume=self.path;self.resume_label.setText("Можно продолжить: "+str(self.resume))
            self.active=False
            w.resume_from=None

    def new_campaign(self):
        self.resume=None;self.resume_label.setText("Новая кампания")

    def choose_resume(self):
        name=QFileDialog.getExistingDirectory(self,"Прерванная CSA кампания",str(result_root(self.window.settings)/"csa_campaigns"))
        if not name:return
        try:
            d=read_json(Path(name)/"metadata"/"campaign.json")
            if d.get("schema")!=csa.SCHEMA or d.get("acquisition_status")=="complete":raise ValueError("Нужна прерванная CSA кампания")
            cfg=d["config"];self.preset.setCurrentText(d["mode"].upper())
            self.comparator.setCurrentText(cfg["comparators"][0])
            self.currents.setText(" ".join(map(str,cfg["current_codes"])))
            self.gains.setText(" ".join(map(str,cfg["csa_gain_codes"])))
            self.amps.setText(" ".join(map(str,cfg["scurve_amplitudes_mv"])))
            for key,vals in cfg["csa_dac_domains"]:
                if key in self.fields:self.fields[key].setText(" ".join(map(str,vals)))
                elif tuple(vals)!=(EO_cfg.DEFAULT_FIELD_VALUES[key],):raise ValueError("TR источника отличается от EO_cfg")
            self.selected_paths={int(i):ref["path"] for i,ref in d["source"].items()}
            self.refresh_sources()
            for cur,ref in d["source"].items():
                combo=self.sources[int(cur)];idx=combo.findData(ref["path"])
                if idx>=0:combo.setCurrentIndex(idx)
            self.resume=Path(name);self.path=self.resume
            self.resume_label.setText("Продолжение: "+name+" (общие настройки должны совпадать)")
        except Exception as e:self.status.setText(str(e))

    def start_campaign(self):
        w=self.window
        try:
            cfg=self.settings()
            # Editing the current field without focus loss must not reuse stale options.
            if set(self.sources)!=set(cfg.current_codes):
                self.refresh_sources();raise ValueError("Выберите эталоны для нового набора токов")
            paths={i:Path(self.sources[i].currentData()) for i in cfg.current_codes}
            refs={i:csa.load_reference(paths[i],cfg.comparators[0],i) for i in cfg.current_codes}
            cfg=replace(cfg,masked_pixels=csa._masked_refs(refs,cfg))
            from calibration_campaign.settings import prepare,Limits
            prepare(cfg,Limits())  # LUT feasibility only, no hardware or pilot
        except Exception as e:
            self.status.setText(str(e));return
        self.active=True;self.starting=True;self.path=None
        w.resume_from=None
        self.status.setText("Подготовка физического сеанса ЗЧУ…")
        state={"path":self.resume,"opened":False}
        preset=self.preset.currentText()
        def notify(path):
            state["path"]=path;attach(path);w.events.put(("campaign_path",path))
            if cfg.enable_live_gui and not state["opened"]:
                from run_calibration_campaign import launch_monitor
                try:launch_monitor(path,path.parent.parent);state["opened"]=True
                except OSError:pass
        def run(owner,request):
            return csa.execute_csa(cfg,owner.backend(),paths,preset,resume_from=state["path"],notify=notify)
        def done(path):
            self.path=path;self.active=False;self.resume=None;w.resume_from=None
            self.resume_label.setText("Новая кампания")
            w.remember_folder(path);self.status.setText("Тест ЗЧУ завершен: "+str(path));self.refresh_state()
        w._submit_direct_operation(run,done,settings_override=cfg,close_after=True,
              recover=lambda:cfg.auto_idle_recovery and state["path"] is not None)
        self.starting=False
        self.refresh_state()

    def stop_campaign(self):
        self.window.stop_event.set()
        self.status.setText("Остановка после подтвержденной операции; SQLite сохраняется.")
        self.refresh_state()

    def open_folder(self):
        if self.path:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))

    def open_monitor(self):
        if self.path:
            from run_calibration_campaign import launch_monitor
            launch_monitor(self.path,self.path.parent.parent)

    def open_archive(self):
        if self.path and any((self.path/f).is_file() for f in ("analysis_for_chat.zip","analysis_recomputed.zip")):
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path)))

    def reprocess(self):
        w=self.window
        if w.future is not None or w.owner is not None or w.bound_backend is not None:return
        name=QFileDialog.getExistingDirectory(self,"Каталог исходной CSA с raw/campaign.sqlite",str(result_root(w.settings)/"csa_campaigns"))
        if not name:return
        source=Path(name)
        try:
            d=read_json(source/"metadata"/"campaign.json")
            if not str(d.get("schema","")).startswith("kpx-csa-") or d.get("acquisition_status")!="complete" or not (source/"raw"/"campaign.sqlite").is_file():
                raise ValueError("Нужна завершенная CSA с первичной SQLite")
        except Exception as e:self.status.setText(str(e));return
        from calibration_campaign.csa_reanalysis import run
        from calibration_campaign.storage import fresh_id
        destination=result_root(w.settings)/"reanalysis"/(source.name+"-v101-"+fresh_id())
        self.status.setText("Повторная обработка без подключения ПЛК…")
        def done(path):
            self.path=path;self.status.setText("Повторная обработка завершена: "+str(path));w.remember_folder(path);self.refresh_state()
        w.submit(lambda:run(source,destination,lambda v:w.events.put(("stage",f"Перерасчет GAIN={v['GAIN']} · {v['requested_mv']} мВ"))),done,archive_success=False)
