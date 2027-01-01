"""Detached, read-only CSA monitor. No device or writer access."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import math
import sqlite3
import numpy as np
from PyQt6.QtCore import QTimer,Qt,QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QLabel,QProgressBar,
    QTableWidget,QTableWidgetItem,QHeaderView,QPushButton,QComboBox,QSpinBox,QCheckBox,QAbstractItemView)
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from .storage import Store, read_json
from .observations import read_slots

def snapshot(path,chosen=None,amp=None):
    meta=read_json(path/"metadata"/"campaign.json",{})
    p=read_json(path/"metadata"/"progress.json",{})
    plan=meta.get("plan",[])
    base="/".join(str(p.get("phase","")).split("/")[:2])
    if not any(s["id"]==base for s in plan):base=plan[0]["id"] if plan else None
    base=chosen or base
    out=dict(meta=meta,progress=p,base=base,map=None,layer="",curve=None)
    if base is None or not (path/"raw"/"campaign.sqlite").is_file():return out
    # Worker has only read permissions; never waits on the GUI thread.
    with Store(path/"raw"/"campaign.sqlite",read_only=True) as db:
        db.db.execute("PRAGMA busy_timeout=100")
        q=int(amp or 0)
        item=db.get(base+f"/result/q{q}")
        if item:
            out["map"]=item[1]["gain_secant_mv_per_ke"];out["layer"]="Усиление, мВ/кэл"
            out["valid"]=int(item[1]["valid_both"].sum())
        else:
            noise=db.get(base+"/result/noise")
            if noise:
                out["map"]=noise[1]["center"];out["layer"]="Шумовой центр, мВ"
            phase=p.get("phase","")
            if phase.startswith(base+"/"):
                row=db.db.execute("SELECT payload,sample_count,metadata,global_code FROM shots WHERE scan=? ORDER BY rowid DESC LIMIT 1",(phase,)).fetchone()
                if row:
                    f=db._decode(*row[:3]);v=np.full(len(meta["active_pixels"]),np.nan)
                    v[read_slots(f.details,len(v))]=f.mean_input()
                    out["map"]=v;out["layer"]=f"Последний кадр, G={row[3]}, отсчеты"
    return out

def pixel_curve(path,base,amp,col,row):
    meta=read_json(path/"metadata"/"campaign.json")
    coords=[tuple(x) for x in meta["active_pixels"]]
    if (col,row) not in coords:raise ValueError("Канал не входит в активную матрицу")
    idx=coords.index((col,row));prefix=base+f"/q{amp}"
    data={}
    with Store(path/"raw"/"campaign.sqlite",read_only=True) as db:
        db.db.execute("PRAGMA busy_timeout=100")
        for suffix in ("search","sig","sig_extension","sig_quality_rescue","bg_sparse"):
            for g,r,f in db.frames(prefix+"/"+suffix):
                slots=read_slots(f.details,len(coords));k=np.searchsorted(slots,idx)
                if k<len(slots) and slots[k]==idx:
                    val=f.mean_input()[k]
                    if np.isfinite(val):data.setdefault((suffix,g),[]).append(float(val))
    return [(suffix,g,float(np.median(v))) for (suffix,g),v in data.items()]

class CsaMonitor(QMainWindow):
    def __init__(self,path,screenshot=None):
        super().__init__()
        self.path=Path(path);self.screenshot=screenshot;self.pool=ThreadPoolExecutor(max_workers=1)
        self.future=None;self.curve_future=None;self.last=None;self.current=None;self.closing=False
        self.setWindowTitle("KPX V10.1 · Монитор ЗЧУ");self.resize(1360,820)
        w=QWidget();self.setCentralWidget(w);layout=QVBoxLayout(w)
        self.status=QLabel("Загрузка…");self.status.setWordWrap(True);layout.addWidget(self.status)
        self.progress=QProgressBar();layout.addWidget(self.progress)
        self.detail=QLabel();layout.addWidget(self.detail)
        row=QHBoxLayout();layout.addLayout(row)
        self.follow=QCheckBox("Следовать за тестом");self.follow.setChecked(True);row.addWidget(self.follow)
        self.amplitude=QComboBox();row.addWidget(QLabel("Амплитуда"));row.addWidget(self.amplitude)
        folder=QPushButton("Открыть папку");folder.clicked.connect(lambda:QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.path))));row.addWidget(folder)
        row.addStretch()
        self.table=QTableWidget();self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.cellClicked.connect(self.choose);layout.addWidget(self.table,2)
        plotrow=QHBoxLayout();layout.addLayout(plotrow,3)
        self.fig=Figure(figsize=(7,5),layout="constrained");self.canvas=FigureCanvasQTAgg(self.fig)
        self.map_ax=self.fig.add_subplot(111);plotrow.addWidget(self.canvas,1)
        self.canvas.mpl_connect("button_press_event",self.pick)
        right=QWidget();rl=QVBoxLayout(right);plotrow.addWidget(right,2)
        controls=QHBoxLayout();rl.addLayout(controls)
        self.col=QSpinBox();self.col.setRange(16,31);self.col.setValue(16)
        self.row=QSpinBox();self.row.setRange(0,31)
        controls.addWidget(QLabel("Столбец"));controls.addWidget(self.col);controls.addWidget(QLabel("Строка"));controls.addWidget(self.row)
        button=QPushButton("Показать S-кривую");button.clicked.connect(self.request_curve);controls.addWidget(button)
        self.axis=QComboBox();self.axis.addItems(["Коды порогового ЦАП","мВ"]);controls.addWidget(self.axis)
        self.fig2=Figure(figsize=(8,5),layout="constrained");self.canvas2=FigureCanvasQTAgg(self.fig2);self.a2=self.fig2.add_subplot(111);rl.addWidget(self.canvas2)
        self.timer=QTimer(self);self.timer.timeout.connect(self.tick);self.timer.start(600)
        self.tick()
    def choose(self,row,_):
        if self.last and row<len(self.last["meta"]["plan"]):
            self.follow.setChecked(False);self.current=self.last["meta"]["plan"][row]["id"]
    def pick(self,event):
        if event.inaxes==self.map_ax and event.xdata is not None:
            self.col.setValue(round(event.xdata));self.row.setValue(round(event.ydata));self.request_curve()
    def request_curve(self):
        if self.curve_future or not self.last or not self.last["base"]:return
        args=(self.path,self.last["base"],max(0,self.amplitude.currentIndex()),self.col.value(),self.row.value())
        self.curve_future=self.pool.submit(pixel_curve,*args);self.curve_args=args
    def tick(self):
        if self.closing:return
        if self.curve_future and self.curve_future.done():
            try:self.draw_curve(self.curve_future.result())
            except Exception as e:self.detail.setText("Кривая: "+str(e))
            self.curve_future=None
        if self.future and self.future.done():
            try:self.render(self.future.result())
            except (OSError,ValueError,sqlite3.Error) as e:self.detail.setText("Ожидание согласованного снимка: "+str(e))
            self.future=None
        if self.future is None and not self.curve_future:
            self.future=self.pool.submit(snapshot,self.path,None if self.follow.isChecked() else self.current,max(0,self.amplitude.currentIndex()))
    def render(self,data):
        self.last=data;m=data["meta"];p=data["progress"];stages=m.get("stages",{});plan=m.get("plan",[])
        amps=[round(x["requested_voltage_step_v"]*1000,3) for x in m.get("pulses",[])]
        if self.amplitude.count()!=len(amps):
            self.amplitude.clear();self.amplitude.addItems([str(q)+" мВ" for q in amps])
        done=sum(len(v) for v in stages.values());total=len(plan)*(1+len(amps))
        self.progress.setRange(0,max(1,total));self.progress.setValue(done);self.progress.setFormat(f"{done}/{total} завершенных сканов")
        eta=p.get("campaign_eta_s");state=m.get("acquisition_status","ожидание");analysis=m.get("analysis_status","")
        self.status.setText(f"{m.get('id','')} · {m.get('mode','')} · {state} / {analysis} · GAIN={p.get('gain','?')} · {p.get('phase','')}" + (f" · прогноз {eta/3600:.2f} ч" if eta is not None and state=="running" else ""))
        self.detail.setText(f"Текущий скан: {p.get('committed','?')}/{p.get('total','?')} · G={p.get('global_code','?')} · физ. кадры: {p.get('physical_frames_session','?')} · логич.: {p.get('logical_observations_session','?')} · повторно использовано: {p.get('reused_observations_session','?')} · подтвержденных оценок: {data.get('valid','нет результата')}")
        headers=["Ток","GAIN","RES_FB","Прочие DAC","Шум"]+[str(q)+" мВ" for q in amps]
        if self.table.columnCount()!=len(headers) or self.table.rowCount()!=len(plan):
            self.table.setColumnCount(len(headers));self.table.setHorizontalHeaderLabels(headers);self.table.setRowCount(len(plan))
        for i,s in enumerate(plan):
            finished=stages.get(s["id"],[]);current=str(p.get("phase","")).startswith(s["id"]+"/") and state=="running"
            def cell(key):return "Готово" if key in finished else "Идет" if current and (key=="noise" and "/noise" in str(p.get("phase","")) or key!="noise" and "/"+key+"/" in str(p.get("phase",""))) else "Ожидает"
            vs=[s["current"],s["gain"],s["fields"].get("DAC_CSA_RES_FB","")," ".join(f"{k.removeprefix('DAC_CSA_')}={v}" for k,v in s["fields"].items() if k!="DAC_CSA_RES_FB" and not k.endswith("_TR")),cell("noise")]+[cell(f"q{a}") for a in range(len(amps))]
            for j,text in enumerate(vs):
                old=self.table.item(i,j)
                if old is None:self.table.setItem(i,j,QTableWidgetItem(str(text)))
                elif old.text()!=str(text):old.setText(str(text))
            if self.follow.isChecked() and s["id"]==data["base"]:self.table.selectRow(i)
        self.fig.clear();self.map_ax=self.fig.add_subplot(111)
        z=np.full((32,16),np.nan)
        if data["map"] is not None:
            for (c,r),v in zip(m["active_pixels"],data["map"]):z[r,c-16]=v
        im=self.map_ax.imshow(z,origin="lower",extent=(15.5,31.5,-.5,31.5),interpolation="nearest",cmap="viridis")
        self.map_ax.set_title(data["layer"] or "Ожидание измерений");self.map_ax.set_xlabel("Столбец");self.map_ax.set_ylabel("Строка")
        self.fig.colorbar(im,ax=self.map_ax);self.canvas.draw_idle()
        if self.screenshot:
            path=self.screenshot;self.screenshot=None;QTimer.singleShot(400,lambda:(self.grab().save(str(path)),self.close()))
    def draw_curve(self,points):
        self.a2.clear()
        if not points:self.a2.set_title("Нет измеренных точек")
        else:
            from collections import defaultdict
            m=self.last["meta"];lut=m.get("threshold_voltage_mv",{}).get(m["config"]["comparators"][0])
            use_mv=self.axis.currentIndex()==1 and lut is not None
            if self.axis.currentIndex()==1 and lut is None:self.detail.setText("Шкала мВ отсутствует в метаданных V10.0; отображены коды.")
            groups=defaultdict(list)
            for s,g,y in points:
                x=lut[g] if use_mv else g
                if x is not None:groups["Фон" if s=="bg_sparse" else "Грубый поиск" if s=="search" else "Сигнал"].append((x,y))
            for s,values in groups.items():
                a=np.array(values);self.a2.scatter(a[:,0],a[:,1],s=7,label=s)
            self.a2.set_yscale("symlog",linthresh=1);self.a2.set_xlabel("Порог, мВ" if use_mv else "Код порогового ЦАП");self.a2.set_ylabel("Срабатывания");self.a2.legend()
            self.a2.set_title(f"{self.curve_args[1]} · {self.curve_args[3:]} · q{self.curve_args[2]}")
        self.canvas2.draw_idle()
    def closeEvent(self,event):
        self.closing=True;self.timer.stop();self.pool.shutdown(wait=False,cancel_futures=True);super().closeEvent(event)
