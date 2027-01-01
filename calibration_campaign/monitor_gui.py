"""Qt view for read-only KPX monitoring."""

from concurrent.futures import ThreadPoolExecutor
from html import escape
import json
from pathlib import Path
import time

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PyQt6.QtCore import QRectF, Qt, QTimer
from PyQt6.QtGui import QColor, QImage, QPainter, QPen, QLinearGradient
from PyQt6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFrame, QGridLayout,
    QHBoxLayout, QLabel, QMainWindow, QProgressBar, QPushButton, QScrollArea, QSizePolicy,
    QTableWidget, QTableWidgetItem, QToolTip, QVBoxLayout, QWidget, QTabWidget)

from .charge import charge_view, context_from_meta, factor, INJECTION_E_PER_MV
from .monitor_data import (LAYERS, MISSING, PIXEL_INDEX, Reader, campaign_list, campaign_scope,
                           interpret, layer_label, since)


BACKGROUND = "#101722"
PANEL = "#172232"
TEXT = "#e2eaf5"
MUTED = "#a9bad0"
BORDER = "#30445b"
CYAN = "#5cd6d5"
YELLOW = "#f4c274"
GREEN = "#3e9b86"
PURPLE = "#a98bdf"
COLORS = ("#203048","#50bca7","#efb763","#e0766f","#5180bc","#af79c9","#64cf92","#576579")
STYLE = f"""
QWidget {{ background: {BACKGROUND}; color: {TEXT}; font: 10pt 'DejaVu Sans'; }}
QFrame#card {{ background: {PANEL}; border: 1px solid {BORDER}; border-radius: 6px; }}
QFrame#card QLabel, QFrame#card QWidget#head {{ background: transparent; }}
QLabel#muted {{ color: {MUTED}; font-size: 9pt; }}
QLabel#title {{ color: {TEXT}; font-size: 17pt; font-weight: 700; }}
QLabel#cardTitle {{ color: {TEXT}; font-weight: 700; font-size: 10pt; }}
QComboBox, QPushButton, QDoubleSpinBox {{ background: #223247; border: 1px solid {BORDER};
 padding: 5px 8px; border-radius: 4px; }}
QPushButton:hover, QComboBox:hover {{ border-color: {CYAN}; }}
QProgressBar {{ border: 1px solid {BORDER}; border-radius: 4px; background: #202c3d;
 height: 15px; text-align:center; }}
QProgressBar::chunk {{ background: #356f78; border-radius: 3px; }}
QHeaderView::section {{ background: #24354b; border: 1px solid {BORDER}; padding: 4px; }}
QTableView {{ background: {PANEL}; gridline-color: {BORDER}; selection-background-color:#335170; }}
QToolTip {{ background: #24354b; color: {TEXT}; border: 1px solid {CYAN}; }}
"""


def display(value, digits=2):
    if value is None:
        return "N/A"
    try:
        if not np.isfinite(value):
            return "N/A"
    except TypeError:
        return str(value)
    return f"{value:.{digits}f}".rstrip("0").rstrip(".") if digits else str(int(value))


def duration(value):
    if value is None:
        return "N/A"
    seconds = max(0,int(value))
    hours, seconds = divmod(seconds,3600)
    minutes, seconds = divmod(seconds,60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def label(text="", name=None):
    item = QLabel(text)
    if name:
        item.setObjectName(name)
    return item


def card(title):
    box = QFrame()
    box.setObjectName("card")
    layout = QVBoxLayout(box)
    layout.setContentsMargins(11,8,11,8)
    layout.addWidget(label(title,"cardTitle"))
    return box,layout


def configure_axes(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=MUTED,labelsize=7,length=2)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
    ax.xaxis.label.set_color(MUTED)
    ax.yaxis.label.set_color(MUTED)
    ax.grid(color=BORDER,alpha=.5,linewidth=.55)


class Matrix(QWidget):
    def __init__(self, selection):
        super().__init__()
        self.setMouseTracking(True)
        self.setMinimumSize(250,300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding,QSizePolicy.Policy.Expanding)
        self.selection = selection
        self.layer = "count"
        self.data = {}
        self.pixel = (16,0)
        self.fixed = False
        self.bound = (0.,1.)
        self.raster = None
        self.rect = QRectF()

    def update_map(self, data, layer, fixed, pixel, *, refreeze=False):
        self.data,self.layer,self.fixed,self.pixel = data,layer,fixed,pixel
        values = data.get("layers",{}).get(layer,MISSING)
        unit = LAYERS[layer][1]
        defined = LAYERS[layer][2]
        if data.get("display_charge") and unit=="мВ":
            unit="e⁻ (оц.)"
            if defined: defined=tuple(x*data["charge_factor"] for x in defined) if np.isfinite(data["charge_factor"]) else None
        finite = np.isfinite(values)
        if fixed and not refreeze:
            bound = self.bound
        elif fixed and refreeze and finite.any():
            lo,hi=float(values[finite].min()),float(values[finite].max())
            bound=(lo,hi) if lo!=hi else (lo,lo+1.)
        elif finite.any():
            lo,hi = float(values[finite].min()),float(values[finite].max())
            bound = (lo,hi) if lo!=hi else (lo,lo+1.)
        else:
            bound = defined or (0.,1.)
        self.bound = bound
        from matplotlib import colormaps
        image = np.zeros((len(values),3),dtype=np.uint8)
        image[:] = (33,42,55)
        if layer=="state":
            palette = np.array([QColor(c).getRgb()[:3] for c in COLORS],dtype=np.uint8)
            image[finite] = palette[values[finite].astype(int).clip(0,7)]
        elif layer in ("automaton","origin","fit_status"):
            palette=colormaps["tab20"](np.linspace(0,1,20),bytes=True)[:,:3]
            image[finite]=palette[values[finite].astype(int).clip(0,19)]
        elif layer in ("response","saturation"):
            palette = np.array([[46,69,101],[73,191,163] if layer=="response" else [240,174,79]],np.uint8)
            image[finite] = palette[(values[finite]>0).astype(int)]
        else:
            axis = np.clip((values[finite]-bound[0])/(bound[1]-bound[0]),0,1)
            palette = colormaps["coolwarm" if layer=="error" else "viridis"]
            image[finite] = palette(axis,bytes=True)[:,:3]
        for coord in data.get("meta",{}).get("masked",[]):
            j=PIXEL_INDEX.get(tuple(coord))
            if j is not None: image[j]=QColor(COLORS[7]).getRgb()[:3] if layer=="state" else (110,51,59)
        raster = image.reshape((32,16,3))
        self.raster = QImage(raster.data,16,32,48,QImage.Format.Format_RGB888).copy()
        if layer == "state":
            self.scale = "0 ноль · 1 отклик · 2 насыщение · 3 ошибка · 4 порог · 5 край · 6 готов · 7 маска"
        elif layer in ("automaton","origin","fit_status"):
            self.scale="Состояние и причина доступны при наведении"
        elif layer in ("response","saturation"):
            self.scale = "0 - нет   1 - да   N/A - нет данных"
        else:
            self.scale = f"{display(bound[0])} ... {display(bound[1])} {unit} | серый N/A | красный: маска"
        self.update()

    def paintEvent(self,event):
        painter = QPainter(self)
        painter.fillRect(self.rect_of_widget(),QColor(PANEL))
        height = max(32,self.height()-59)
        width = min(max(16,self.width()-90),height/2)
        left = max(28,(self.width()-width)/2-12)
        self.rect = QRectF(left,24,width,height)
        if self.raster is not None:
            painter.drawImage(self.rect,self.raster)
        painter.setPen(QPen(QColor(BORDER),.8))
        painter.drawRect(self.rect)
        dx,dy = self.rect.width()/16,self.rect.height()/32
        painter.setPen(QColor(MUTED))
        for col in (16,20,24,28,31):
            painter.drawText(int(left+(col-16+.5)*dx)-7,17,str(col))
        for row in (0,4,8,12,16,20,24,28,31):
            painter.drawText(int(left)-24,int(24+(row+.68)*dy),str(row))
        painter.drawText(5,15,"Столбец")
        painter.drawText(5,int(self.height())-18,"Строка")
        units = getattr(self,"scale","N/A")
        painter.drawText(QRectF(5,self.height()-28,self.width()-10,27),
                         Qt.AlignmentFlag.AlignRight|Qt.TextFlag.TextWordWrap,units)
        if self.layer not in ("state","automaton","origin","fit_status","response","saturation"):
            from matplotlib import colormaps
            cmap=colormaps["coolwarm" if self.layer=="error" else "viridis"]
            bar=QRectF(left+width+9,24,12,height)
            grad=QLinearGradient(bar.left(),bar.bottom(),bar.left(),bar.top())
            for frac in np.linspace(0,1,16):
                r,g,b,_=cmap(float(frac))
                grad.setColorAt(float(frac),QColor.fromRgbF(r,g,b))
            painter.fillRect(bar,grad)
            for frac in (0.,.5,1.):
                value=self.bound[0]+frac*(self.bound[1]-self.bound[0])
                painter.setPen(QColor(TEXT))
                painter.drawText(int(bar.right()+3),int(bar.bottom()-frac*height+4),display(value,1))
        elif self.layer in ("state","response","saturation"):
            palette=COLORS if self.layer=="state" else ("#2e4565","#49bfa3" if self.layer=="response" else "#f0ae4f")
            for i,color in enumerate(palette):
                yy=24+i*18
                painter.fillRect(QRectF(left+width+9,yy,12,12),QColor(color))
                painter.setPen(QColor(TEXT))
                painter.drawText(int(left+width+24),int(yy+10),str(i))
        column,row = self.pixel
        painter.setPen(QPen(QColor("#ffffff"),1.4))
        painter.drawRect(QRectF(left+(column-16)*dx,24+row*dy,dx,dy))
        painter.end()

    def rect_of_widget(self):
        return QWidget.rect(self)

    def coordinates(self,event):
        p = event.position()
        if not self.rect.contains(p):
            return None
        return (min(31,16+int((p.x()-self.rect.left())*16/self.rect.width())),
                min(31,int((p.y()-self.rect.top())*32/self.rect.height())))

    def mousePressEvent(self,event):
        coordinates = self.coordinates(event)
        if coordinates:
            self.selection(coordinates)

    def mouseMoveEvent(self,event):
        coordinates = self.coordinates(event)
        if not coordinates:
            QToolTip.hideText()
            return
        i = PIXEL_INDEX[coordinates]
        layers = self.data.get("layers",{})
        mode = self.data.get("mode",("N/A","N/A"))
        if list(coordinates) in self.data.get("meta",{}).get("masked",[]) or coordinates in self.data.get("meta",{}).get("masked",[]):
            QToolTip.showText(event.globalPosition().toPoint(),f"Столбец {coordinates[0]}, строка {coordinates[1]}: исключен (MASK=0, TST_EN=0)",self)
            return
        charge=self.data.get("display_charge")
        out = [f"<b>Столбец {coordinates[0]} · строка {coordinates[1]}</b>",
               f"{mode[0]} / {mode[1]} | цель {display(self.data.get('target'))} "+("e⁻ (отн. цели)" if charge else "мВ")]
        for name,(title,units,_) in LAYERS.items():
            value = layers.get(name,MISSING)[i]
            if np.isfinite(value):
                out.append(f"{title} · {display(layer_label(self.data,name,value))} {'e⁻ (оц.)' if charge and units=='мВ' else units}")
        stamp = self.data.get("progress",{}).get("utc","N/A")
        out.append(f"Обновление · {escape(stamp)}")
        QToolTip.showText(event.globalPosition().toPoint(),"<br>".join(out),self)


class Graphs(FigureCanvasQTAgg):
    def __init__(self, overview=False):
        self.figure = Figure(facecolor=PANEL,layout="constrained",
                             figsize=(3.3,2.7) if overview else (3.3,3.2))
        super().__init__(self.figure)
        self.overview = overview
        self.axes = self.figure.subplots(3 if overview else 2,1,squeeze=False).ravel()
        self.setMinimumHeight(225 if overview else 275)
        for ax in self.axes:
            configure_axes(ax)
        a,b = self.axes[:2]
        if overview:
            self.lines = (a.plot([],[],color=CYAN,drawstyle="steps-mid",label="После контроля")[0],
                          a.plot([],[],color=YELLOW,drawstyle="steps-mid",label="Опора NUM 16")[0],
                          b.plot([],[],color=PURPLE,drawstyle="steps-mid",label="Выбранный NUM")[0],
                          self.axes[2].plot([],[],color=GREEN,drawstyle="steps-mid",label="Ошибка")[0])
            a.set_xlabel("Порог, мВ")
            b.set_xlabel("Код NUM")
            self.axes[2].set_xlabel("Ошибка к цели, мВ")
        else:
            self.lines = (a.plot([],[],".",color=CYAN,label="Первый повтор")[0],
                          a.plot([],[],"x",color=YELLOW,ms=4,label="Последующие")[0],
                          b.plot([],[],"o-",color=CYAN,ms=3,label="Измерено")[0],
                          b.plot([],[],":",color=PURPLE,label="Прогноз")[0],
                          b.plot([],[],"--",color=YELLOW,label="Цель")[0],
                          b.plot([],[],"o",color=GREEN,ms=8,label="Рекомендованный NUM")[0],
                          a.plot([],[],"o",mfc="none",mec=PURPLE,ms=3,label="Расчетный ноль")[0],
                          a.plot([],[],"+",color=GREEN,ms=4,label="Фоновый контроль")[0])
            self.scurve_lines=(
                a.plot([],[],"s",mfc="none",mec="#dceaf2",ms=4,label="Грубый поиск")[0],
                a.plot([],[],":",color="#a9bad0",lw=1.,label="Шумовая опора")[0],
                a.plot([],[],"^",color=PURPLE,ms=4,label="Поиск шума")[0],
                a.plot([],[],"D",color="#e78166",ms=4,label="Доп. повтор")[0],
                a.plot([],[],"v",mfc="none",mec="#f5d166",ms=6,label="Опорные G")[0],
            )
            self.band=[]
            self.crossover=[]
            a.set_xlabel("Глобальный код G")
            a.set_ylabel("Счет, событий")
            b.set_xlabel("Локальный код NUM")
            b.set_ylabel("Порог, мВ")
        for ax in self.axes:
            ax.legend(loc="best",facecolor=PANEL,edgecolor=BORDER,labelcolor=TEXT,fontsize=6)
        self.zoom_saved={}
        self.mpl_connect("scroll_event",self.preview_zoom)
        self.mpl_connect("key_release_event",self.reset_zoom)
        self.mpl_connect("figure_leave_event",self.reset_zoom)

    def preview_zoom(self,event):
        if event.inaxes is None or event.key not in ("control","ctrl","shift","ctrl+shift","control+shift"):
            return
        ax=event.inaxes
        self.zoom_saved.setdefault(ax,(ax.get_xlim(),ax.get_ylim()))
        scale=0.8 if event.step>0 else 1.25
        if event.key in ("control","ctrl","ctrl+shift","control+shift") and event.xdata is not None:
            lo,hi=ax.get_xlim(); x=event.xdata
            ax.set_xlim(x+(lo-x)*scale,x+(hi-x)*scale)
        if "shift" in event.key and event.ydata is not None:
            lo,hi=ax.get_ylim(); y=event.ydata
            if ax.get_yscale()=="log" and y>0 and lo>0:
                ax.set_ylim(y*(lo/y)**scale,y*(hi/y)**scale)
            elif ax.get_yscale()=="linear":
                ax.set_ylim(y+(lo-y)*scale,y+(hi-y)*scale)
        self.draw_idle()

    def reset_zoom(self,event=None):
        for ax,(x,y) in self.zoom_saved.items():
            ax.set_xlim(x); ax.set_ylim(y)
        self.zoom_saved.clear()
        self.draw_idle()

    def draw_data(self, data, voltage_axis=False):
        charge=data.get("display_charge",False)
        if self.overview:
            self.axes[0].set_xlabel("Порог относительно цели, e⁻ (оц.)" if charge else "Порог, мВ")
            self.axes[2].set_xlabel("Ошибка к цели, e⁻ (оц.)" if charge else "Ошибка к цели, мВ")
        else:
            self.axes[1].set_ylabel("Порог относительно цели, e⁻ (оц.)" if charge else "Порог, мВ")
        viewport={ax:(ax.get_xlim(),ax.get_ylim()) for ax in self.zoom_saved}
        if hasattr(self,"zero_display"):
            self.zero_display.remove()
            del self.zero_display
        if self.overview:
            layers = data.get("layers",{})
            table = data.get("reference_table",{}).get("center")
            samples = (layers.get("threshold",MISSING),table[:,16] if table is not None else MISSING,
                       layers.get("recommended",MISSING),layers.get("error",MISSING))
            for line,values in zip(self.lines,samples):
                v = values[np.isfinite(values)]
                if len(v):
                    counts,edges=np.histogram(v,bins=min(22,max(4,len(v)//4)))
                    line.set_data((edges[1:]+edges[:-1])/2,counts)
                else:
                    line.set_data([],[])
        else:
            curve = data.get("curve",{})
            g,v,r,c = zip(*curve["samples"]) if curve.get("samples") else ([],[],[],[])
            x=np.array(v if voltage_axis else g,float)
            repeat=np.array(r)
            c=np.asarray(c)
            detail=curve.get("signal_detail")
            v05=data.get("scan",{}).get("scurve_protocol")=="v05"
            for i,mask in enumerate((repeat==0,repeat==1 if v05 else repeat>0)):
                self.lines[i].set_data(x[mask],c[mask])
            for line,value in zip(self.lines[6:],(-1,-2)):
                mask=repeat==value
                line.set_data(x[mask],c[mask])
            for artist in (*self.band,*self.crossover):
                artist.remove()
            self.band.clear()
            self.crossover.clear()
            for i,mask in enumerate((repeat==-3,repeat==-5,repeat==-4,repeat>=2)):
                self.scurve_lines[i].set_data(x[mask],c[mask]) if v05 else self.scurve_lines[i].set_data([],[])
            self.scurve_lines[4].set_data([],[])
            if detail:
                voltage=data.get("voltage",[])
                def coord(g):
                    return voltage[g] if voltage_axis and 0<=g<len(voltage) else g
                for lo,hi in detail["intervals"]:
                    if lo>=0 and all(p is not None and np.isfinite(p) for p in (coord(lo),coord(hi))):
                        self.band.append(self.axes[0].axvspan(coord(lo),coord(hi),color=CYAN,alpha=.12))
                anchor=np.isin(g,detail["anchor_codes"])&(repeat==-3)
                self.scurve_lines[4].set_data(x[anchor],c[anchor])
                if voltage_axis:
                    for k in ("v10","v50","v90"):
                        for val in detail[k]:
                            if np.isfinite(val):
                                self.crossover.append(self.axes[0].axvline(val,ls="--" if k=="v50" else ":",
                                                                           color=YELLOW,alpha=.75,lw=.8))
            handles,labels=self.axes[0].get_legend_handles_labels()
            keep=[i for i,h in enumerate(handles) if hasattr(h,"get_xdata") and len(h.get_xdata())]
            self.axes[0].legend([handles[i] for i in keep],[labels[i] for i in keep],
                                loc="best",facecolor=PANEL,edgecolor=BORDER,labelcolor=TEXT,fontsize=6)
            self.axes[0].set_xlabel(("Порог, e⁻ (оц.; опора: "+data.get("charge_reference","нет")+")") if charge else "Порог по LUT, мВ" if voltage_axis else "Глобальный код G")
            self.axes[0].set_ylabel("Сигнальный счет" if data.get("scan",{}).get("signal") else "Шумовой счет")
            for line,k in zip(self.lines[2:4],("measured","forecast")):
                y=curve.get(k)
                line.set_data([],[]) if y is None else line.set_data(np.arange(len(y)),y)
            target=curve.get("target",np.nan)
            self.lines[4].set_data([0,31],[target,target]) if np.isfinite(target) else self.lines[4].set_data([],[])
            num=curve.get("recommended",np.nan)
            y=curve.get("measured")
            self.lines[5].set_data([num],[y[int(num)]]) if np.isfinite(num) and y is not None else self.lines[5].set_data([],[])
        # S-curves always use a logarithmic Y axis. Zero rows remain raw zero.
        if not self.overview:
            signal_curve=bool(data.get("scan",{}).get("signal") or data.get("scan",{}).get("role","").startswith(("signal","background")) or data.get("scan",{}).get("scurve_protocol"))
            ax=self.axes[0]
            ax.set_yscale("log" if signal_curve else "linear")
            if signal_curve:
                zero=np.isfinite(x)&(c==0)
                self.zero_display=ax.scatter(x[zero],np.full(int(zero.sum()),.5),s=11,marker="v",color="#cad5e0",label="0 отсчетов (уровень 0,5)")
                ax.set_ylabel("Счет, событий (лог.; ▽ = 0)")
        for ax in self.axes:
            ax.relim()
            ax.set_autoscalex_on(True)
            ax.autoscale_view()
        if not self.overview and signal_curve:
            self.axes[0].set_ylim(bottom=.4)
            if len(x):
                finite=x[np.isfinite(x)]
                if len(finite):
                    lo,hi=finite.min(),finite.max()
                    self.axes[0].set_xlim(lo-.5,hi+.5)
        for ax,(xx,yy) in viewport.items():
            self.zoom_saved[ax]=(ax.get_xlim(),ax.get_ylim())
            ax.set_xlim(xx); ax.set_ylim(yy)
        self.draw_idle()


class Monitor(QMainWindow):
    def __init__(self, root, campaign, settings, capture=None):
        super().__init__()
        self.setWindowTitle("KPX Calibration Campaign Monitor")
        self.setStyleSheet(STYLE)
        self.resize(1380,900)
        self.root,self.selected,self.settings,self.capture = root,campaign,settings,capture
        self.snapshot = {}
        self.follow = True
        self.mode = None
        self.pixel = (16,0)
        self.method = None
        self.reader = Reader()
        self.read_pool = ThreadPoolExecutor(max_workers=1,thread_name_prefix="monitor-sql")
        self.calc_pool = (ThreadPoolExecutor(max_workers=1,thread_name_prefix="monitor-calc")
                          if settings.gui_workers==2 else self.read_pool)
        self.cache = {}
        self.reading = self.computing = None
        self.generation = 0
        self.last = self.last_status = self.last_stats = self.last_heavy = 0.
        self.penalty = 1.
        self.jobs = self.stale_jobs = self.failures = 0
        import psutil
        self.resources = psutil
        self.last_pressure = 0.
        self.build()
        self.populate_campaigns()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(min(250,int(settings.gui_progress_update_s*1000)))
        self.poll()

    def build(self):
        scroller=QScrollArea()
        scroller.setWidgetResizable(True)
        tabs=QTabWidget()
        tabs.addTab(scroller,"Мониторинг теста")
        from .monitor_analysis_v8 import AnalysisPane
        self.analysis_pane=AnalysisPane(lambda:self.selected)
        tabs.addTab(self.analysis_pane,"Анализ и сравнение")
        tabs.currentChanged.connect(lambda index:self.analysis_pane.reload() if index==1 else None)
        self.setCentralWidget(tabs)
        body=QWidget()
        grid=QGridLayout(body)
        grid.setContentsMargins(13,11,13,11)
        grid.setHorizontalSpacing(9)
        grid.setVerticalSpacing(8)
        grid.setColumnStretch(0,5)
        grid.setColumnStretch(1,6)
        grid.setColumnStretch(2,5)
        scroller.setWidget(body)
        heading=QHBoxLayout()
        heading.addWidget(label("KPX · Монитор измерительной кампании","title"))
        heading.addStretch()
        self.campaigns=QComboBox()
        self.campaigns.setMinimumWidth(295)
        self.campaigns.currentIndexChanged.connect(self.choose_campaign)
        heading.addWidget(self.campaigns)
        refresh=QPushButton("Обновить список")
        refresh.clicked.connect(self.populate_campaigns)
        heading.addWidget(refresh)
        grid.addLayout(heading,0,0,1,3)
        info,layout=card("Состояние и ход измерений")
        self.status=label("Загрузка метаданных","muted")
        self.status.setWordWrap(True)
        self.counts=label("N/A")
        self.counts.setWordWrap(True)
        self.progress=QProgressBar()
        self.progress.setFormat("Нет измерительного плана")
        layout.addWidget(self.status)
        layout.addWidget(self.counts)
        layout.addWidget(self.progress)
        self.timing=label("N/A","muted")
        self.timing.setWordWrap(True)
        layout.addWidget(self.timing)
        self.adaptive_info=label("","muted")
        self.adaptive_info.setWordWrap(True)
        self.adaptive_info.hide()
        layout.addWidget(self.adaptive_info)
        grid.addWidget(info,1,0,1,3)

        matrix_card,ml=card("Матрица 32 × 16")
        controls=QHBoxLayout()
        self.layers=QComboBox()
        for key,(title,_,_) in LAYERS.items():
            self.layers.addItem(title,key)
        self.layers.currentIndexChanged.connect(lambda: self.update_matrix(True))
        controls.addWidget(self.layers,1)
        self.fixed=QCheckBox("Фиксировать шкалу")
        self.fixed.toggled.connect(lambda: self.update_matrix(True))
        controls.addWidget(self.fixed)
        ml.addLayout(controls)
        self.matrix=Matrix(self.choose_pixel)
        ml.addWidget(self.matrix,1)
        grid.addWidget(matrix_card,2,0)

        graph_card,gl=card("Характеристики выбранного пикселя")
        pc=QHBoxLayout()
        self.pixel_title=label("Столбец 16 · строка 0","muted")
        pc.addWidget(self.pixel_title,1)
        self.units=QComboBox()
        for title,unit in (("мВ","mv"),("Код G","code"),("e⁻ (оценка)","e")): self.units.addItem(title,unit)
        self.units.setToolTip("мВ: основной масштаб. e⁻: входной эквивалент по типичному модельному усилению ЗЧУ; пороги отсчитываются от опоры, не от 0 В.")
        self.units.currentIndexChanged.connect(self.change_units)
        pc.addWidget(self.units)
        self.signal=QCheckBox("S-кривая")
        self.signal.toggled.connect(self.recompute)
        pc.addWidget(self.signal)
        self.amplitude=QComboBox()
        for value in (80,40,20):
            self.amplitude.addItem(f"{value} мВ",value)
        self.amplitude.currentIndexChanged.connect(self.recompute)
        pc.addWidget(self.amplitude)
        gl.addLayout(pc)
        self.charge_note=label("","muted")
        self.charge_note.setWordWrap(True)
        gl.addWidget(self.charge_note)
        self.details=label("N/A","muted")
        self.details.setWordWrap(True)
        gl.addWidget(self.details)
        self.pixel_graphs=Graphs()
        gl.addWidget(self.pixel_graphs,1)
        grid.addWidget(graph_card,2,1)

        quality,ql=card("Статистика и качество")
        qc=QHBoxLayout()
        self.methods=QComboBox()
        self.methods.currentIndexChanged.connect(self.choose_method)
        qc.addWidget(self.methods,1)
        self.epsilon=QDoubleSpinBox()
        self.epsilon.setRange(.1,50)
        self.epsilon.setValue(2.)
        self.epsilon.setSuffix(" мВ")
        self.epsilon.setToolTip("Допуск для отображения Q_cal")
        self.epsilon.valueChanged.connect(self.recompute)
        qc.addWidget(self.epsilon)
        ql.addLayout(qc)
        self.statistics=label("N/A","muted")
        self.statistics.setWordWrap(True)
        ql.addWidget(self.statistics)
        self.overview=Graphs(overview=True)
        ql.addWidget(self.overview,1)
        grid.addWidget(quality,2,2)

        regime,rl=card("Аппаратные режимы и события")
        self.modes=QTableWidget(0,0)
        self.mode_scope=((),())
        from PyQt6.QtWidgets import QHeaderView, QAbstractItemView
        self.modes.horizontalHeader().setMinimumSectionSize(124)
        self.modes.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.modes.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Fixed)
        self.modes.verticalHeader().setDefaultSectionSize(30)
        self.modes.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.modes.horizontalScrollBar().rangeChanged.connect(self.resize_mode_table)
        self.modes.hide()
        self.modes.cellClicked.connect(self.choose_mode)
        rl.addWidget(self.modes)
        row=QHBoxLayout()
        self.events=label("N/A","muted")
        self.events.setWordWrap(True)
        row.addWidget(self.events,1)
        follow=QPushButton("Следить за текущим режимом")
        follow.clicked.connect(self.follow_mode)
        row.addWidget(follow)
        rl.addLayout(row)
        grid.addWidget(regime,3,0,1,3)
        grid.setRowStretch(2,1)

    def populate_campaigns(self):
        existing=campaign_list(self.root)
        options={p:meta for p,meta in existing}
        if self.selected and self.selected not in options:
            from .storage import read_json
            options[self.selected]=read_json(self.selected/"metadata"/"campaign.json",{}) or {}
        self.campaigns.blockSignals(True)
        self.campaigns.clear()
        if self.selected is None:
            active=[p for p,meta in existing if meta.get("acquisition_status")=="running"]
            self.selected=active[0] if len(active)==1 else existing[0][0] if len(existing)==1 else None
        self.campaigns.addItem("Выберите кампанию",None)
        for path,meta in options.items():
            self.campaigns.addItem(f"{path.name} · {meta.get('mode','N/A')} · {meta.get('acquisition_status','N/A')}",str(path))
        idx = self.campaigns.findData(str(self.selected)) if self.selected else 0
        self.campaigns.setCurrentIndex(max(0,idx))
        self.campaigns.blockSignals(False)
        self.update_modes(dict(meta=options.get(self.selected,{}) or {}))
        self.recompute()

    def choose_campaign(self):
        path=self.campaigns.currentData()
        self.selected=Path(path) if path else None
        self.snapshot={}
        self.method=None
        self.mode=None
        self.follow=True
        from .storage import read_json
        try:
            meta=read_json(self.selected/"metadata"/"campaign.json",{}) if self.selected else {}
        except (OSError,ValueError):
            meta={}
        self.update_modes(dict(meta=meta or {}))
        self.recompute()

    def choose_method(self):
        self.method=self.methods.currentData()
        self.recompute()

    def choose_pixel(self, pixel):
        self.pixel=pixel
        self.update_matrix()
        self.recompute()

    def choose_mode(self,row,col):
        comps,codes=self.mode_scope
        if not (0<=row<len(comps) and 0<=col<len(codes)):
            return
        self.mode=(comps[row],codes[col])
        self.follow=False
        self.recompute()

    def follow_mode(self):
        self.follow=True
        self.recompute()

    def recompute(self):
        self.generation+=1
        self.last=0

    def poll(self):
        now=time.monotonic()
        if self.reading and self.reading[0].done():
            future,version,status_only,start=self.reading
            self.reading=None
            try:
                data=future.result()
            except Exception as error:
                self.failures+=1
                self.penalty=min(8,self.penalty*1.35)
                self.events.setText(f"Чтение отложено · {error}")
            else:
                if time.monotonic()-start>.20:
                    self.penalty=min(8,self.penalty*1.2)
                if version==self.generation:
                    self.update_status(data)
                    if not status_only and not self.computing:
                        self.computing=(self.calc_pool.submit(interpret,data,self.epsilon.value(),self.cache),version)
                if not status_only and version!=self.generation:
                    self.stale_jobs+=1
        if self.computing and self.computing[0].done():
            future,version=self.computing
            self.computing=None
            try:
                data=future.result()
            except Exception as error:
                self.failures+=1
                self.events.setText(f"Обработка отложена · {error}")
            else:
                if version==self.generation:
                    self.snapshot=data
                    self.jobs+=1
                    self.update_content()
        if not self.selected or self.reading or self.computing:
            return
        if now-self.last_pressure>5:
            self.last_pressure=now
            pressure=(self.resources.cpu_percent()>85 or self.resources.virtual_memory().available<256*2**20
                      or (self.snapshot.get("progress",{}).get("wal_bytes") or 0)>64*2**20)
            self.penalty=min(8,self.penalty*1.3) if pressure else max(1,self.penalty*.9)
        if now-self.last>self.settings.gui_matrix_update_s*self.penalty:
            full=True
            self.last=self.last_status=now
        elif now-self.last_status>self.settings.gui_progress_update_s:
            full=False
            self.last_status=now
        else:
            return
        heavy = full and self.settings.gui_heavy_analysis and now-self.last_heavy>=self.settings.gui_analysis_update_s
        if heavy:
            self.last_heavy=now
        self.reading=(self.read_pool.submit(self.reader.read,self.selected,self.root,
                         None if self.follow else self.mode,self.method,self.pixel,
                         status_only=not full,heavy=heavy,prefer_signal=self.signal.isChecked(),
                         signal_amplitude=self.amplitude.currentData()),self.generation,not full,now)

    def update_status(self,data):
        meta,p=data.get("meta",{}),data.get("progress",{})
        state=data.get("status","источник недоступен")
        slug=meta.get("id","N/A")
        software=meta.get("software_version","v01" if meta else "N/A")
        reference=p.get("reference") or {}
        stage=p.get("phase","N/A")
        self.status.setText(f"{slug} · {software} · {meta.get('mode','N/A')} · {meta.get('source','N/A')} · "
                            f"{state}    |    {p.get('comparator','N/A')}/{p.get('bias_code','N/A')} · {stage}")
        progress_count=reference.get("unique_points_done",p.get("committed"))
        total=reference.get("unique_points_total",p.get("total"))
        self.counts.setText(f"G {display(p.get('global_code'),0)}  ·  NUM {display(p.get('num'),0)}  ·  "
                            f"повтор {display(p.get('repeat'),0)}  ·  этапы {p.get('saved_stages','N/A')}/{p.get('planned_stages') or 'N/A'}  ·  "
                            f"кадры {p.get('group_shots_session','N/A')}  ·  исключено {reference.get('skipped','N/A')}  ·  "
                            f"отсчеты {p.get('pixel_samples_session','N/A')}  ·  ошибки {p.get('failed_or_uncertain_campaign','N/A')}")
        self.progress.setRange(0,1000)
        if state=="завершено":
            self.progress.setValue(1000)
            self.progress.setFormat("Кампания завершена")
        elif progress_count is not None and total:
            self.progress.setValue(int(1000*min(progress_count,total)/total))
            units="уник. точек" if "unique_points_total" in reference else "операций скана"
            self.progress.setFormat(f"{progress_count}/{total} {units}   %p%")
        else:
            self.progress.setValue(0)
            self.progress.setFormat("Нет сохраненного прогресса")
        age=since(meta.get("created"))
        if state=="завершено":
            age=p.get("elapsed_session_s")
        self.timing.setText(f"Физ. кадры {p.get('group_shots_session','N/A')} · логич. {p.get('logical_observations_session','N/A')} · повторно использовано {p.get('reused_observations_session','N/A')}    ·    "
                            f"Длительность {duration(age)}    ·    кадр {display(p.get('recent_frame_s'),3)} с    ·    "
                            f"ETA скана {duration(p.get('eta_s'))}    ·    ETA кампании {duration(p.get('campaign_eta_s'))}    ·    "
                            f"данные {p.get('utc','N/A')}")
        a=p.get("adaptive") or {}
        self.adaptive_info.setVisible(bool(a))
        if a:
            states=a.get("states",{})
            total=a.get("group",0)
            reduction=a.get("skipped_readouts",0)/max(1,a.get("readouts",0)+a.get("skipped_readouts",0))
            self.adaptive_info.setText(
                f"Группа чтения {a.get('read_slots',0)}/{total} · исследовано {a.get('examined',0)} · осталось {a.get('left',0)} · "
                f"кадры {a.get('frames',0)} · исключено GET_PIXEL {a.get('skipped_readouts',0)} ({reduction:.1%}) · "
                f"исключено shutter {a.get('skipped_shots',0)} · пропущено повторов {a.get('skipped_repeats',0)}\n"
                f"Поиск {states.get('search',0)} · максимум {states.get('peak',0)} · спад {states.get('falling',0)} · "
                f"готово {states.get('complete',0)} · аномалия {states.get('anomalous',0)} · "
                f"без отклика {states.get('no_response',0)} · неполных {states.get('incomplete_profile',states.get('incomplete',0))}\n"
                f"Обмен {display(a.get('hardware_s'),3)} с · решения {display(a.get('compute_s'),3)} с · "
                f"ожидание вычислений {display(a.get('float_wait_s'),3)} с · "
                f"работники {a.get('workers_busy',0)} · очередь записи {a.get('save_queue',0)}")
            if "separated" in a:
                self.adaptive_info.setText(self.adaptive_info.text()+
                    f"\nРаздельно {a['separated']} · сплошное {a['continuous']} · "
                    f"переходы {a.get('first_complete',0)}/{a.get('second_complete',0)} · "
                    f"физически полных {a.get('physical',0)} · неоднозначных {a.get('ambiguous',0)} · "
                    f"доп. отсчетов {a.get('additional_repeats',0)} · фон {a.get('background_frames',0)}")
                self.adaptive_info.setToolTip("\n".join(f"{key} · {value}" for key,value in
                                                       a.get("reasons",{}).items()))
        self.events.setText(data.get("warning") or meta.get("last_error") or meta.get("analysis_error") or
                            f"{state} · {stage} · обновление {p.get('utc','N/A')}")
        self.update_modes(data)

    def resize_mode_table(self,*_):
        if not self.modes.rowCount():
            return
        horizontal=self.modes.horizontalScrollBar()
        bar=horizontal.sizeHint().height() if horizontal.maximum()>0 else 0
        height=(self.modes.horizontalHeader().sizeHint().height()
                + sum(self.modes.rowHeight(i) for i in range(self.modes.rowCount()))
                + 2*self.modes.frameWidth()+bar+2)
        self.modes.setFixedHeight(height)

    def update_modes(self,data):
        meta=data.get("meta",{})
        scope=campaign_scope(meta)
        comps,codes=scope
        if scope!=self.mode_scope:
            self.mode_scope=scope
            self.modes.clear()
            self.modes.setRowCount(len(comps))
            self.modes.setColumnCount(len(codes))
            self.modes.setVerticalHeaderLabels(comps)
            self.modes.setHorizontalHeaderLabels([str(c) for c in codes])
            for i,current in enumerate(codes):
                context=(meta.get("current_model_context") or {}).get(str(current),{})
                tip=f"Код DAC_CMP_BIAS_LSB: {current}"
                if context.get("policy")=="interpolated_frozen_anchors":
                    tip+=f" · интерполяция моделей между {context['lower']} и {context['upper']}"
                self.modes.horizontalHeaderItem(i).setToolTip(tip)
            self.modes.setVisible(bool(comps and codes))
            self.resize_mode_table()
        stages=meta.get("stages",{})
        refs=data.get("references") or self.snapshot.get("references",{})
        pilots=data.get("pilots") or self.snapshot.get("pilots",set())
        for row,comp in enumerate(comps):
            for col,current in enumerate(codes):
                key=f"{comp[-1]}{current}"
                subset={name:d for name,d in stages.items() if name.endswith("/"+key)}
                if any(d.get("status")=="interrupted" for d in subset.values()):
                    state,color="Ошибка","#633940"
                elif any(d.get("status")=="running" for d in subset.values()):
                    state,color="Выполняется","#36557d"
                elif subset.get(f"scurves/{key}",{}).get("status")=="complete":
                    state,color="S-кривые готовы","#284b4b"
                elif refs.get(key)=="True":
                    state,color="Эталон · предупреждение","#5e4d32"
                elif subset.get(f"verification/{key}",{}).get("status")=="complete":
                    state,color="Контроль готов","#284b4b"
                elif key in refs or subset.get(f"reference/{key}",{}).get("status")=="complete":
                    state,color="Эталон готов","#284b4b"
                elif subset.get(f"fast/{key}",{}).get("status")=="complete":
                    state,color="Калибровка готова","#364964"
                elif key in pilots:
                    state,color="Пилот готов","#394362"
                else:
                    state,color="Ожидает","#202c3d"
                old=self.modes.item(row,col)
                if old is None:
                    old=QTableWidgetItem()
                    self.modes.setItem(row,col,old)
                if old.text()!=state:
                    old.setText(state)
                    old.setBackground(QColor(color))
                old.setToolTip("\n".join(f"{n} · {d.get('status')}" for n,d in subset.items()) or state)

    def update_content(self):
        data=self.display_snapshot()
        self.methods.blockSignals(True)
        methods=data.get("methods",[])
        if methods!=[self.methods.itemData(i) for i in range(self.methods.count())]:
            self.methods.clear()
            for code in methods:
                self.methods.addItem("NUM 16 · initial" if code=="initial" else code,code)
        self.methods.setCurrentIndex(self.methods.findData(data.get("method")))
        self.methods.blockSignals(False)
        self.update_matrix()
        self.update_graphs()
        s=data.get("stats")
        if s and time.monotonic()-self.last_stats>=self.settings.gui_analysis_update_s:
            self.last_stats=time.monotonic()
            unit="e⁻ (оц.; отн. цели)" if data.get("display_charge") else "мВ"
            self.statistics.setText(
                f"Отклик {s['response']}/{s['n']} · порог {s['threshold_n']}/{s['n']} · аппроксимация {s['fit_good']}\n"
                f"Насыщение {s['saturated']} · ошибки чтения {s['read_errors']}\n"
                f"Порог, {unit} · среднее {display(s['mean'])} · медиана {display(s['median'])} · RMS {display(s['rms'])} · σ {display(s['std'])}\n"
                f"Медиана ширины {display(s['width'])} {('e⁻ (ENC оц.)' if data.get('display_charge') else 'мВ')} · n={s['width_n']}\n"
                f"Попадания 0,5 / 1 / 2 / 5 мВ · "
                + (" / ".join(str(x) for x in s["tolerances"]) if s["error_n"] else "N/A")
                + f" · n={s['error_n']}")
            self.overview.draw_data(data)
        self.update_modes(data)
        if self.capture and self.jobs==1:
            QTimer.singleShot(500,self.take_screenshot)

    def display_snapshot(self):
        if self.units.currentData()=="e":
            return charge_view(self.snapshot,PIXEL_INDEX.get(self.pixel,-1))
        return self.snapshot

    def change_units(self,*_):
        if not hasattr(self,"overview") or not hasattr(self,"modes"): return
        self.last_stats=-1e30
        for g in (self.pixel_graphs,self.overview): g.reset_zoom()
        self.update_content()
        self.update_matrix(True)

    def update_graphs(self):
        data=self.display_snapshot()
        self.pixel_graphs.draw_data(data,self.units.currentData()!="code")
        layer=data.get("layers",{})
        i=PIXEL_INDEX[self.pixel]
        quality=" · ".join(f"{title} {display(layer.get(key,MISSING)[i])}" for key,title in
                            (("coverage","Q_data"),("fit","Q_fit"),("calibration","Q_cal"),
                             ("trim_quality","Q_trim"),("repeat","Q_repeat")))
        den=self.snapshot.get("trim_denominator")
        if den:
            quality+=f" · исследовано NUM {den}"
        value=layer.get("automaton",MISSING)[i]
        if np.isfinite(value):
            quality+=f"\n{layer_label(self.snapshot,'automaton',value)} · "
            quality+=f"G окончания {display(layer.get('g_end',MISSING)[i],0)} · "
            quality+=f"отсчеты {display(layer.get('real_reads',MISSING)[i],0)}"
        detail=data.get("curve",{}).get("signal_detail")
        if detail:
            quality+=f"\n{detail['detail_mode']} · {detail['plan_reason']} · {detail['profile_status']}"
            quality+="\nV- / V+   "+" · ".join("/".join(display(k,2) for k in detail[x])+(" e⁻ (оц.)" if data.get("display_charge") else " мВ")
                                                for x in ("v10","v50","v90"))
            quality+="\n"+" / ".join(detail["side_reason"])
        self.pixel_title.setText(f"Столбец {self.pixel[0]} · строка {self.pixel[1]} · {self.snapshot.get('method') or 'N/A'}")
        ctx=context_from_meta(data.get("meta",{}))
        f=factor(data.get("meta",{}))
        if self.units.currentData()=="e":
            self.charge_note.setText(
                f"GAIN={ctx.get('gain_code')}, G≈{display(ctx.get('gain_mv_per_ke'))} мВ/кэл (САПР, не измерено); "
                f"1 мВ ≈ {display(f,1)} e⁻. Опора: {data.get('charge_reference','N/A')} ({display(data.get('charge_reference_mv'))} мВ)."
                if np.isfinite(f) else "Пересчет недоступен: нет усиления для записанного кода GAIN.")
        else:
            self.charge_note.setText("")
        if self.pixel in {tuple(p) for p in data.get("meta",{}).get("masked",[])}:
            self.details.setText("Пиксель исключен из кампании; измерений и калибровки нет.")
        else:
            self.details.setText(quality+" · "+self.snapshot.get("fit_source","N/A"))
        # Amplitudes are injection voltage, not output-referred threshold.
        for j in range(self.amplitude.count()):
            value=self.amplitude.itemData(j)
            self.amplitude.setItemText(j,f"{value} мВ / ≈{value*INJECTION_E_PER_MV:.0f} e⁻" if self.units.currentData()=="e" else f"{value} мВ")

    def update_matrix(self, freeze=False):
        field=self.layers.currentData() or "count"
        self.matrix.update_map(self.display_snapshot(),field,self.fixed.isChecked(),self.pixel,refreeze=freeze)

    def take_screenshot(self):
        if self.capture:
            self.capture.parent.mkdir(exist_ok=True,parents=True)
            self.grab().save(str(self.capture))
            self.close()

    def closeEvent(self,event):
        self.timer.stop()
        self.analysis_pane.timer.stop()
        self.analysis_pane.pool.shutdown(wait=False,cancel_futures=True)
        self.read_pool.shutdown(wait=False,cancel_futures=True)
        if self.calc_pool is not self.read_pool:
            self.calc_pool.shutdown(wait=False,cancel_futures=True)
        event.accept()
