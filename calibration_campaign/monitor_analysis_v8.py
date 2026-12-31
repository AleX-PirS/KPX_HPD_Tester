"""Read-only flexible comparative view of published campaign results."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import html
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
from PyQt6.QtCore import QTimer
from PyQt6.QtWidgets import (QWidget,QVBoxLayout,QHBoxLayout,QComboBox,QLabel,
    QPushButton,QFileDialog,QTableWidget,QTableWidgetItem,QAbstractItemView)
from .storage import read_json
from .charge import charge_columns

DATASETS={
    "Пригодность всего канала":("joint/operational_summary.csv","Доля всех активных адресов, для которых каждый исследуемый компаратор попал в общий допуск. Прогноз и независимая проверка разделены."),
    "Совместная карта каналов":("joint/operational_channels.csv","Результаты по адресам. Отсутствие хотя бы одной строгой оценки не считается успешной калибровкой."),
    "Цена проверки общей карты":("joint/calibration_cost.csv","Фактически записанные кадры и время независимой проверки общей карты, без стоимости ранее измеренных эталонов."),
    "Выбор общего тока":("joint/recommended_current.csv","Ранжирование токов по доле пригодных каналов после совместной установки NUM. Не настройка рабочих окон."),
    "Общая составляющая":("joint/common_component.csv","Ковариации, общая и дифференциальная составляющие, пространственный тренд."),
    "Каналы для проверки":("joint/review_channels.csv","Общие и дифференциальные отклонения; без автоматической маскировки."),
    "ЗЧУ: три амплитуды":("csa/three_point_transfer.csv","Парные ветви, полуширина и середина, коэффициент передачи. Входной заряд номинальный, REF1/REF2 не измерены."),
    "ЗЧУ: корреляции каналов":("csa/within_channel_correlations.csv","Корреляции оценок коэффициента передачи и середины по компараторам одного адреса."),
    "Цена адаптивных повторов":("scurves/adaptive_repeat_audit.csv","Реальные кадры и отсчеты, экономия повторных чтений, охват и длительность; пропуск чтения не равен пропуску кадра."),

    "Точность калибровки":("metrics/accuracy.csv","Точность и охват. Сравнивайте одинаковые режим, бюджет, цель и тип оценки."),
    "Попарное сравнение":("metrics/paired.csv","Парные различия относительно опорной методики и доверительные интервалы."),
    "Цена методов":("timing/standalone_costs.csv","Отдельная стоимость методов; общие кадры и виртуальные запросы не следует суммировать с физическими."),
    "Операции":("timing/operation_totals.csv","Измеренные операции. Состав метрик зависит от источника."),
    "Траектории методов":("timing/trajectory_actions.csv","Запрашиваемые коды и бюджеты алгоритмов."),
    "Шумовые профили":("features/noise_profile_examples.csv","Шумовые кривые. Пересчет заряда возможен при наличии сохраненной опоры."),
    "Шумовые характеристики":("features/noise_results.csv","Оценки центров и ширины после независимого контрольного скана."),
    "Карты NUM":("maps/trim_maps.csv","Выбранные и фактически устанавливаемые коды; -1 означает отсутствие решения."),
    "S-кривые":("scurves/profile_examples.csv","Первичные примеры сигнального счета и фона; нули показаны на условном уровне 0,5."),
    "Параметры S-кривых":("scurves/parameters.csv","Уровни переходов, плато и ширина. Отсутствующие оценки не заменяются нулем."),
    "Коэффициент передачи":("scurves/gain.csv","Оценка наклона по нескольким тестовым амплитудам."),
    "Совместная цель":("joint/summary.csv","Оценка общего базового порога и штрафа за межкомпараторное рассогласование. Только прогноз по эталону."),
    "Совместные карты":("joint/candidate_maps.csv","Расчетные NUM; не установлены на микросхеме."),
    "Связь компараторов":("joint/within_cell_correlations.csv","Корреляции центров NUM=16 одного адреса, с числом пар."),
    "Пространственные градиенты":("joint/spatial_gradients.csv","Линейная карта тренда; остаточный RMSE оценивает нелинейную часть."),
    "Аномальные каналы":("joint/anomaly_candidates.csv","Рекомендации к проверке общей и дифференциальной составляющих. Автоматическая маскировка запрещена."),
}

def read_tables(paths,filename):
    items=[]
    for p in paths:
        f=Path(p)/filename
        if not f.is_file(): continue
        try:
            frame=pd.read_csv(f,low_memory=False)
        except pd.errors.EmptyDataError:
            continue
        meta=read_json(Path(p)/"metadata"/"campaign.json",{})
        if {"column","row"} <= set(frame.columns) and meta.get("masked"):
            from comparator_characterization.pixel_masks import exclude_bad_pixel_rows
            frame=exclude_bad_pixel_rows(frame,[tuple(x) for x in meta["masked"]])
        frame=charge_columns(frame,meta,filename)
        frame.insert(0,"campaign_id",Path(p).name)
        items.append(frame)
    return pd.concat(items,ignore_index=True) if items else pd.DataFrame()


class AnalysisPane(QWidget):
    def __init__(self,current):
        super().__init__()
        self.current=current
        self.extra=[]
        self.data=pd.DataFrame()
        self.visible=pd.DataFrame()
        self.pool=ThreadPoolExecutor(max_workers=1,thread_name_prefix="v8-analysis")
        self.job=None
        self.generation=0
        layout=QVBoxLayout(self)
        row=QHBoxLayout(); layout.addLayout(row)
        self.dataset=QComboBox()
        self.dataset.addItems(list(DATASETS))
        row.addWidget(self.dataset,2)
        for label,cb in (("Добавить кампанию",self.add),("Очистить сравнение",self.clear),("Обновить",self.reload),
                         ("Экспорт графика",self.export_graph),("Экспорт таблицы",self.export_csv),("Умный анализ",self.report)):
            b=QPushButton(label); b.clicked.connect(cb); row.addWidget(b)
        self.desc=QLabel(); self.desc.setWordWrap(True); layout.addWidget(self.desc)
        filters=QHBoxLayout(); layout.addLayout(filters)
        self.filters={}
        for key,title in (("comparator","Компаратор"),("bias_code","Ток"),("status","Режим"),("calibration_origin","Источник карты"),("evaluation","Тип оценки"),("goal","Цель"),("budget","Бюджет"),("method","Метод")):
            box=QComboBox(); box.setToolTip("Фильтр: "+title)
            filters.addWidget(QLabel(title)); filters.addWidget(box)
            box.currentIndexChanged.connect(self.render)
            self.filters[key]=box
        options=QHBoxLayout(); layout.addLayout(options)
        self.x=QComboBox(); self.y=QComboBox(); self.group=QComboBox(); self.kind=QComboBox()
        self.kind.addItems(["Точки","Линии","Распределение","ECDF","Карта / heatmap"])
        for label,box in (("X",self.x),("Y",self.y),("Группировка",self.group),("Вид",self.kind)):
            options.addWidget(QLabel(label)); options.addWidget(box,1)
            box.currentIndexChanged.connect(self.render)
        self.figure=Figure(layout="constrained")
        self.canvas=FigureCanvasQTAgg(self.figure)
        layout.addWidget(NavigationToolbar2QT(self.canvas,self))
        layout.addWidget(self.canvas,4)
        self.table=QTableWidget()
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        layout.addWidget(self.table,3)
        self.status=QLabel(); self.status.setWordWrap(True); layout.addWidget(self.status)
        self.dataset.currentIndexChanged.connect(self.reload)
        self.timer=QTimer(self); self.timer.timeout.connect(self.poll); self.timer.start(250)
        self.reload()

    def paths(self):
        return list(dict.fromkeys([Path(p) for p in [self.current(),*self.extra] if p]))

    def add(self):
        p=QFileDialog.getExistingDirectory(self,"Каталог результатов кампании")
        if p:
            self.extra.append(Path(p)); self.reload()
    def clear(self):
        self.extra=[]; self.reload()
    def reload(self,*_):
        self.generation+=1
        self.desc.setText(DATASETS[self.dataset.currentText()][1]+" Поля *_est_e: расчет по номинальному GAIN (САПР); *_injected_e: 10 фФ и амплитуда инжекции. Отсутствующая опора или усиление дают N/A.")
        self.status.setText("Загрузка опубликованных таблиц. Первичная база не изменяется.")
        if self.job is None:
            self._submit()
    def _submit(self):
        g=self.generation
        self.job=(g,self.pool.submit(read_tables,self.paths(),DATASETS[self.dataset.currentText()][0]))
    def poll(self):
        if self.job and self.job[1].done():
            g,f=self.job; self.job=None
            try:
                result=f.result()
            except Exception as e:
                self.status.setText("Не удалось прочитать таблицу: "+str(e))
                return
            if g!=self.generation:
                self._submit(); return
            self.data=result
            self.reset_options()
    def reset_options(self):
        numeric=list(self.data.select_dtypes(include=np.number).columns)
        for k,b in self.filters.items():
            b.blockSignals(True); b.clear(); b.addItem("Все",None)
            if k in self.data:
                for v in sorted(self.data[k].dropna().unique(),key=str): b.addItem(str(v),v)
            b.setEnabled(k in self.data); b.blockSignals(False)
        for b in (self.x,self.y,self.group):
            b.blockSignals(True); b.clear()
        self.x.addItems(numeric); self.y.addItems(numeric)
        self.x.setToolTip("Выбирайте *_est_e для эквивалента в электронах, *_injected_e для заряда инжекции. Исходные мВ сохранены.")
        self.y.setToolTip(self.x.toolTip())
        self.group.addItem("Без группировки",None)
        for k in ("method","comparator","bias_code","campaign_id","status","calibration_origin","amplitude_mv","penalty"):
            if k in self.data: self.group.addItem(k,k)
        for b,preferred in ((self.x,("mean_actions","voltage_mv","column","bias_code","target_mv")),
                            (self.y,("rmse_mv","signal_count","accepted_mv","selected_num","fraction_all"))):
            value=next((x for x in preferred if x in numeric),None)
            if value: b.setCurrentText(value)
        if self.group.findData("method")>=0: self.group.setCurrentIndex(self.group.findData("method"))
        for b in (self.x,self.y,self.group): b.blockSignals(False)
        self.render()

    def render(self,*_):
        d=self.data
        for key,b in self.filters.items():
            if key in d and b.currentData() is not None: d=d[d[key]==b.currentData()]
        self.visible=d
        self.figure.clear()
        ax=self.figure.add_subplot(111)
        x,y=self.x.currentText(),self.y.currentText()
        if not d.empty and y in d:
            group=self.group.currentData()
            items=d.groupby(group,dropna=False) if group in d else [("Все",d)]
            for name,g in items:
                v=g[y].dropna().to_numpy(float)
                mode=self.kind.currentText()
                if mode=="Распределение":
                    if len(v): ax.hist(v,bins=32,histtype="step",label=str(name))
                elif mode=="ECDF":
                    if len(v): ax.step(np.sort(v),np.arange(1,len(v)+1)/len(v),where="post",label=str(name))
                elif mode=="Карта / heatmap":
                    if {"column","row"}<=set(g):
                        t=g.pivot_table(index="row",columns="column",values=y,aggfunc="mean")
                        if not t.empty:
                            m=ax.imshow(t,aspect="equal",origin="lower",extent=[t.columns.min()-.5,t.columns.max()+.5,t.index.min()-.5,t.index.max()+.5])
                            self.figure.colorbar(m,ax=ax,label=y)
                        break
                elif x in g:
                    q=g[[x,y]].dropna().sort_values(x)
                    if self.dataset.currentText()=="S-кривые" and "count" in y:
                        zero=q[y]==0; ax.scatter(q.loc[zero,x],np.full(int(zero.sum()),.5),marker="v",s=12)
                        q=q[q[y]>0]; ax.set_yscale("log",nonpositive="mask"); ax.set_ylim(bottom=.4)
                    ax.plot(q[x],q[y],".-" if mode=="Линии" else ".",label=str(name),ms=3,alpha=.8)
            mode=self.kind.currentText()
            ax.set_xlabel(y if mode in ("Распределение","ECDF") else "Столбец" if mode=="Карта / heatmap" else x)
            ax.set_ylabel("Число" if mode=="Распределение" else "Доля" if mode=="ECDF" else "Строка" if mode=="Карта / heatmap" else y)
            if ax.get_legend_handles_labels()[0]: ax.legend(fontsize=8,loc="best")
        else: ax.text(.5,.5,"Нет опубликованных данных для выбора",ha="center",va="center",transform=ax.transAxes)
        ax.grid(alpha=.2)
        self.canvas.draw_idle()
        t=d.head(200)
        self.table.clear()
        self.table.setColumnCount(len(t.columns)); self.table.setRowCount(len(t))
        self.table.setHorizontalHeaderLabels([str(c) for c in t.columns])
        for r,values in enumerate(t.itertuples(index=False,name=None)):
            for c,v in enumerate(values):
                text="N/A" if pd.isna(v) else f"{v:.5g}" if isinstance(v,float) else str(v)
                self.table.setItem(r,c,QTableWidgetItem(text))
        self.status.setText(f"Строк в выборке: {len(d)}; в таблице: {len(t)}. Экспорт сохраняет всю выборку. "
                            "Для выполняющейся кампании таблицы могут стать доступны после контрольной точки или завершения анализа. Агрегаты старых кампаний с маской требуют повторного расчета по SQLite.")

    def export_graph(self):
        f,_=QFileDialog.getSaveFileName(self,"Сохранить график","analysis.png","PNG (*.png);;PDF (*.pdf);;SVG (*.svg)")
        if f:
            self.figure.savefig(f,dpi=300,bbox_inches="tight")
            self.status.setText("График сохранен: "+f)
    def export_csv(self):
        f,_=QFileDialog.getSaveFileName(self,"Сохранить таблицу","analysis.csv","CSV (*.csv)")
        if f:
            self.visible.to_csv(f,index=False,encoding="utf-8-sig")
            self.status.setText("Таблица сохранена: "+f)
    def report(self):
        f,_=QFileDialog.getSaveFileName(self,"Сохранить аналитический отчет","KPX_analysis.html","HTML (*.html)")
        if not f: return
        try:
            from .monitor_report_v8 import write_report
            write_report(self.paths(),f)
            self.status.setText("Отчет сохранен: "+f)
        except Exception as e:
            self.status.setText("Ошибка отчета: "+str(e))
