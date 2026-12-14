"""One comparison dialog inside the v06 hardware-control panel."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Empty, Queue
from threading import Event
from time import perf_counter
import argparse
import sys

from PyQt6.QtCore import QTimer, QUrl
from PyQt6.QtGui import QDesktopServices
from PyQt6.QtWidgets import (QApplication,QCheckBox,QComboBox,QDialog,QFileDialog,QFormLayout,QHBoxLayout,
    QLabel,QLineEdit,QProgressBar,QPushButton,QVBoxLayout)

from calibration_campaign.direct_setup import DirectSetup
from calibration_campaign.hardware_gui import HardwareWindow
from calibration_campaign.interfaces import StopRequested
from calibration_campaign.settings import ROOT
from calibration_campaign.storage import fresh_id, write_json
from .acquire import Study, run_next, run_pilot
from .cli import create_study,demo_study
from .demo import Synthetic
from .plan import PROFILES, budget, build, fixture_anchors, preflight
from .report import render


class BenchmarkDialog(QDialog):
    def __init__(self,parent,work=None):
        super().__init__(parent)
        self.setWindowTitle("KPX v06.2 | Сравнительная проверка")
        self.setMinimumWidth(720)
        self.work=Path(work) if work else None
        self.study=self.pilot=self.setup=None
        self.preview_common=preflight()[3]
        self.worker=ThreadPoolExecutor(max_workers=1,thread_name_prefix="benchmark")
        self.future=self.callback=None
        self.stop_event=Event()
        self.pending=Queue()
        self.ui_samples=[]
        layout=QVBoxLayout(self)
        form=QFormLayout()
        self.profile=QComboBox()
        self.profile.addItems(PROFILES)
        self.interface=QComboBox()
        for label,value in (
            ("LEGACY + DIRECT_COMPAT",("DIRECT_COMPAT",)),
            ("LEGACY + DIRECT_FAST",("DIRECT_FAST",)),
            ("LEGACY + DIRECT_COMPAT + DIRECT_FAST",("DIRECT_COMPAT","DIRECT_FAST")),
        ):
            self.interface.addItem(label,value)
        self.simulation=QCheckBox("Синтетические данные")
        self.simulation.setChecked(True)
        self.criteria=QCheckBox("Принять допуски 2/1/2 мВ, 5% для плато, покрытие 80%")
        self.confirm=QCheckBox("Подтверждаю ASIC, закрытый SHUTTER, профиль и передачу управления")
        self.note=QLineEdit()
        self.note.setPlaceholderText("Ссылка на запись наблюдений о передаче стенда")
        self.study_title=QLabel("Исследование еще не выбрано")
        self.plan_label=QLabel()
        self.plan_label.setWordWrap(True)
        self.result_label=QLabel()
        self.result_label.setWordWrap(True)
        for label,widget in (("Источник",self.simulation),("Профиль",self.profile),("Интерфейсы",self.interface),
                             ("Допуски",self.criteria),("Передача стенда",self.confirm),
                             ("Наблюдения",self.note),("Исследование",self.study_title),
                             ("Блоки и время",self.plan_label),("Результат",self.result_label)):
            form.addRow(label,widget)
        layout.addLayout(form)
        for entries in (
            (("Папка приемки",self.pick_work),("Профиль DIRECT",self.pick_setup),("Пилот LEGACY",self.start_pilot),
             ("Открыть пилот",self.pick_pilot)),
            (("Создать исследование",self.create),("Открыть исследование",self.open_study),
             ("Следующий блок",self.next),("Остановить",self.cancel),("Открыть отчет",self.open_report)),
        ):
            row=QHBoxLayout()
            for title,call in entries:
                button=QPushButton(title)
                button.clicked.connect(call)
                row.addWidget(button)
                if title=="Следующий блок":
                    self.go=button
                if title=="Остановить":
                    self.cancel_button=button
            layout.addLayout(row)
        self.progress=QProgressBar()
        layout.addWidget(self.progress)
        self.profile.currentIndexChanged.connect(self.refresh)
        self.interface.currentIndexChanged.connect(self.refresh)
        self.simulation.toggled.connect(self.refresh)
        self.confirm.toggled.connect(self.refresh)
        self.note.textChanged.connect(self.refresh)
        self.timer=QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.start(100)
        self.refresh()

    def compare(self):
        value=self.interface.currentData()
        return value[:1] if self.profile.currentText()=="QUICK" else value

    def refresh(self,*_):
        if self.study:
            plan=self.study.plan
            pending=self.study.next_block()
            self.study_title.setText(f"{self.study.path.name} | {plan['profile']} | "
                                     + ("Синтетические данные" if plan["origin"]=="synthetic" else "Стенд"))
        else:
            plan=build(self.profile.currentText(),self.preview_common,fixture_anchors(),comparison=self.compare())
            pending=None
        estimate=budget(plan)
        sequence=" · ".join(f"{r['id']} {r['backend']} {r['frames']}" for r in estimate["blocks"])
        self.plan_label.setText(f"{sequence}\n{estimate['frames']} экспозиций · около {estimate['seconds']/60:.1f} мин")
        if pending:
            self.plan_label.setText(self.plan_label.text()+f"\nСледующий блок {pending['id']} {pending['backend']}")
        physical=self.study and self.study.plan["origin"]=="hardware"
        self.go.setEnabled(bool(pending and not self.future and (not physical or
                           (self.confirm.isChecked() and self.note.text().strip() and self.work))))
        self.cancel_button.setEnabled(self.future is not None)

    def submit(self,call,success=None):
        if self.future is not None:
            return
        self.stop_event.clear()
        self.future=self.worker.submit(call)
        self.callback=success
        self.refresh()

    def progress_event(self,i,n,test):
        self.pending.put((i,n,test))

    def poll(self):
        while True:
            try:
                i,n,test=self.pending.get_nowait()
            except Empty:
                break
            start=perf_counter()
            self.progress.setRange(0,n)
            self.progress.setValue(i)
            self.result_label.setText(f"{test} · {i}/{n}")
            self.ui_samples.append(perf_counter()-start)
        if self.future is None or not self.future.done():
            return
        try:
            result=self.future.result()
        except (OSError,ValueError,RuntimeError,EOFError,StopRequested) as error:
            self.result_label.setText(str(error))
        else:
            if self.callback:
                self.callback(result)
        if self.study and self.ui_samples:
            write_json(self.study.path/"gui"/(fresh_id()+".json"),dict(
                qt_progress_dispatch_s=self.ui_samples,detail="widget_updates_exclude_paint_and_monitor"))
        self.ui_samples=[]
        self.future=self.callback=None
        self.confirm.setChecked(False)
        self.refresh()

    def pick_work(self):
        file=QFileDialog.getExistingDirectory(self,"Каталог приемки",str(self.work or ROOT))
        if file:
            self.work=Path(file)
            self.result_label.setText(str(self.work))
            self.refresh()

    def pick_setup(self):
        file,_=QFileDialog.getOpenFileName(self,"Подтвержденный профиль DIRECT",str(ROOT),"JSON (*.json)")
        if file:
            try:
                self.setup=DirectSetup.load(file)
                self.result_label.setText(Path(file).name)
            except (OSError,ValueError,TypeError) as error:
                self.result_label.setText(str(error))

    def pick_pilot(self):
        file,_=QFileDialog.getOpenFileName(self,"Штатный пилот LEGACY",str(ROOT),"JSON (*.json)")
        if file:
            self.pilot=Path(file)
            self.result_label.setText(f"Выбран пилот {self.pilot.parent.name}")

    def start_pilot(self):
        if not self.work or not self.confirm.isChecked() or not self.note.text().strip() or self.simulation.isChecked():
            self.result_label.setText("Для пилота выберите стенд, приемку и подтвердите профиль LEGACY")
            return
        work,note=self.work,self.note.text()
        path=ROOT/"backend_benchmark_runs"/"pilots"/fresh_id()
        def accepted(pilot):
            self.pilot=pilot
            self.result_label.setText(f"Штатный пилот сохранен в {pilot.parent}")
        self.submit(lambda:run_pilot(path,work=work,handoff=note,stop=self.stop_event,
                                     progress=self.progress_event),accepted)

    def create(self):
        if self.future is not None:
            return
        root=QFileDialog.getExistingDirectory(self,"Родительский каталог backend_benchmark",str(ROOT))
        if not root:
            return
        path=Path(root)/"backend_benchmark"/fresh_id()
        profile,compare=self.profile.currentText(),self.compare()
        pilot,work,accepted=self.pilot,self.work,self.criteria.isChecked()
        if self.simulation.isChecked():
            start=lambda:demo_study(path,profile,comparison=compare)
        else:
            start=lambda:create_study(path,profile,pilot=pilot,work=work,comparison=compare,accept=accepted)
        def done(study):
            self.study=study
            self.result_label.setText(f"План зафиксирован {study.manifest['plan_sha256'][:16]}")
        self.submit(start,done)

    def open_study(self):
        if self.future:
            return
        folder=QFileDialog.getExistingDirectory(self,"Каталог исследования",str(ROOT))
        if folder:
            try:
                self.study=Study(folder)
                previous=[self.study.status(b) for b in self.study.plan["blocks"]]
                self.result_label.setText(" · ".join(
                    f"{b['id']} {b['state']}" for b in previous if b) or "Ожидается первый блок")
                self.refresh()
            except (OSError,ValueError,KeyError) as error:
                self.result_label.setText(str(error))

    def next(self):
        if not self.study or self.future:
            return
        study=self.study
        block=study.next_block()
        simulation=study.plan["origin"]=="synthetic"
        fixture=Synthetic(seed=1729+study.plan["blocks"].index(block)) if simulation else None
        note=self.note.text() if self.confirm.isChecked() else None
        work,setup=self.work,self.setup
        def acquire():
            from run_calibration_campaign import launch_monitor
            result=run_next(study,fixture=fixture,handoff=note,work=work,setup=setup,
                            stop=self.stop_event,progress=self.progress_event,
                            monitor=launch_monitor if not simulation else None)
            if study.next_block() is None:
                render(study)
            return result
        def complete(result):
            self.result_label.setText(f"Блок {result['id']} завершен. {result['frames']} кадров. "
                                     "Сверьте состояние и при необходимости внесите review в мастере приемки.")
        self.submit(acquire,complete)

    def open_report(self):
        if self.study and self.future is None:
            study=self.study
            self.submit(lambda:render(study),lambda path:QDesktopServices.openUrl(QUrl.fromLocalFile(str(path))))

    def cancel(self):
        self.stop_event.set()
        self.result_label.setText("Остановка перед следующим кадром")

    def reject(self):
        if self.future is not None:
            self.cancel()
            return
        self.worker.shutdown(wait=False)
        super().reject()


class HardwareWindowV062(HardwareWindow):
    def __init__(self,**options):
        super().__init__(**options)
        button=QPushButton("Сравнительная проверка интерфейсов")
        button.clicked.connect(self.open_benchmark)
        self.centralWidget().layout().addWidget(button)

    def open_benchmark(self):
        if self.owner is not None or self.future is not None or self.bound_backend is not None:
            self.message.setText("Завершите текущий сеанс и отключите панель перед сравнением")
            return
        BenchmarkDialog(self,self.work).exec()


def launch(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench",type=Path)
    parser.add_argument("--profile",type=Path)
    args=parser.parse_args(argv)
    app=QApplication([sys.argv[0]])
    window=HardwareWindowV062(work=args.bench,setup=DirectSetup.load(args.profile) if args.profile else None)
    window.show()
    return app.exec()
