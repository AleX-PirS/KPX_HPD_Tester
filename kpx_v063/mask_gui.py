"""Operator-editable full-pixel mask. Coordinates match the live monitor."""
from pathlib import Path
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (QDialog,QVBoxLayout,QHBoxLayout,QLabel,QTableWidget,
    QTableWidgetItem,QHeaderView,QAbstractItemView,QPushButton,QFileDialog,
    QMessageBox,QDialogButtonBox)
from pixel_matrix import OWNED_COLUMNS,MATRIX_ROWS
from comparator_characterization.pixel_masks import normalize_bad_pixel_map,bad_pixel_document
from calibration_campaign.storage import write_json


class MaskDialog(QDialog):
    def __init__(self,parent,mask):
        super().__init__(parent)
        self.setWindowTitle("Маска исследуемой матрицы")
        self.resize(790,780)
        self.columns=tuple(OWNED_COLUMNS)
        self.mask=set(normalize_bad_pixel_map(mask))
        layout=QVBoxLayout(self)
        info=QLabel("Щелчок по ячейке переключает состояние всего пикселя A/B/C/D. "
                    "Красный: исключен (MASK=0, TST_EN=0); зеленый: исследуется. "
                    "Координаты физические, как в мониторе.")
        info.setWordWrap(True); layout.addWidget(info)
        self.table=QTableWidget(MATRIX_ROWS,len(self.columns))
        self.table.setHorizontalHeaderLabels([str(c) for c in self.columns])
        self.table.setVerticalHeaderLabels([str(r) for r in range(MATRIX_ROWS)])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        for r in range(MATRIX_ROWS):
            for ci,c in enumerate(self.columns):
                self.table.setItem(r,ci,QTableWidgetItem())
        self.table.cellClicked.connect(self.toggle)
        layout.addWidget(self.table,1)
        self.summary=QLabel(); layout.addWidget(self.summary)
        row=QHBoxLayout(); layout.addLayout(row)
        for text,callback in (("Загрузить CSV/JSON",self.load),("Сохранить JSON",self.save),
                              ("Снять все маски",self.clear)):
            b=QPushButton(text); b.clicked.connect(callback); row.addWidget(b)
        buttons=QDialogButtonBox(QDialogButtonBox.StandardButton.Ok|QDialogButtonBox.StandardButton.Cancel)
        self.ok=buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.accepted.connect(self.accept); buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.refresh()

    def refresh(self):
        for r in range(MATRIX_ROWS):
            for ci,c in enumerate(self.columns):
                excluded=(c,r) in self.mask
                item=self.table.item(r,ci)
                item.setBackground(QColor("#b84d52" if excluded else "#2b805f"))
                item.setToolTip(f"Столбец {c}, строка {r}: "+("исключен" if excluded else "исследуется"))
                item.setText("×" if excluded else "")
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
        n=MATRIX_ROWS*len(self.columns)
        self.summary.setText(f"Исключено: {len(self.mask)} / {n}. Активно: {n-len(self.mask)}")
        self.ok.setEnabled(len(self.mask)<n)

    def toggle(self,r,ci):
        p=(self.columns[ci],r)
        if p in self.mask: self.mask.remove(p)
        else: self.mask.add(p)
        self.refresh()

    def clear(self):
        self.mask.clear(); self.refresh()

    def load(self):
        path,_=QFileDialog.getOpenFileName(self,"Загрузить маску","","Маски (*.json *.csv)")
        if path:
            try: self.mask=set(normalize_bad_pixel_map(path)); self.refresh()
            except (OSError,ValueError,TypeError) as e: QMessageBox.warning(self,"Ошибка маски",str(e))

    def save(self):
        path,_=QFileDialog.getSaveFileName(self,"Сохранить маску","pixel_mask.json","JSON (*.json)")
        if path:
            try: write_json(Path(path),bad_pixel_document(tuple(self.mask)))
            except (OSError,ValueError) as e: QMessageBox.warning(self,"Ошибка сохранения",str(e))

    def result_mask(self):
        return tuple(sorted(self.mask))
