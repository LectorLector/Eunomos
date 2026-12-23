"""第一次使用時的卡片：下載兩個模型。"""

from __future__ import annotations

import threading

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QProgressBar, QPushButton, QVBoxLayout, QWidget

from eunomos.ai import fetch


class SetupCard(QFrame):
    ready = Signal()
    _moved = Signal(object, object, str)
    _ended = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("IdeaCard")
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(8)
        title = QLabel("還差兩個模型")
        title.setObjectName("IdeaTitle")
        self.title = title
        self.note = QLabel()
        self.note.setObjectName("IdeaText")
        self.note.setWordWrap(True)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.go_btn = QPushButton("開始下載")
        self.go_btn.setProperty("role", "ton")
        self.go_btn.clicked.connect(self.toggle)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(self.go_btn)
        for w in (title, self.note, self.bar):
            lay.addWidget(w)
        lay.addLayout(row)
        self._moved.connect(self._on_moved)
        self._ended.connect(self._on_ended)
        self.refresh()

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def refresh(self) -> None:
        """檔案都在就收起來。"""
        if self.running:
            return
        need = fetch.missing()
        self.setVisible(bool(need))
        if not need:
            return
        self.bar.hide()
        self.go_btn.setText("開始下載")
        self.go_btn.setEnabled(True)
        self.title.setText("還差兩個模型" if len(need) == 2 else f"還差{fetch.NAMES[need[0].file]}")
        self.note.setText(
            f"Eunomos 要有它們才會作曲。要下載 {fetch.gb(sum(m.download for m in need))}，過程中最多用到 {fetch.gb(fetch.space_needed(need))} 空間，"
            f"裝好後占 {fetch.gb(sum(m.kept for m in need))}。只需要這一次，之後不用連網。"
        )

    def toggle(self) -> None:
        if self.running:
            self._stop.set()
            self.go_btn.setEnabled(False)
            self.note.setText("正在停下來")
            return
        self._stop.clear()
        self.bar.setValue(0)
        self.bar.show()
        self.go_btn.setText("暫停")
        self.note.setText("正在連線")
        self._thread = threading.Thread(target=self._work, name="model-download", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(5)

    def _work(self) -> None:
        last = -1

        def moved(done: int, total: int, text: str) -> None:
            nonlocal last
            step = done * 1000 // max(1, total)
            if (step, text) != last:
                last = (step, text)
                self._moved.emit(done, total, text)

        try:
            fetch.prepare(fetch.missing(), moved, self._stop.is_set)
            self._ended.emit("")
        except fetch.FetchError as exc:
            self._ended.emit(str(exc))
        except Exception as exc:  # 背景執行緒的錯誤要讓使用者看到
            self._ended.emit(f"沒有成功：{exc}")

    def _on_moved(self, done: int, total: int, text: str) -> None:
        self.bar.setValue(int(done * 1000 // max(1, total)))
        self.note.setText(f"{text}　{done / 1e9:.2f} / {fetch.gb(total)}")

    def _on_ended(self, problem: str) -> None:
        if self._thread is not None:
            self._thread.join(5)
        self._thread = None
        self.refresh()
        if problem:
            self.note.setText(problem)
            self.go_btn.setText("接著下載")
        else:
            self.ready.emit()
