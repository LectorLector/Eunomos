"""Qt 自己的按鈕和右鍵選單改成中文。"""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QTranslator

WORDS = {
    "OK": "確定", "Cancel": "取消", "Yes": "是", "No": "否", "Close": "關閉", "Save": "儲存", "Apply": "套用", "Reset": "重設",
    "Undo": "復原", "Redo": "重做", "Cut": "剪下", "Copy": "複製", "Paste": "貼上", "Delete": "刪除", "Select All": "全選",
    "Step up": "增加", "Step down": "減少",
}


class QtWords(QTranslator):
    def isEmpty(self) -> bool:  # noqa: N802
        return False

    def translate(self, context: str, text: str, note: str | None = None, n: int = -1) -> str:
        key, _, shortcut = (text or "").replace("&", "").partition("\t")
        word = WORDS.get(key, "") if (context or "").startswith("Q") else ""
        return f"{word}\t{shortcut}" if word and shortcut else word


def use_chinese_words() -> None:
    app = QCoreApplication.instance()
    if app is not None and app.findChild(QtWords) is None:
        app.installTranslator(QtWords(app))
