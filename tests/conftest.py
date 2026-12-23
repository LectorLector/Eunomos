"""全域測試隔離：每個測試都把使用者設定目錄與本機資料目錄導向暫存區，絕不寫入真實的資料夾。"""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _isolate_user_dirs(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    base = tmp_path_factory.mktemp("eunomos_user_dirs")
    monkeypatch.setenv("EUNOMOS_HOME", str(base))
    monkeypatch.setenv("EUNOMOS_CONFIG_DIR", str(base / "config"))
    monkeypatch.setenv("EUNOMOS_DATA_DIR", str(base / "data"))
