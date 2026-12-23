"""在本機執行兩個模型。同一時間只開一個，記憶體 16 GB 的筆電才夠用。

模型由 llama-server 執行，只聽 127.0.0.1，不連網。Eunomos 關閉或當掉時，它會跟著結束。
"""

from __future__ import annotations

import atexit
import json
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

from eunomos.assets.config import get_logs_dir, get_models_dir, get_tool
from eunomos.files import die_with_us

from .amt import MusicModel
from .idea import LanguageModel

MUSIC_FILE, LANGUAGE_FILE = "amt-large-q8.gguf", "Qwen3.5-4B-Q4_K_M.gguf"
MUSIC_SLOTS = 8  # 音樂模型同時寫幾個版本
ARGS = {
    MUSIC_FILE: ["-c", str(1024 * MUSIC_SLOTS), "-np", str(MUSIC_SLOTS)],
    LANGUAGE_FILE: ["-c", "8192", "-np", "1", "--jinja"],
}
NAMES = {MUSIC_FILE: "音樂模型", LANGUAGE_FILE: "語言模型"}


class ModelError(RuntimeError):
    """模型開不起來。"""


class ModelMissing(ModelError):
    """模型還沒下載。"""


class Runtime:
    def __init__(self, say: Callable[[str], None] | None = None) -> None:
        self.say = say or (lambda _t: None)
        self._lock = threading.RLock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._file = ""
        self._url = ""
        self._job: Any = None
        self._closed = False
        atexit.register(self.stop)

    def music(self) -> MusicModel:
        return MusicModel(self._serve(MUSIC_FILE))

    def language(self) -> LanguageModel:
        return LanguageModel(self._serve(LANGUAGE_FILE))

    @staticmethod
    def missing() -> list[str]:
        """還沒準備好的模型檔。"""
        return [f for f in (MUSIC_FILE, LANGUAGE_FILE) if not (get_models_dir() / f).is_file()]

    def stop(self) -> None:
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                self._proc.kill()
                self._proc.wait(10)
            self._proc = None
            self._file = ""

    def halt(self) -> None:
        """程式要關了：馬上結束模型，不等正在開的，也不再開新的。"""
        self._closed = True
        if self._proc is not None and self._proc.poll() is None:
            self._proc.kill()

    def _serve(self, file: str) -> str:
        with self._lock:
            if self._closed:
                raise ModelError("Eunomos 正在關閉")
            if self._file == file and self._proc is not None and self._proc.poll() is None:
                return self._url
            self.stop()
            model, server = get_models_dir() / file, get_tool("llama-server")
            if server is None or not model.is_file():
                raise ModelMissing(f"{NAMES[file]}還沒下載。請先按對話區裡的「開始下載」")
            self.say(f"正在打開{NAMES[file]}")
            with socket.socket() as s:
                s.bind(("127.0.0.1", 0))
                port = s.getsockname()[1]
            self._url = f"http://127.0.0.1:{port}"
            log = get_logs_dir() / f"{Path(file).stem}.log"
            log.parent.mkdir(parents=True, exist_ok=True)
            cmd = [str(server), "-m", str(model), "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
                   "--cache-ram", "0", "--no-warmup", "-lv", "1", *ARGS[file]]
            with log.open("wb") as out:
                self._proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                              cwd=server.parent, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            self._job = die_with_us(self._proc)
            self._wait(log)
            self._file = file
            return self._url

    def _wait(self, log: Path, seconds: float = 120.0) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self._proc is None or self._proc.poll() is not None:
                break
            try:
                with urllib.request.urlopen(self._url + "/health", timeout=2) as r:
                    if json.load(r).get("status") == "ok":
                        return
            except (OSError, ValueError):
                pass
            time.sleep(0.2)
        self.stop()
        raise ModelError(f"模型開不起來，可能是記憶體不夠。先關掉其他大程式再試一次。紀錄在 {log}")
