"""安裝後下載兩個模型。只有這裡會連網，下載完就不再需要網路。

語言模型是現成的 GGUF；音樂模型只有原始的 safetensors，下載後在這台電腦上轉成 llama.cpp 能跑的格式，再刪掉原始檔。
檔案固定在某一次提交，並核對大小與 SHA-256。中途停下來或斷線，下次會從停下的地方接著下載。
"""

from __future__ import annotations

import hashlib
import http.client
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from eunomos.assets.config import get_models_dir, get_tool

from .runtime import LANGUAGE_FILE, MUSIC_FILE, NAMES, Runtime

HUB = "https://huggingface.co"
CHUNK = 1 << 20
RETRIES = 5
Progress = Callable[[int, int, str], None]  # 已完成、總共（位元組）、正在做什麼


class FetchError(RuntimeError):
    """下載或轉檔沒有成功。訊息直接給使用者看。"""


class FetchStopped(FetchError):
    """使用者按了暫停。"""


@dataclass(frozen=True)
class Part:
    name: str
    url: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Model:
    file: str
    parts: tuple[Part, ...]
    kept: int  # 裝好之後占多少
    peak: int  # 過程中最多占多少
    credit: str

    @property
    def download(self) -> int:
        return sum(p.size for p in self.parts)


_LANGUAGE = f"{HUB}/unsloth/Qwen3.5-4B-GGUF/resolve/e87f176479d0855a907a41277aca2f8ee7a09523"
_MUSIC = f"{HUB}/stanford-crfm/music-large-800k/resolve/e206a88d4658661c2757573eae724d5b27213824"
MODELS = {
    LANGUAGE_FILE: Model(
        LANGUAGE_FILE,
        (Part(LANGUAGE_FILE, f"{_LANGUAGE}/{LANGUAGE_FILE}", 2740937888,
              "00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4"),),
        2740937888, 2740937888, "Qwen3.5-4B，Qwen 團隊，Apache 2.0",
    ),
    MUSIC_FILE: Model(
        MUSIC_FILE,
        (Part("config.json", f"{_MUSIC}/config.json", 1977,
              "2ece2a78b4d9b48aca5dbc36e15779520e540ddec7eedf524dcdfa276b9a5046"),
         Part("model.safetensors", f"{_MUSIC}/model.safetensors", 3120598456,
              "83fb8b9546eacce77a90bb10006b3f569ba342361dce046d078cf2429975e09f")),
        835_000_000, 6_300_000_000, "Anticipatory Music Transformer，Stanford CRFM，Apache 2.0",
    ),
}


def missing() -> list[Model]:
    return [MODELS[f] for f in Runtime.missing()]


def space_needed(models: list[Model]) -> int:
    """依序準備時，最多會用到多少空間（扣掉已經下載的部分）。"""
    used = top = 0
    for m in models:
        have = sum(f.stat().st_size for p in m.parts if (f := _partial(m, p)).is_file())
        top = max(top, used + m.peak - have)
        used += m.kept - have
    return max(0, top)


def gb(n: int) -> str:
    return f"{n / 1e9:.1f} GB"


def _work_dir(m: Model) -> Path:
    return get_models_dir() / "downloading" / Path(m.file).stem


def _partial(m: Model, p: Part) -> Path:
    return _work_dir(m) / p.name


def _get(part: Part, dest: Path, progress: Callable[[int], None], stopped: Callable[[], bool]) -> None:
    """下載一個檔，接著已經有的部分繼續。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > part.size:
        dest.unlink()
    tries = 0
    while (have := dest.stat().st_size if dest.is_file() else 0) < part.size:
        req = urllib.request.Request(part.url, headers={"User-Agent": "Eunomos", **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                if have and r.status != 206:  # 對方不支援續傳，只好從頭來
                    have = 0
                with dest.open("ab" if have else "wb") as f:
                    while chunk := r.read(CHUNK):
                        if stopped():
                            raise FetchStopped("已暫停，下次會接著下載")
                        f.write(chunk)
                        have += len(chunk)
                        tries = 0
                        progress(have)
            if have > part.size:
                break
        except urllib.error.HTTPError as exc:
            if exc.code < 500 and exc.code != 429:
                raise FetchError(f"下載的地方不給這個檔（{exc.code}）：{part.url}") from exc
            _again(tries := tries + 1, exc, stopped)
        except (OSError, http.client.HTTPException) as exc:
            if getattr(exc, "errno", None) == 28:
                raise FetchError("硬碟空間不夠了") from exc
            _again(tries := tries + 1, exc, stopped)
        else:
            if have < part.size:
                _again(tries := tries + 1, EOFError("連線中斷"), stopped)


def _again(tries: int, exc: BaseException, stopped: Callable[[], bool]) -> None:
    if tries > RETRIES:
        raise FetchError("連不上網路，請檢查連線再按一次。已經下載的部分會留著") from exc
    for _ in range(4 * tries):
        if stopped():
            raise FetchStopped("已暫停，下次會接著下載")
        time.sleep(0.25)


def _check(part: Part, path: Path, stopped: Callable[[], bool]) -> None:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(8 * CHUNK):
            if stopped():
                raise FetchStopped("已暫停，下次會接著下載")
            h.update(chunk)
    if path.stat().st_size != part.size or h.hexdigest() != part.sha256:
        path.unlink()
        raise FetchError(f"{part.name} 下載壞了，已經刪掉，請再按一次重新下載")


def _quantize(src: Path, dest: Path, stopped: Callable[[], bool]) -> None:
    tool = get_tool("llama-quantize")
    if tool is None:
        raise FetchError("找不到轉檔程式，請重新安裝 Eunomos")
    proc = subprocess.Popen([str(tool), str(src), str(dest), "Q8_0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                            stdin=subprocess.DEVNULL, cwd=tool.parent, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    while proc.poll() is None:
        if stopped():
            proc.kill()
            proc.wait()
            raise FetchStopped("已暫停，下次會接著做")
        time.sleep(0.2)
    if proc.returncode or not dest.is_file():
        raise FetchError("音樂模型轉檔失敗，請再按一次")


def prepare(models: list[Model], progress: Progress, stopped: Callable[[], bool] = lambda: False) -> None:
    """下載並準備好這些模型。"""
    folder = get_models_dir()
    folder.mkdir(parents=True, exist_ok=True)
    need, free = space_needed(models), shutil.disk_usage(folder).free
    if free < need + 500_000_000:
        raise FetchError(f"硬碟空間不夠：需要 {gb(need + 500_000_000)}，現在剩 {gb(free)}")
    total = sum(m.download for m in models)
    before = 0
    for m in models:
        name = NAMES[m.file]
        for p in m.parts:
            path = _partial(m, p)
            _get(p, path, lambda n, b=before, t=f"正在下載{name}": progress(b + n, total, t), stopped)
            before += p.size
            progress(before, total, f"正在檢查{name}")
            _check(p, path, stopped)
        final = folder / m.file
        if m.file == MUSIC_FILE:
            from .amt_convert import convert

            progress(before, total, "正在把音樂模型整理成這台電腦能跑的格式，大約一分鐘")
            half, done = _work_dir(m) / "f16.gguf", _work_dir(m) / m.file
            try:
                convert(_work_dir(m), half)
                if stopped():
                    raise FetchStopped("已暫停，下次會接著做")
                _quantize(half, done, stopped)
            finally:
                half.unlink(missing_ok=True)
            done.replace(final)
        else:
            _partial(m, m.parts[0]).replace(final)
        shutil.rmtree(_work_dir(m), ignore_errors=True)
    shutil.rmtree(folder / "downloading", ignore_errors=True)
