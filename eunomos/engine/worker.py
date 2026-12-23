"""獨立子行程插件渲染工作者（--worker-render）。

每個子行程最多只載入一個插件實例，崩潰時僅回報該軌失敗、絕不拖垮主行程或其他軌道。
"""

from __future__ import annotations

import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

import time

from eunomos.files import NO_WINDOW, die_with_us

from .plugin_host import FakePluginHost, PedalboardPluginHost, PluginHost, shutdown_plugin_thread


@dataclass(frozen=True)
class WorkerResult:
    stem_name: str
    ok: bool
    out_path: Path | None
    attempts: int
    error: str = ""
    from_cache: bool = False


def build_worker_command(job_path: Path) -> list[str]:
    """回傳啟動子行程渲染的命令列（支援開發環境與 PyInstaller 凍結執行檔）。"""
    if getattr(sys, "frozen", False):
        return [sys.executable, "--worker-render", str(job_path)]
    return [sys.executable, "-m", "eunomos", "--worker-render", str(job_path)]


def compute_worker_timeout_s(duration_s: float, timeout_s: int | float | None = None) -> float:
    """計算子行程逾時上限：未明確指定時為音訊預估長度的 3 倍且至少 120 秒。"""
    if timeout_s is not None:
        return float(timeout_s)
    return float(max(120, int(round(float(duration_s) * 3.0))))


def run_worker_job(job_path: str | Path) -> Path:
    """在獨立子行程內執行單一樂器分軌渲染任務，並於插件執行緒上明確釋放插件。"""
    jp = Path(job_path)
    job = json.loads(jp.read_text(encoding="utf-8"))

    host_kind = job.get("host_kind", "fake")
    if host_kind == "pedalboard":
        host: PluginHost = PedalboardPluginHost(
            instrument_vst3_path=job.get("vst3_path"),
        )
    else:
        fail_presets = set(job.get("fail_preset_names") or [])
        host = FakePluginHost(
            fail_preset_names=fail_presets,
            enforce_thread_affinity=bool(job.get("enforce_thread_affinity", False)),
            use_plugin_thread=bool(job.get("use_plugin_thread", False)),
            block_on_wrong_thread_destroy=bool(job.get("block_on_wrong_thread_destroy", False)),
        )

    events = [(bytes(raw), float(t)) for raw, t in job["events"]]
    try:
        if job.get("force_silent"):
            n_samp = int(round(float(job["dur"]) * int(job["sample_rate"])))
            audio = np.zeros((2, max(1, n_samp)), dtype=np.float32)
        else:
            audio = host.render_instrument(
                preset_path=job.get("preset_path"),
                events=events,
                duration_s=float(job["dur"]),
                sample_rate=int(job["sample_rate"]),
                params=job.get("params") or {},
                probe_note=int(job.get("probe_note", 60)),
                buffer_size=int(job.get("buffer_size", 512)),
            )
        out_path = Path(job["out"])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), np.asarray(audio, dtype=np.float32).T, int(job["sample_rate"]), subtype="FLOAT")

        hang_s = float(job.get("simulate_hang_s", 0.0) or 0.0)
        if hang_s > 0.0:
            time.sleep(hang_s)
        return out_path
    finally:
        # 明確在插件執行緒上釋放插件與快取參照，再關閉插件執行緒池
        try:
            host.release_plugins()
        finally:
            shutdown_plugin_thread(wait=True)


class Cancelled(RuntimeError):
    """使用者按了取消。"""

    def __init__(self) -> None:
        super().__init__("使用者已取消渲染作業。")


def _wait_for(proc: subprocess.Popen, timeout_s: float, cancel_event: Any | None) -> tuple[str, str]:
    """等子行程做完；每 0.2 秒看一次使用者有沒有取消。"""
    end = time.monotonic() + timeout_s
    while True:
        if cancel_event is not None and cancel_event.is_set():
            raise Cancelled
        try:
            return proc.communicate(timeout=0.2)
        except subprocess.TimeoutExpired:
            if time.monotonic() >= end:
                raise


def render_stem_in_subprocess(
    stem_name: str,
    out_path: Path,
    work_dir: Path,
    events: list[tuple[bytes, float]],
    duration_s: float,
    sample_rate: int,
    preset_path: str | Path | None = None,
    params: dict[str, Any] | None = None,
    probe_note: int = 60,
    buffer_size: int = 512,
    host_kind: str = "fake",
    vst3_path: str | Path | None = None,
    fail_preset_names: list[str] | None = None,
    max_retries: int = 4,
    timeout_s: int | float | None = None,
    force_silent: bool = False,
    extra_job_flags: dict[str, Any] | None = None,
    cancel_event: Any | None = None,
) -> WorkerResult:
    """透過獨立子行程渲染單一分軌，含逾時強制 kill 與重試；全失敗回傳 ok=False 而非無限等待。"""
    work_dir.mkdir(parents=True, exist_ok=True)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(c if c.isalnum() or c in ("_", "-") else "_" for c in stem_name)
    jp = work_dir / f"_job_{safe_stem}.json"

    effective_timeout = compute_worker_timeout_s(duration_s, timeout_s)
    job: dict[str, Any] = {
        "stem_name": stem_name,
        "host_kind": host_kind,
        "vst3_path": str(vst3_path) if vst3_path else None,
        "preset_path": str(preset_path) if preset_path else None,
        "params": params or {},
        "dur": float(duration_s),
        "sample_rate": int(sample_rate),
        "probe_note": int(probe_note),
        "buffer_size": int(buffer_size),
        "out": str(out_path),
        "fail_preset_names": list(fail_preset_names or []),
        "force_silent": bool(force_silent),
        "events": [[list(raw), float(t)] for raw, t in events],
    }
    if extra_job_flags:
        job.update(extra_job_flags)
    jp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")

    last_err = ""
    cmd = build_worker_command(jp)
    for attempt in range(1, max_retries + 1):
        out_path.unlink(missing_ok=True)
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            **NO_WINDOW,
        )
        job_handle = die_with_us(proc)  # 主程式結束時，這個子行程也跟著結束
        try:
            stdout_txt, stderr_txt = _wait_for(proc, effective_timeout, cancel_event)
            if proc.returncode == 0 and out_path.is_file():
                jp.unlink(missing_ok=True)
                return WorkerResult(
                    stem_name=stem_name,
                    ok=True,
                    out_path=out_path,
                    attempts=attempt,
                )
            tail_msg = (stderr_txt or stdout_txt or "").strip()[-400:]
            last_err = f"rc={proc.returncode}: {tail_msg}"
        except Cancelled:
            proc.kill()
            proc.communicate()
            out_path.unlink(missing_ok=True)
            jp.unlink(missing_ok=True)
            raise
        except subprocess.TimeoutExpired:
            try:
                proc.kill()
            except Exception:
                pass
            try:
                proc.communicate(timeout=5.0)
            except Exception:
                try:
                    proc.wait(timeout=5.0)
                except Exception:
                    pass
            out_path.unlink(missing_ok=True)
            last_err = f"timeout after {effective_timeout:.1f}s (killed)"
        finally:
            del job_handle

    jp.unlink(missing_ok=True)
    return WorkerResult(
        stem_name=stem_name,
        ok=False,
        out_path=None,
        attempts=max_retries,
        error=last_err,
    )
