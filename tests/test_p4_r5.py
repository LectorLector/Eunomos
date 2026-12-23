"""Phase 4 r5 回歸測試：worker-render 子行程於插件執行緒釋放並 os._exit 結束、逾時 kill 與重試。"""

from __future__ import annotations

import time
from pathlib import Path

from eunomos.engine.worker import compute_worker_timeout_s, render_stem_in_subprocess

REPO_ROOT = Path(__file__).resolve().parent.parent


def _sample_events() -> list[tuple[bytes, float]]:
    return [
        (bytes([0x90, 60, 96]), 0.05),
        (bytes([0x80, 60, 0]), 0.55),
    ]


def test_p4_r5_worker_releases_thread_affine_plugin_and_exits_promptly(tmp_path: Path) -> None:
    """(a) 模擬插件物件只能在載入執行緒銷毀（否則阻塞 30 秒），驗證 worker 子行程在限定秒數內確實結束。"""
    out_wav = tmp_path / "stem_affine.wav"
    t0 = time.monotonic()
    res = render_stem_in_subprocess(
        stem_name="Chime_Celesta",
        out_path=out_wav,
        work_dir=tmp_path / "work",
        events=_sample_events(),
        duration_s=1.0,
        sample_rate=48000,
        preset_path="celesta",
        host_kind="fake",
        max_retries=1,
        timeout_s=15.0,
        extra_job_flags={
            "use_plugin_thread": True,
            "enforce_thread_affinity": True,
            "block_on_wrong_thread_destroy": True,
        },
    )
    elapsed = time.monotonic() - t0
    assert res.ok is True, f"worker 失敗：{res.error}"
    assert res.out_path is not None and res.out_path.is_file()
    assert res.attempts == 1
    # 若發生錯誤執行緒銷毀阻塞（30 秒），此處必定超時失敗
    assert elapsed < 15.0, f"worker 結束過慢（{elapsed:.2f}s），疑似殘留阻塞"


def test_p4_r5_hanging_worker_is_timed_out_killed_retried_and_reported(tmp_path: Path) -> None:
    """(b) 模擬寫完檔後卡死不結束的 worker：主行程必須逾時、kill、重試 max_retries 次並回報失敗。"""
    out_wav = tmp_path / "stem_hang.wav"
    t0 = time.monotonic()
    res = render_stem_in_subprocess(
        stem_name="Hang_Track",
        out_path=out_wav,
        work_dir=tmp_path / "work",
        events=_sample_events(),
        duration_s=1.0,
        sample_rate=48000,
        preset_path="celesta",
        host_kind="fake",
        max_retries=2,
        timeout_s=1.5,
        extra_job_flags={
            "use_plugin_thread": True,
            "simulate_hang_s": 30.0,
        },
    )
    elapsed = time.monotonic() - t0
    assert res.ok is False
    assert res.attempts == 2
    assert "timeout" in res.error.lower() and "killed" in res.error.lower()
    assert not out_wav.exists(), "逾時被 kill 後不應殘留未驗證輸出檔"
    # 兩次各 1.5s 逾時，總時間應遠低於 30s
    assert elapsed < 15.0, f"逾時 kill 機制未生效，耗時 {elapsed:.2f}s"


def test_p4_r5_default_timeout_rule_os_exit_and_no_reset_false() -> None:
    """驗證預設逾時公式（3 倍預估長度且至少 120 秒）、app.py 使用 os._exit、以及零 reset=False。"""
    assert compute_worker_timeout_s(10.0) == 120.0
    assert compute_worker_timeout_s(40.0) == 120.0
    assert compute_worker_timeout_s(185.0) == 555.0
    assert compute_worker_timeout_s(185.0, timeout_s=45.0) == 45.0

    app_src = (REPO_ROOT / "eunomos" / "app.py").read_text(encoding="utf-8")
    assert "os._exit(code)" in app_src

    ph_src = (REPO_ROOT / "eunomos" / "engine" / "plugin_host.py").read_text(encoding="utf-8")
    assert "del plugin" in ph_src
    assert "shutdown_plugin_thread" in ph_src
    code_lines = [ln for ln in ph_src.splitlines() if not ln.lstrip().startswith("#") and "Please pass" not in ln]
    assert not any("reset=False" in ln for ln in code_lines)
