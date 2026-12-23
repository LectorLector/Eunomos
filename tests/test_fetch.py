"""下載模型：續傳、核對、暫停、空間估算。用本機的小伺服器，不連外網。"""

from __future__ import annotations

import hashlib
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from eunomos.ai import fetch
from eunomos.ai.runtime import LANGUAGE_FILE, MUSIC_FILE
from eunomos.assets.config import get_models_dir

BODY = bytes(range(256)) * 20000  # 5 MB


@pytest.fixture()
def server():
    class H(BaseHTTPRequestHandler):
        ranges: list[str] = []
        drop = 0  # 前幾次只給一半就斷線

        def do_GET(self) -> None:
            if self.path == "/gone":
                self.send_error(404)
                return
            r = self.headers.get("Range")
            H.ranges.append(r or "")
            start = int(r[6:-1]) if r else 0
            self.send_response(206 if r else 200)
            self.send_header("Content-Length", str(len(BODY) - start))
            self.end_headers()
            data = BODY[start:]
            if H.drop:
                H.drop -= 1
                data = data[: len(data) // 2]
            self.wfile.write(data)

        def log_message(self, *a: object) -> None:
            pass

    s = ThreadingHTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    H.url = f"http://127.0.0.1:{s.server_port}"
    yield H
    s.shutdown()


@pytest.fixture()
def model(server, monkeypatch):
    m = fetch.Model(LANGUAGE_FILE, (fetch.Part(LANGUAGE_FILE, server.url + "/m", len(BODY), hashlib.sha256(BODY).hexdigest()),),
                    len(BODY), len(BODY), "")
    monkeypatch.setattr(fetch.time, "sleep", lambda _s: None)
    return m


def test_real_list_is_pinned_and_complete():
    assert set(fetch.MODELS) == {LANGUAGE_FILE, MUSIC_FILE}
    for m in fetch.MODELS.values():
        assert "Apache 2.0" in m.credit
        for p in m.parts:
            assert "/resolve/main/" not in p.url and len(p.sha256) == 64
    assert len(fetch.missing()) == 2
    assert fetch.space_needed(fetch.missing()) >= max(m.download for m in fetch.missing())


def test_resume_after_the_line_drops(server, model):
    server.drop = 2
    seen: list[int] = []
    fetch.prepare([model], lambda done, _t, _s: seen.append(done))
    assert (get_models_dir() / LANGUAGE_FILE).read_bytes() == BODY
    assert server.ranges[0] == "" and all(r.startswith("bytes=") for r in server.ranges[1:]) and len(server.ranges) == 3
    assert seen == sorted(seen) and seen[-1] == len(BODY)
    assert not (get_models_dir() / "downloading").exists()


def test_pause_keeps_what_was_downloaded(server, model):
    calls = iter([False, False, True])
    with pytest.raises(fetch.FetchStopped):
        fetch.prepare([model], lambda *_a: None, lambda: next(calls))
    part = get_models_dir() / "downloading" / LANGUAGE_FILE.removesuffix(".gguf") / LANGUAGE_FILE
    kept = part.stat().st_size
    assert 0 < kept < len(BODY) and fetch.space_needed([model]) == len(BODY) - kept
    fetch.prepare([model], lambda *_a: None)
    assert server.ranges[-1] == f"bytes={kept}-"
    assert (get_models_dir() / LANGUAGE_FILE).read_bytes() == BODY


def test_broken_file_is_thrown_away(server, model):
    bad = fetch.Model(model.file, (fetch.Part(LANGUAGE_FILE, server.url + "/m", len(BODY), "0" * 64),), 1, 1, "")
    with pytest.raises(fetch.FetchError, match="壞了"):
        fetch.prepare([bad], lambda *_a: None)
    assert not list(get_models_dir().rglob("*.gguf"))


def test_missing_page_and_full_disk_are_explained(server, model, monkeypatch):
    gone = fetch.Model(model.file, (fetch.Part("x", server.url + "/gone", 10, "0" * 64),), 1, 1, "")
    with pytest.raises(fetch.FetchError, match="404"):
        fetch.prepare([gone], lambda *_a: None)
    monkeypatch.setattr(fetch.shutil, "disk_usage", lambda _p: type("U", (), {"free": 1000})())
    with pytest.raises(fetch.FetchError, match="空間不夠"):
        fetch.prepare([model], lambda *_a: None)


def test_card_downloads_and_then_disappears(qtbot, server, model, monkeypatch):
    from eunomos.gui.widgets.setup_card import SetupCard

    monkeypatch.setattr(fetch, "MODELS", {LANGUAGE_FILE: model})
    monkeypatch.setattr(fetch.Runtime, "missing", staticmethod(lambda: [] if (get_models_dir() / LANGUAGE_FILE).is_file() else [LANGUAGE_FILE]))
    card = SetupCard()
    qtbot.addWidget(card)
    card.show()
    assert card.isVisible() and "語言模型" in card.title.text()
    with qtbot.waitSignal(card.ready, timeout=10000):
        card.go_btn.click()
    assert not card.isVisible()
