from __future__ import annotations

import hashlib
import http.server
import threading
from pathlib import Path

import download_model
import pytest
from download_model import DownloadError, fetch_model
from model_config import Capabilities, ConfigError, ModelConfig, ModelFile

CHUNK = 1000
MAIN = bytes(range(256)) * 20  # 5120 bytes, so 6 chunks
TABLE = b"table" * 300


class Hub:
    """A small stand-in for Hugging Face that can be told to misbehave."""

    def __init__(self):
        self.files = {"main.gguf": MAIN, "table.gguf": TABLE, "table-q3.gguf": TABLE}
        self.requests: list[tuple[str, int]] = []
        self.fail: dict[int, int] = {}  # chunk start -> how often it still fails
        self.cut_short: set[int] = set()
        self.tokens: dict[str, set[str | None]] = {"hub": set(), "file server": set()}
        self.refuse: int | None = None

    def answer(self, request: http.server.BaseHTTPRequestHandler) -> None:
        # Like the real one, the hub sends the client on to a file server.
        place = "file server" if request.path.startswith("/files/") else "hub"
        self.tokens[place].add(request.headers["Authorization"])
        if self.refuse:
            request.send_error(self.refuse)
            return
        if place == "hub":
            request.send_response(302)
            request.send_header("Location", "/files" + request.path)
            request.send_header("Content-Length", "0")
            request.end_headers()
            return
        name = request.path.rsplit("/", 1)[1]
        start, end = map(int, request.headers["Range"].removeprefix("bytes=").split("-"))
        self.requests.append((name, start))
        if self.fail.get(start, 0) > 0:
            self.fail[start] -= 1
            request.send_error(503)
            return
        if name not in self.files:
            request.send_error(404)
            return
        data = self.files[name][start : end + 1]
        request.send_response(206)
        request.send_header("Content-Length", str(len(data)))
        request.end_headers()
        if start in self.cut_short:
            self.cut_short.remove(start)
            data = data[: len(data) // 2]
        request.wfile.write(data)


@pytest.fixture
def hub(monkeypatch: pytest.MonkeyPatch):
    hub = Hub()

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            hub.answer(self)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    monkeypatch.setattr(download_model, "HUB_URL", f"http://127.0.0.1:{server.server_port}")
    monkeypatch.setattr(download_model, "CHUNK", CHUNK)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(download_model.time, "sleep", lambda seconds: None)
    yield hub
    server.shutdown()
    server.server_close()


def entry(path: str, data: bytes) -> ModelFile:
    return ModelFile(path, len(data), hashlib.sha256(data).hexdigest())


@pytest.fixture
def config() -> ModelConfig:
    main = entry("main.gguf", MAIN)
    quantizations = {
        "Q4": [main, entry("table.gguf", TABLE)],
        "Q3": [entry("table-q3.gguf", TABLE)],
    }
    return ModelConfig(
        "tiny", "Tiny", "someone/tiny", "b" * 40, 1, Capabilities(4096), quantizations, {}, {}
    )


def test_downloads_all_files_and_returns_the_first(hub: Hub, config: ModelConfig, tmp_path: Path):
    path = fetch_model(config, "Q4", tmp_path)
    assert path == tmp_path / "tiny" / "main.gguf"
    assert path.read_bytes() == MAIN
    assert sorted(p.name for p in path.parent.iterdir()) == ["main.gguf", "table.gguf"]


def test_finished_files_are_not_downloaded_again(hub: Hub, config: ModelConfig, tmp_path: Path):
    fetch_model(config, "Q4", tmp_path)
    hub.requests.clear()
    fetch_model(config, "Q4", tmp_path)
    assert hub.requests == []


def test_brief_errors_are_retried(hub: Hub, config: ModelConfig, tmp_path: Path):
    hub.fail = {2000: 2}
    hub.cut_short = {3000}
    assert fetch_model(config, "Q4", tmp_path).read_bytes() == MAIN


def test_an_interrupted_download_continues(hub: Hub, config: ModelConfig, tmp_path: Path):
    hub.fail = {5000: 99}
    with pytest.raises(DownloadError):
        fetch_model(config, "Q4", tmp_path)
    assert not (tmp_path / "tiny" / "main.gguf").exists()
    log = (tmp_path / "tiny" / "main.gguf.part.log").read_text().split("\n")[1:-1]
    hub.fail = {}
    hub.requests.clear()
    assert fetch_model(config, "Q4", tmp_path).read_bytes() == MAIN
    again = [start for name, start in hub.requests if name == "main.gguf"]
    assert 5000 in again
    assert len(again) == 6 - len(log)


def test_damaged_data_is_deleted_and_never_used(hub: Hub, config: ModelConfig, tmp_path: Path):
    hub.files["main.gguf"] = MAIN[:-1] + b"X"
    with pytest.raises(DownloadError, match="wrong SHA-256"):
        fetch_model(config, "Q4", tmp_path)
    assert list((tmp_path / "tiny").iterdir()) == []


def test_a_missing_file_fails_without_retries(hub: Hub, config: ModelConfig, tmp_path: Path):
    del hub.files["main.gguf"]
    with pytest.raises(DownloadError, match="404"):
        fetch_model(config, "Q4", tmp_path)
    assert len(hub.requests) <= 6


def test_quantizations_share_identical_files(hub: Hub, config: ModelConfig, tmp_path: Path):
    fetch_model(config, "Q4", tmp_path)
    hub.requests.clear()
    assert fetch_model(config, "Q3", tmp_path).read_bytes() == TABLE
    assert hub.requests == []


def test_cache_is_filled_and_then_used(hub: Hub, config: ModelConfig, tmp_path: Path):
    cache = tmp_path / "drive"
    cache.mkdir()
    fetch_model(config, "Q4", tmp_path / "vm1", cache)
    assert (cache / "tiny" / "main.gguf").read_bytes() == MAIN
    hub.requests.clear()
    assert fetch_model(config, "Q4", tmp_path / "vm2", cache).read_bytes() == MAIN
    assert hub.requests == []


def test_a_damaged_cache_is_replaced(hub: Hub, config: ModelConfig, tmp_path: Path):
    cached = tmp_path / "drive" / "tiny" / "main.gguf"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(MAIN[:-1] + b"X")
    path = fetch_model(config, "Q4", tmp_path / "vm", tmp_path / "drive")
    assert path.read_bytes() == MAIN
    assert cached.read_bytes() == MAIN


def test_too_little_disk_space_is_reported_first(
    hub: Hub, config: ModelConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    usage = type("Usage", (), {"free": 100})
    monkeypatch.setattr(download_model.shutil, "disk_usage", lambda path: usage)
    with pytest.raises(DownloadError, match="only 0.0 GB is free"):
        fetch_model(config, "Q4", tmp_path)
    assert hub.requests == []


def test_unknown_quantization(config: ModelConfig, tmp_path: Path):
    with pytest.raises(ConfigError, match="Available: Q4, Q3"):
        fetch_model(config, "Q8", tmp_path)


def test_only_the_hub_sees_the_token(
    hub: Hub, config: ModelConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "hf_token").write_text("hf_secret\n")
    monkeypatch.setattr(download_model, "TOKEN_FILE", tmp_path / "hf_token")
    fetch_model(config, "Q4", tmp_path)
    assert hub.tokens == {"hub": {"Bearer hf_secret"}, "file server": {None}}


def test_an_empty_token_file_means_no_token(
    hub: Hub, config: ModelConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    (tmp_path / "hf_token").write_text("\n")
    monkeypatch.setattr(download_model, "TOKEN_FILE", tmp_path / "hf_token")
    fetch_model(config, "Q4", tmp_path)
    assert hub.tokens == {"hub": {None}, "file server": {None}}


@pytest.mark.parametrize(
    ("token", "hint"), [("hf_old", "Check HF_TOKEN"), ("", "may need HF_TOKEN")]
)
def test_a_refused_login_names_the_setting(
    hub: Hub, config: ModelConfig, tmp_path: Path, monkeypatch, token: str, hint: str
):
    monkeypatch.setenv("HF_TOKEN", token)
    hub.refuse = 401
    with pytest.raises(DownloadError, match=hint) as error:
        fetch_model(config, "Q4", tmp_path)
    assert "hf_old" not in str(error.value)
