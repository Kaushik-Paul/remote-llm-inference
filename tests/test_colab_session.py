"""Tests with stand-ins for `colab` and `ssh`. Nothing here contacts Google."""

from __future__ import annotations

import json
import os
import pty
import shutil
import subprocess
import tarfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import start_server

ROOT = Path(__file__).parent.parent
FAKE_COLAB = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
box = Path(os.environ["BOX"])
args = sys.argv[1:]
retries = os.environ.get("COLAB_CLI_ASSIGN_RETRIES")
with (box / "calls").open("a") as log:
    log.write(json.dumps({"args": args, "retries": retries}) + "\\n")
assert args[0] == "--config"
sessions, action = Path(args[1]), args[2]
server = box / "server"  # exists while a runtime is running
if action == "sessions":
    if not server.exists():
        sessions.write_text("{}")
        print("[colab] No active sessions found on server.")
    else:
        for line in server.read_text().splitlines():
            endpoint, gpu = line.split()
            known = sessions.exists() and endpoint in sessions.read_text()
            name = "llm" if known else "?"
            print(f"[{name}] {endpoint} | Hardware: {gpu} | Shape: Standard | Variant: GPU")
elif action == "new":
    if (box / "refuse").exists():
        if (box / "browser").exists():  # the user connects in the browser after this
            server.write_text((box / "browser").read_text())
        sys.exit("[colab] Backend returned HTTP 503 while allocating L4.")
    server.write_text("gpu-l4-new L4")
    sessions.write_text('{"llm": {"endpoint": "gpu-l4-new"}}')
elif action == "stop":
    server.unlink()
    sessions.write_text("{}")
elif action == "exec":
    if (box / "exec-fails").exists():
        sys.exit(1)
    (box / "model-runs").touch()
"""
FAKE_SSH = """#!/bin/sh
case "$*" in
  *"-O check"*) test -e "$BOX/tunnel"; exit ;;
  *"-O exit"*) rm -f "$BOX/tunnel"; exit ;;
esac
printf '%s\\n' "$@" > "$BOX/ssh-args"
printf '%s\\n' "$@" >> "$BOX/ssh-log"
case "$*" in
  *" -N "*)
    test ! -e "$BOX/ssh-fails" || { echo "HTTP 429" >&2; exit 255; }
    touch "$BOX/tunnel"
    exit ;;
  *"start_server.py status"*)
    printf '%s\\n' "the-model is ready" "GPU: from ssh" "RAM: from ssh"
    exit ;;
esac
cat > "$BOX/upload.tgz"
"""
FAKE_CURL = """#!/bin/sh
test -e "$BOX/tunnel" && test -e "$BOX/model-runs"
"""

# The parts of the colab tool that runtime_usage.py imports.
FAKE_CLIENT = """
HIGH_MEM_ONLY_ACCELERATORS = {"L4"}
"""
FAKE_COMMON = """
import json, os
from pathlib import Path
from types import SimpleNamespace as Fake

class Text(str):
    value = property(str)

class State:
    def sync_sessions(self):
        box, sessions = Path(os.environ["BOX"]), Path(self.config_path)
        saved = json.loads(sessions.read_text()) if sessions.exists() else {}
        server = box / "server"
        proxy = Fake(url=os.environ.get("RUNTIME_URL", "http://127.0.0.1:9"), token="proxy-token")
        shape = Fake(name=os.environ.get("SHAPE", "STANDARD"))
        lines = server.read_text().splitlines() if server.exists() else []
        return {k: Fake(**v) for k, v in saved.items()}, [
            Fake(endpoint=e, accelerator=Text(gpu), machine_shape=shape, runtime_proxy_info=proxy)
            for e, gpu in map(str.split, lines)
        ]

state = State()
"""
RESOURCES = {  # a real answer from a T4 runtime, 2026-12-25
    "memory": {"totalBytes": 13605818368, "freeBytes": 6526414848},
    "disks": [
        {"filesystem": {"label": "kernel", "totalBytes": 253055008768, "usedBytes": 2603204608}}
    ],
    "gpus": [{"name": "Tesla T4", "memoryUsedBytes": 5388632064, "memoryTotalBytes": 16106127360}],
}


class Box:
    """A copy of the project with its own home folder and fake programs."""

    def __init__(self, path: Path):
        self.path = path
        self.project = path / "project"
        for folder in ("scripts", "models", "colab"):
            shutil.copytree(ROOT / folder, self.project / folder)
        shutil.copy(ROOT / ".env.example", self.project)
        for name, text in {"colab": FAKE_COLAB, "ssh": FAKE_SSH, "curl": FAKE_CURL}.items():
            program = path / "bin" / name
            program.parent.mkdir(exist_ok=True)
            program.write_text(text)
            program.chmod(0o755)
        package = path / "python" / "colab_cli"
        package.mkdir(parents=True)
        (package / "client.py").write_text(FAKE_CLIENT)
        (package / "common.py").write_text(FAKE_COMMON)
        (path / "home" / ".ssh").mkdir(parents=True)
        (path / "home" / ".ssh" / "id_ed25519").write_text("not a real key")
        self.env = {
            "PATH": f"{path / 'bin'}:{os.environ['PATH']}",
            "HOME": str(path / "home"),
            "BOX": str(path),
            "PYTHONPATH": str(path / "python"),
        }

    def run(self, *args: str, answer: str | None = None) -> tuple[int, str]:
        """Run the script. With an answer, it gets a terminal and the answer is typed in."""
        command = [str(self.project / "scripts" / "colab_session.sh"), *args]
        if answer is None:
            result = subprocess.run(
                command,
                check=False,
                env=self.env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            return result.returncode, result.stdout
        master, slave = pty.openpty()
        process = subprocess.Popen(command, env=self.env, stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        os.write(master, answer.encode() + b"\n")
        output = b""
        while True:
            try:
                data = os.read(master, 4096)
            except OSError:  # Linux reports the closed terminal as an error
                break
            if not data:
                break
            output += data
        os.close(master)
        return process.wait(), output.decode()

    def calls(self, action: str) -> list[dict]:
        path = self.path / "calls"
        lines = path.read_text().splitlines() if path.exists() else []
        return [c for c in map(json.loads, lines) if c["args"][2] == action]

    def key(self) -> str:
        lines = (self.project / ".env").read_text().splitlines()
        return next(x for x in lines if x.startswith("LLM_API_KEY=")).split("=", 1)[1]

    def settings(self) -> dict[str, str]:
        args = self.calls("exec")[-1]["args"]
        values = [args[i + 1] for i, arg in enumerate(args) if arg == "--env"]
        return dict(value.split("=", 1) for value in values)


@pytest.fixture
def box(tmp_path: Path) -> Box:
    return Box(tmp_path)


def test_only_a_person_can_start_a_runtime(box: Box):
    code, output = box.run("start")
    assert code == 1
    assert "needs a person at a terminal" in output
    assert box.calls("new") == []


def test_saying_no_starts_nothing(box: Box):
    code, output = box.run("start", answer="n")
    assert code == 1
    assert "nothing was started" in output
    assert box.calls("new") == []


def test_start_sets_everything_up(box: Box):
    code, output = box.run("start", "--context", "65536", answer="y")
    assert code == 0, output
    [new] = box.calls("new")
    assert new["retries"] == "0"
    assert new["args"][3:] == ["-s", "llm", "--gpu", "L4"]
    with tarfile.open(box.path / "upload.tgz") as archive:
        assert archive.extractfile("api_key").read().decode().strip() == box.key()
        assert archive.getmember("api_key").mode & 0o777 == 0o600
        assert "scripts/start_server.py" in archive.getnames()
    assert box.settings()["LLM_CONTEXT"] == "65536"
    config = json.loads((box.project / "build" / "clients" / "opencode.example.json").read_text())
    model = config["provider"]["colab"]["models"]["qwen4-35b-heretic"]
    assert model["limit"]["context"] == 65536
    assert "Ready: http://127.0.0.1:8080/v1" in output
    assert (box.path / "tunnel").exists()


def test_the_key_stays_secret(box: Box):
    _, output = box.run("start", answer="y")
    key = box.key()
    assert len(key) >= 32
    assert key not in output
    assert key not in (box.path / "calls").read_text()  # colab keeps a history of its input
    assert key not in (box.path / "ssh-log").read_text()
    assert (box.project / ".env").stat().st_mode & 0o777 == 0o600
    box.run("status")
    assert box.key() == key


def test_the_hugging_face_token_is_copied_privately(box: Box):
    example = (box.project / ".env.example").read_text()
    (box.project / ".env").write_text(example.replace("HF_TOKEN=", "HF_TOKEN=hf_secret"))
    code, output = box.run("start", answer="y")
    assert code == 0, output
    with tarfile.open(box.path / "upload.tgz") as archive:
        assert archive.extractfile("hf_token").read() == b"hf_secret\n"
        assert archive.getmember("hf_token").mode & 0o777 == 0o600
    assert "hf_secret" not in output
    assert "hf_secret" not in (box.path / "calls").read_text()
    assert "hf_secret" not in (box.path / "ssh-log").read_text()


def test_a_refused_start_is_not_repeated(box: Box):
    (box.path / "refuse").touch()
    code, output = box.run("start", answer="y\n")
    assert code == 1
    assert "Do not try again right away" in output
    assert "has no runtime" in output
    assert len(box.calls("new")) == 1
    assert box.calls("exec") == []

    # A second start refuses to call `colab new` again until the user clears the lock or connects in the browser.
    code, output = box.run("start", answer="y")
    assert code == 1
    assert "refused the last start" in output
    assert "rm " in output
    assert len(box.calls("new")) == 1

    _, status_output = box.run("status")
    assert "Last start was refused" in status_output

    # Connecting in the browser lets `start` adopt it and clears the refusal lock.
    (box.path / "refuse").unlink()
    (box.path / "server").write_text("gpu-l4-s-browser L4")
    code, output = box.run("start", answer="y")
    assert code == 0, output
    assert len(box.calls("new")) == 1

    # After stopping, a normal CLI start works again.
    assert box.run("stop")[0] == 0
    assert box.run("start", answer="y")[0] == 0
    assert len(box.calls("new")) == 2


def test_clearing_refusal_lock_allows_cli_start_again(box: Box):
    (box.path / "refuse").touch()
    assert box.run("start", answer="y\n")[0] == 1
    assert len(box.calls("new")) == 1

    refused = box.path / "home" / ".local" / "state" / "remote-llm-inference" / "refused"
    assert refused.exists()
    refused.unlink()
    (box.path / "refuse").unlink()

    code, output = box.run("start", answer="y")
    assert code == 0, output
    assert len(box.calls("new")) == 2


def test_after_a_refusal_start_continues_with_the_browser(box: Box):
    (box.path / "refuse").touch()
    (box.path / "browser").write_text("gpu-l4-s-browser L4")
    code, output = box.run("start", answer="y\n\ny")
    assert code == 0, output
    assert len(box.calls("new")) == 1
    assert "Ready: " in output


def test_start_uses_a_runtime_from_the_browser(box: Box):
    (box.path / "server").write_text("gpu-l4-s-browser L4")
    code, output = box.run("start", answer="y")
    assert code == 0, output
    assert box.calls("new") == []


def test_start_again_only_reopens_the_tunnel(box: Box):
    box.run("start", answer="y")
    box.run("disconnect")
    assert not (box.path / "tunnel").exists()
    code, output = box.run("start", answer="")
    assert (code, "Ready: " in output) == (0, True)
    assert len(box.calls("exec")) == 1
    (box.path / "model-runs").unlink()  # the server stopped, so it is set up again
    assert box.run("start", answer="")[0] == 0
    assert len(box.calls("exec")) == 2
    assert box.run("start", "--context", "32768", answer="")[0] == 0
    assert box.settings()["LLM_CONTEXT"] == "32768"
    assert len(box.calls("new")) == 1


def test_only_one_runtime_at_a_time(box: Box):
    (box.path / "server").write_text("gpu-t4-other T4")
    code, output = box.run("start", answer="y")
    assert code == 1
    assert "has T4, not L4" in output
    assert box.calls("new") == []


def test_adopt_uses_the_runtime_from_the_browser(box: Box):
    (box.path / "server").write_text("gpu-l4-s-browser L4")
    code, output = box.run("adopt", "--context", "65536", answer="y")
    assert code == 0, output
    assert box.calls("new") == []
    path = Path(box.calls("sessions")[0]["args"][1])
    assert json.loads(path.read_text())["llm"]["endpoint"] == "gpu-l4-s-browser"
    assert path.stat().st_mode & 0o777 == 0o600
    assert box.settings()["LLM_CONTEXT"] == "65536"
    assert box.run("connect")[0] == 0
    assert box.run("stop")[0] == 0
    assert not (box.path / "server").exists()


@pytest.mark.parametrize(
    ("server", "answer", "message"),
    [
        (None, "y", "has no runtime"),
        ("gpu-t4-other T4", "y", "has T4, not L4"),
        ("gpu-l4-a L4\ngpu-l4-b L4", "y", "several runtimes"),
        ("gpu-l4-a L4", "n", "nothing was changed"),
        ("gpu-l4-a L4", None, "needs a person at a terminal"),
    ],
)
def test_adopt_leaves_other_runtimes_alone(box: Box, server, answer, message):
    if server:
        (box.path / "server").write_text(server)
    code, output = box.run("adopt", answer=answer)
    assert code == 1
    assert message in output
    assert box.calls("exec") == []
    box.run("stop")
    assert box.calls("stop") == []


def test_wrong_settings_fail_before_anything_starts(box: Box):
    code, output = box.run("start", "--context", "5000", answer="y")
    assert code == 1
    assert "no L4 preset for UD-IQ4_XS at 5000" in output
    assert box.calls("new") == []


def test_setup_passes_every_setting_again(box: Box):
    box.run("start", "--context", "65536", answer="y")
    code, _ = box.run("setup", "--profile", "chat", "--no-tests")
    assert code == 0
    assert len(box.calls("new")) == 1
    settings = box.settings()
    assert settings["LLM_CONTEXT"] == ""  # not the value of the last run
    assert (settings["LLM_PROFILE"], settings["LLM_SMOKE_TESTS"]) == ("chat", "0")


def test_a_failed_setup_says_the_runtime_is_running(box: Box):
    (box.path / "exec-fails").touch()
    code, output = box.run("start", answer="y")
    assert code == 1
    assert "still running" in output


def test_connect_forwards_only_to_this_computer(box: Box):
    code, output = box.run("connect")
    assert (code, "no runtime" in output) == (1, True)
    box.run("start", answer="y")
    code, output = box.run("connect")
    assert code == 0
    args = (box.path / "ssh-args").read_text().splitlines()
    assert f"127.0.0.1:8080:127.0.0.1:{start_server.PORT}" in args
    assert "-f" in args  # in the background
    proxy = next(arg for arg in args if arg.startswith("ProxyCommand="))
    assert "--proxy-mode" in proxy
    assert " -s " not in proxy  # would create a runtime
    assert "already open" in output
    box.run("disconnect")
    (box.path / "ssh-fails").touch()
    code, output = box.run("connect")
    assert (code, "HTTP 429" in output) == (1, True)


def test_run_uses_the_project_folder_on_the_runtime(box: Box):
    assert box.run("run", "ls")[0] == 1  # no runtime yet
    box.run("start", answer="y")
    assert box.run("run", "tail build/run/server.log")[0] == 0
    last = (box.path / "ssh-args").read_text().splitlines()[-1]
    assert last == "cd /content/llm && tail build/run/server.log"
    assert "give one command" in box.run("run")[1]


@pytest.fixture
def runtime(box: Box):
    """Answers like a Colab runtime, and collects the requests."""
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append((self.path, self.headers["X-Colab-Runtime-Proxy-Token"]))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b")]}'\n" + json.dumps(RESOURCES).encode())

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        box.env["RUNTIME_URL"] = f"http://127.0.0.1:{server.server_port}/"
        yield requests
        server.shutdown()


@pytest.mark.parametrize(("shape", "text"), [("STANDARD", "standard"), ("HIGH_RAM", "high")])
def test_status_shows_any_runtime(box: Box, runtime: list, shape: str, text: str):
    (box.path / "server").write_text("gpu-t4-s-other T4")
    box.env["SHAPE"] = shape
    code, output = box.run("status")
    assert code == 0, output
    assert f"Runtime: T4, {text} RAM (gpu-t4-s-other), not used by this project\n" in output
    assert "GPU memory: 5.0 of 15.0 GiB used (33%), 10.0 GiB free" in output
    assert "RAM: 6.6 of 12.7 GiB used (52%), 6.1 GiB free" in output
    assert "Disk: 2.4 of 235.7 GiB used (1%), 233.3 GiB free" in output
    assert runtime == [("/api/colab/resources", "proxy-token")]  # one request, nothing else
    assert not (box.path / "ssh-log").exists()


def test_status_shows_the_model_through_an_open_tunnel(box: Box, runtime: list):
    assert "No runtime is running" in box.run("status")[1]
    box.run("start", answer="y")
    code, output = box.run("status")
    assert code == 0, output
    assert "Runtime: L4, high RAM (gpu-l4-new)\n" in output
    assert "the-model is ready" in output
    assert "from ssh" not in output  # the runtime's own figures are already shown

    box.run("disconnect")
    assert "the-model is ready" not in box.run("status")[1]


def test_status_survives_missing_figures(box: Box):
    box.run("start", answer="y")
    code, output = box.run("status")
    assert (code, "the runtime did not answer" in output) == (0, True)
    assert "Tunnel: connected" in output

    # A new version of the colab tool can change what the script imports.
    (box.path / "python" / "colab_cli" / "common.py").write_text("")
    code, output = box.run("status")
    assert (code, "Could not read the runtimes" in output) == (0, True)
    assert "[llm] gpu-l4-new | Hardware: L4" in output


def test_stop_deletes_the_runtime(box: Box):
    box.run("start", answer="y")
    code, output = box.run("stop")
    assert code == 0
    assert "No active sessions" in output
    assert not (box.path / "tunnel").exists()
    assert box.run("stop")[0] == 0


def test_a_runtime_that_colab_ended_is_forgotten(box: Box):
    box.run("start", answer="y")
    (box.path / "server").unlink()
    assert box.run("stop")[0] == 0
    assert box.calls("stop") == []
    assert box.run("start", answer="y")[0] == 0
