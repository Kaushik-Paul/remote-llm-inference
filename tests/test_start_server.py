from __future__ import annotations

import json
import os
import socket
import urllib.error
import urllib.request
from pathlib import Path

import model_config
import pytest
import start_server
from download_model import WEIGHTS_DIR, model_dir
from model_config import ConfigError, load_model
from start_server import LLAMA_DIR, build_command, detect_hardware, gpu_type

TEST_MODELS = Path(__file__).parent / "models"
SMI = """#!/bin/sh
case "$1" in
  --query-gpu=*) echo "{row}" ;;
  *) echo "| NVIDIA-SMI 580.1  Driver Version: 580.1  CUDA Version: 13.0 |" ;;
esac
"""


def script(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    path.chmod(0o755)
    return path


@pytest.fixture
def l4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pretend that this machine has an L4."""
    row = "NVIDIA L4, 23034, 22600, 580.1, 8.9"
    script(tmp_path / "bin" / "nvidia-smi", SMI.replace("{row}", row))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")


@pytest.fixture
def run_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(start_server, "RUN_DIR", tmp_path / "run")
    monkeypatch.setattr(start_server, "STATE", tmp_path / "run" / "server.json")
    monkeypatch.setattr(start_server, "LOG", tmp_path / "run" / "server.log")
    return tmp_path / "run"


@pytest.fixture
def test_models(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(start_server, "load_model", lambda alias: load_model(alias, TEST_MODELS))


def command(alias: str, profile: str = "coding", models: Path = model_config.MODELS_DIR, **kwargs):
    config = load_model(alias, models)
    gpu = next(iter(config.gpus))
    return build_command(
        config,
        config.preset(gpu, context=kwargs.pop("context", None)),
        profile,
        model=Path("/w/model.gguf"),
        server=Path("/l/llama-server"),
        api_key_file=Path("/key"),
        port=8080,
        **kwargs,
    )


def value(args: list[str], flag: str) -> str:
    assert args.count(flag) == 1, f"{flag} appears {args.count(flag)} times"
    return args[args.index(flag) + 1]


def test_detects_the_gpu(l4):
    hardware = detect_hardware()
    assert hardware.gpu == "NVIDIA L4"
    assert (hardware.vram_total_mib, hardware.vram_free_mib) == (23034, 22600)
    assert (hardware.cuda, hardware.compute_capability) == ("13.0", "8.9")
    assert "GPU memory: 0.4 of 22.5 GiB used (2%), 22.1 GiB free" in hardware.describe()
    assert 0 < hardware.ram_available_gib < hardware.ram_total_gib
    assert 0 < hardware.disk_free_gib < hardware.disk_total_gib


@pytest.mark.parametrize(
    ("name", "expected"),
    [("NVIDIA L4", "L4"), ("Tesla T4", "T4"), ("NVIDIA L40S", "NVIDIA L40S"), ("CPU", "CPU")],
)
def test_gpu_type(name: str, expected: str):
    assert gpu_type(name, ["L4", "T4"]) == expected


def test_command_is_private_and_exact():
    args = command("qwen4-35b-heretic", context=65536)
    assert value(args, "--host") == "127.0.0.1"
    assert value(args, "--api-key-file") == "/key"
    assert value(args, "--ctx-size") == "65536"
    assert value(args, "--fit") == "off"
    assert int(value(args, "--reasoning-budget")) < int(value(args, "--predict"))


def test_profiles_change_sampling_and_thinking():
    args = command("qwen4-35b-heretic", "chat")
    assert value(args, "--temp") == "0.7"
    assert json.loads(value(args, "--chat-template-kwargs")) == {"enable_thinking": False}
    assert "--reasoning-budget" not in args


def test_optional_features():
    assert "draft-mtp" in command("qwen4-35b-heretic", speculative=True)
    assert "--spec-type" not in command("qwen4-35b-heretic")
    with pytest.raises(ConfigError, match="no speculative"):
        command("stories260k", models=TEST_MODELS, speculative=True)


def test_extra_args_cannot_open_the_server_up():
    assert command("qwen4-35b-heretic", extra=["--n-cpu-moe", "4"])[-1] == "4"
    with pytest.raises(ConfigError, match="set by the start script"):
        command("qwen4-35b-heretic", extra=["--host", "0.0.0.0"])


def test_dry_run_on_an_l4(l4, capsys: pytest.CaptureFixture[str]):
    assert start_server.main(["start", "qwen4-35b-heretic", "--dry-run"]) == 0
    output = capsys.readouterr().out
    assert "GPU: NVIDIA L4\n" in output
    assert "Context: 65536" in output


def fake_weights(base: Path, alias: str, models: Path) -> None:
    config = load_model(alias, models)
    for files in config.quantizations.values():
        for file in files:
            path = model_dir(config, base) / file.path
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as handle:
                handle.truncate(file.size)  # takes no disk space


def test_out_of_memory_lists_the_alternatives(
    l4, run_dir: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    fake_weights(tmp_path / "weights", "qwen4-35b-heretic", model_config.MODELS_DIR)
    (tmp_path / "key").write_text("secret-key")
    script(
        tmp_path / "llama" / "llama-server",
        '#!/bin/sh\n[ "$1" = --version ] && echo "version: 1.2.0 (build 13368, x)" && exit 0\n'
        'echo "cudaMalloc failed: out of memory" >&2\nexit 1\n',
    )
    args = ["start", "qwen4-35b-heretic", "--context", "65536", "--port", "18099"]
    args += ["--weights", str(tmp_path / "weights"), "--llama-dir", str(tmp_path / "llama")]
    assert start_server.main([*args, "--api-key-file", str(tmp_path / "key")]) == 1
    captured = capsys.readouterr()
    assert "Out of memory: UD-IQ4_XS at 65536" in captured.err
    assert "--context 32768" in captured.err
    assert "--context 131072" not in captured.err
    assert "secret-key" not in captured.out + captured.err
    assert not (run_dir / "server.json").exists()


@pytest.mark.skipif(
    not (LLAMA_DIR / "llama-server").exists()
    or not (WEIGHTS_DIR / "stories260k" / "stories260K-f32-00002-of-00002.gguf").exists(),
    reason="needs the CPU build and the test model, see 'Conventions' in AGENTS.md",
)
def test_real_server_starts_restarts_and_stops(
    test_models, run_dir: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    key = tmp_path / "key"
    key.write_text("secret-key\n")
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    monkeypatch.setenv("LLAMA_ARG_CTX_SIZE", "64")
    args = ["start", "stories260k", "--gpu", "CPU", "--port", str(port), "--api-key-file", str(key)]

    def props(token: str) -> dict:
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/props", headers={"Authorization": f"Bearer {token}"}
        )
        with urllib.request.urlopen(request) as response:
            return json.load(response)

    try:
        assert start_server.main(args) == 0
        first = start_server.read_state()["pid"]
        assert props("secret-key")["default_generation_settings"]["n_ctx"] == 1024
        with pytest.raises(urllib.error.HTTPError, match="401"):
            props("wrong")

        assert start_server.main(args) == 0  # the same settings keep the server
        assert start_server.read_state()["pid"] == first

        assert start_server.main([*args, "--context", "512"]) == 0  # new settings restart it
        assert start_server.read_state()["pid"] != first
        assert props("secret-key")["default_generation_settings"]["n_ctx"] == 512
        second = start_server.read_state()["pid"]
        assert start_server.main(["restart"]) == 0
        assert start_server.read_state()["pid"] != second
        assert props("secret-key")["default_generation_settings"]["n_ctx"] == 512
        assert start_server.main(["status"]) == 0
    finally:
        assert start_server.main(["stop"]) == 0
    assert start_server.main(["status"]) == 1
    assert start_server.main(["restart"]) == 1


def test_stop_never_touches_a_foreign_process(run_dir: Path):
    run_dir.mkdir()
    state = {"pid": os.getpid(), "command": ["/l/llama-server"]}
    (run_dir / "server.json").write_text(json.dumps(state))
    assert start_server.stop_server() is False
