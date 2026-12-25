"""Start, stop or inspect llama-server for a model from models/<alias>.toml.

    python3 scripts/start_server.py start ALIAS [--context N] [--profile NAME]
    python3 scripts/start_server.py status | restart | stop

The server only listens on 127.0.0.1 and always needs the API key. The chosen settings are
printed and never lowered on their own: if they do not fit, the script says so and stops.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from download_model import WEIGHTS_DIR, is_complete, model_dir
from model_config import ConfigError, ModelConfig, Preset, check_server_args, load_model

BUILD_DIR = Path(__file__).resolve().parent.parent / "build"
LLAMA_DIR = BUILD_DIR / "llama.cpp" / "current"
RUN_DIR = Path(os.environ.get("LLM_RUN_DIR") or BUILD_DIR / "run")
STATE = RUN_DIR / "server.json"
LOG = RUN_DIR / "server.log"
PORT = 8090  # not 8080: Colab's own web server uses that on every runtime
OUT_OF_MEMORY = re.compile(r"out of memory|(failed|unable) to allocate", re.IGNORECASE)


class ServerError(RuntimeError):
    pass


def usage(total: float, free: float) -> str:
    used = total - free
    return f"{used:.1f} of {total:.1f} GiB used ({used / total:.0%}), {free:.1f} GiB free"


@dataclass(frozen=True)
class Hardware:
    gpu: str  # the full name, or "CPU"
    vram_total_mib: int
    vram_free_mib: int
    driver: str
    cuda: str
    compute_capability: str
    ram_total_gib: float
    ram_available_gib: float
    disk_total_gib: float
    disk_free_gib: float

    def describe(self) -> str:
        lines = [f"GPU: {self.gpu}"]
        if self.vram_total_mib:
            lines.append(
                f"CUDA: {self.cuda}, driver {self.driver}, "
                f"compute capability {self.compute_capability}"
            )
            total, free = self.vram_total_mib / 1024, self.vram_free_mib / 1024
            lines.append(f"GPU memory: {usage(total, free)}")
        # Available RAM includes the file cache, so a memory-mapped model file is not "used".
        lines.append(f"RAM: {usage(self.ram_total_gib, self.ram_available_gib)}")
        lines.append(f"Disk: {usage(self.disk_total_gib, self.disk_free_gib)}")
        return "\n".join(lines)


def detect_hardware() -> Hardware:
    meminfo = Path("/proc/meminfo").read_text()
    ram = [
        int(re.search(rf"{field}:\s+(\d+)", meminfo)[1]) / 1024**2
        for field in ("MemTotal", "MemAvailable")
    ]
    space = shutil.disk_usage(BUILD_DIR.parent)
    disk = [space.total / 1024**3, space.free / 1024**3]
    if not shutil.which("nvidia-smi"):
        return Hardware("CPU", 0, 0, "", "", "", *ram, *disk)
    query = "name,memory.total,memory.free,driver_version,compute_cap"
    command = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    try:
        rows = subprocess.run(command, capture_output=True, text=True, check=True).stdout
        name, total, free, driver, capability = map(str.strip, rows.splitlines()[0].split(","))
        overview = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True)
        cuda = re.search(r"CUDA Version:\s*([\d.]+)", overview.stdout)
        cuda_version = cuda[1] if cuda else "unknown"
        return Hardware(name, int(total), int(free), driver, cuda_version, capability, *ram, *disk)
    except (subprocess.CalledProcessError, IndexError, ValueError) as error:
        raise ServerError(f"nvidia-smi does not report a usable GPU: {error}") from error


def gpu_type(name: str, known: list[str]) -> str:
    """Match a full name such as "NVIDIA L4" to a GPU type in the config."""
    words = re.split(r"[\s-]+", name)
    return next((gpu for gpu in known if gpu in words), name)


def build_command(
    config: ModelConfig,
    preset: Preset,
    profile_name: str,
    *,
    model: Path,
    server: Path,
    api_key_file: Path,
    port: int,
    speculative: bool = False,
    extra: list[str] | None = None,
) -> list[str]:
    if profile_name not in config.profiles:
        options = ", ".join(config.profiles)
        raise ConfigError(f"{config.alias} has no profile {profile_name!r}. Available: {options}")
    if speculative and not config.speculative:
        raise ConfigError(f"{config.alias} has no speculative decoding settings")
    check_server_args(extra or [])
    profile = config.profiles[profile_name]

    command = [str(server), "--model", str(model), "--alias", config.alias]
    command += ["--ctx-size", str(preset.context), "--parallel", "1"]
    # llama.cpp lowers settings by itself when --fit is on, which is the default.
    command += ["--fit", "off", "--n-gpu-layers", "all"]
    command += ["--host", "127.0.0.1", "--port", str(port), "--api-key-file", str(api_key_file)]
    command += ["--no-ui", "--predict", str(preset.max_output)]
    if profile.reasoning:
        # Thinking counts as output. Keep half of the limit for the answer itself.
        command += ["--reasoning-budget", str(preset.max_output // 2)]
    for name, value in profile.sampling.items():
        command += [f"--{name.replace('_', '-')}", str(value)]
    if profile.chat_template_kwargs:
        command += ["--chat-template-kwargs", json.dumps(profile.chat_template_kwargs)]
    command += config.server_args + preset.server_args + profile.server_args
    if speculative:
        command += config.speculative.server_args
    return command + (extra or [])


def check_build(server: Path, minimum: int) -> int:
    if not server.exists():
        raise ServerError(f"{server} is missing. Run scripts/install_llama_cpp.sh first")
    result = subprocess.run([server, "--version"], capture_output=True, text=True, check=False)
    match = re.search(r"build (\d+)", result.stdout + result.stderr)
    if not match:
        raise ServerError(f"{server} does not start:\n{result.stderr.strip()}")
    if int(match[1]) < minimum:
        raise ServerError(f"llama.cpp build {match[1]} is too old, this model needs {minimum}")
    return int(match[1])


def read_state() -> dict[str, Any] | None:
    """Return the settings of the running server, or None if it is not running."""
    try:
        state = json.loads(STATE.read_text())
        command = Path(f"/proc/{state['pid']}/cmdline").read_bytes().split(b"\0")
    except (OSError, ValueError, KeyError):
        return None
    # A process ID can be reused, so make sure this is still our server.
    return state if command[0].decode() == state["command"][0] else None


def is_healthy(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def stop_server(timeout: float = 30) -> bool:
    state = read_state()
    if state:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.kill(state["pid"], sig)
            except ProcessLookupError:
                break
            deadline = time.monotonic() + timeout
            while read_state() and time.monotonic() < deadline:
                time.sleep(0.1)
            if not read_state():
                break
    STATE.unlink(missing_ok=True)
    return state is not None


def explain_failure(config: ModelConfig, gpu: str, preset: Preset) -> str:
    log = LOG.read_text(errors="replace")
    tail = "\n".join(log.splitlines()[-15:])
    if not OUT_OF_MEMORY.search(log):
        return f"llama-server stopped while starting. The end of {LOG}:\n{tail}"
    smaller = [
        f"  --quantization {p.quantization} --context {p.context}"
        for p in config.gpus[gpu].presets
        if p != preset and (p.context < preset.context or p.quantization != preset.quantization)
    ]
    # Moving some expert layers to the CPU keeps the quantization and the context.
    advice = "\n".join(smaller) or "  (no smaller preset in the model config)"
    return (
        f"Out of memory: {preset.quantization} at {preset.context} does not fit on this {gpu}.\n"
        f"Nothing was changed. Start again with one of these:\n{advice}\n"
        f"or, for a mixture-of-experts model, keep this preset and add:\n"
        f'  --extra-args="--n-cpu-moe 4"\nThe end of {LOG}:\n{tail}'
    )


def start(args: argparse.Namespace) -> dict[str, Any]:
    config = load_model(args.alias)
    hardware = detect_hardware()
    print(hardware.describe())
    gpu = gpu_type(hardware.gpu, list(config.gpus)) if args.gpu is None else args.gpu
    preset = config.preset(gpu, quantization=args.quantization, context=args.context)
    files = config.quantizations[preset.quantization]
    folder = model_dir(config, args.weights)
    server = args.llama_dir / "llama-server"
    command = build_command(
        config,
        preset,
        args.profile,
        model=folder / files[0].path,
        server=server,
        api_key_file=args.api_key_file,
        port=args.port,
        speculative=args.speculative,
        extra=shlex.split(args.extra_args),
    )

    estimate = preset.estimated_vram_mib
    print(f"\nModel: {config.name} ({config.alias})")
    print(f"Quantization: {preset.quantization}")
    print(f"Context: {preset.context}" + (" (experimental)" if preset.experimental else ""))
    print(f"Profile: {args.profile} ({config.profiles[args.profile].description})")
    print(f"Speculative decoding: {'on' if args.speculative else 'off'}")
    print(f"VRAM estimate: {f'{estimate} MiB' if estimate else 'none'}")
    print(f"Command: {shlex.join(command)}\n", flush=True)
    if args.dry_run:
        return {}

    running = read_state()
    if running and running["command"] == command and is_healthy(args.port):
        print("Already running with these settings.")
        return running
    check_build(server, config.min_llama_cpp_build)
    missing = [f.path for f in files if not is_complete(folder / f.path, f)]
    if missing:
        raise ServerError(f"missing or incomplete: {', '.join(missing)}. Download the model first")
    if not args.api_key_file.is_file() or not args.api_key_file.read_text().strip():
        raise ServerError(f"no API key in {args.api_key_file}")

    if running:
        print("Stopping the running server")
    stop_server()
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", args.port)) == 0:
            raise ServerError(f"port {args.port} is used by another program")
    free = detect_hardware().vram_free_mib
    if estimate and free and estimate > free:
        print(f"Warning: the estimate is higher than the {free} MiB of free VRAM. Trying anyway.")

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    # Settings from the environment could override the ones shown above.
    env = {k: v for k, v in os.environ.items() if not k.startswith("LLAMA_")}
    started = time.time()
    with LOG.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=log,
            stdin=subprocess.DEVNULL,
            env=env,
            start_new_session=True,
        )
    state = {
        "pid": process.pid,
        "port": args.port,
        "alias": config.alias,
        "gpu": gpu,
        "quantization": preset.quantization,
        "context": preset.context,
        "profile": args.profile,
        "speculative": args.speculative,
        "extra_args": args.extra_args,
        "started": started,
        "command": command,
        "arguments": args.given,  # for "restart" and the benchmark
        "hardware": asdict(hardware),
    }
    STATE.write_text(json.dumps(state, indent=2))

    print("Loading the model", flush=True)
    note = started
    try:
        while not is_healthy(args.port):
            if process.poll() is not None:
                STATE.unlink(missing_ok=True)
                raise ServerError(explain_failure(config, gpu, preset))
            if time.time() - started > args.timeout:
                raise ServerError(f"not ready after {args.timeout} seconds. See {LOG}")
            if time.time() - note > 15:
                note = time.time()
                print(f"  still loading after {note - started:.0f} seconds", flush=True)
            time.sleep(0.25)
    except BaseException:
        if process.poll() is None:
            process.terminate()
            process.wait(30)
        STATE.unlink(missing_ok=True)
        raise
    state["load_seconds"] = round(time.time() - started, 2)
    STATE.write_text(json.dumps(state, indent=2))
    print(f"Ready after {state['load_seconds']} seconds on http://127.0.0.1:{args.port}/v1")
    if hardware.vram_total_mib:
        used = hardware.vram_total_mib - detect_hardware().vram_free_mib
        print(f"VRAM in use (measured): {used} of {hardware.vram_total_mib} MiB")
    return state


def status() -> int:
    state = read_state()
    if not state:
        print("The server is not running.")
        print(detect_hardware().describe())
        return 1
    health = "ready" if is_healthy(state["port"]) else "not answering"
    minutes = (time.time() - state["started"]) / 60
    print(f"{state['alias']} is {health}, running for {minutes:.0f} minutes")
    print(f"{state['quantization']}, context {state['context']}, profile {state['profile']}")
    print(detect_hardware().describe())
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start, stop or inspect llama-server.")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("stop")
    commands.add_parser("status")
    commands.add_parser("restart", help="stop the server and start it with the same settings")
    run = commands.add_parser("start")
    run.add_argument("alias")
    run.add_argument("--quantization", help="default: from the model config")
    run.add_argument("--context", type=int, help="default: from the model config")
    run.add_argument("--profile", default="coding")
    run.add_argument("--speculative", action="store_true", help="turn on speculative decoding")
    run.add_argument("--extra-args", default="", help='more flags: --extra-args="--n-cpu-moe 4"')
    run.add_argument("--gpu", help="use the presets of this GPU type instead of the detected one")
    run.add_argument("--port", type=int, default=PORT)
    run.add_argument("--api-key-file", type=Path, default=BUILD_DIR.parent / "api_key")
    run.add_argument("--weights", type=Path, default=WEIGHTS_DIR)
    run.add_argument("--llama-dir", type=Path, default=LLAMA_DIR)
    run.add_argument("--timeout", type=int, default=900, help="seconds to wait for the model")
    run.add_argument("--dry-run", action="store_true", help="only show what would be started")
    argv = sys.argv[1:] if argv is None else argv
    args = parser.parse_args(argv)
    args.given = argv
    try:
        if args.action == "status":
            return status()
        if args.action == "stop":
            print("Stopped." if stop_server() else "The server is not running.")
            return 0
        if args.action == "restart":
            state = read_state()
            if not state:
                raise ServerError("the server is not running")
            stop_server()
            return main(state["arguments"])
        start(args)
    except (ConfigError, ServerError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
