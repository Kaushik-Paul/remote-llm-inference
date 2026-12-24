"""Measure a running server. Every number printed is measured, unless marked as an estimate.

    python3 scripts/benchmark.py [--prompts 500 4000] [--runs 2] [--units-per-hour N]

On the GPU machine it can also compare settings. Each variant is a name and the options for
"start_server.py start" that differ from the running server, which is restored at the end:

    python3 scripts/benchmark.py --variant "64K=--context 65536" --variant "MTP=--speculative"
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import statistics
import subprocess
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import start_server
from api_client import Api, ApiError, add_connection_options, connect

RESULTS_DIR = Path(__file__).resolve().parent.parent / "benchmark-results"
FILLER = "The quick brown fox jumps over the lazy dog near the quiet river bank. "


def make_prompt(api: Api, tokens: int) -> str:
    """Build a prompt of about this many tokens that no cache has seen before."""
    with api.open(f"{api.root}/tokenize", {"content": FILLER * 20}) as response:
        per_filler = len(json.load(response)["tokens"]) / 20
    text = FILLER * max(1, round(tokens / per_filler))
    return f"{uuid.uuid4()}\n{text}\nContinue this text with a long story."


def measure(api: Api, prompt: str, output: int) -> dict[str, float]:
    started = time.monotonic()
    first, previous, longest_gap, chunks, timings = None, None, 0.0, 0, None
    stream = api.stream(
        [{"role": "user", "content": prompt}],
        max_tokens=output,
        ignore_eos=True,  # always generate the same amount
        cache_prompt=False,
    )
    for arrived, chunk in stream:
        timings = chunk.get("timings") or timings
        delta = chunk["choices"][0]["delta"] if chunk["choices"] else {}
        if not (delta.get("content") or delta.get("reasoning_content")):
            continue
        first = first or arrived
        longest_gap = max(longest_gap, arrived - (previous or arrived))
        previous = arrived
        chunks += 1
    if first is None or timings is None:
        raise ApiError(200, "the stream had no text or no timings")
    return {
        "prompt_tokens": timings["prompt_n"],
        "output_tokens": timings["predicted_n"],
        "prompt_tokens_per_second": timings["prompt_per_second"],
        "output_tokens_per_second": timings["predicted_per_second"],
        "first_token_seconds": first - started,
        "total_seconds": time.monotonic() - started,
        "longest_gap_seconds": longest_gap,
        "chunks": chunks,
    }


def memory(state: dict[str, Any] | None) -> dict[str, float]:
    """Memory use of the local server. Empty when the server is on another machine."""
    if not state:
        return {}
    status = Path(f"/proc/{state['pid']}/status").read_text()
    peak = int(re.search(r"VmHWM:\s+(\d+)", status)[1]) / 1024
    # Pages of the memory-mapped model file count here too, but Linux can drop them.
    anonymous = int(re.search(r"RssAnon:\s+(\d+)", status)[1]) / 1024
    result = {"ram_peak_mib": round(peak), "ram_without_files_mib": round(anonymous)}
    hardware = start_server.detect_hardware()
    if hardware.vram_total_mib:
        result["vram_used_mib"] = hardware.vram_total_mib - hardware.vram_free_mib
    return result


def benchmark(api: Api, name: str, args: argparse.Namespace, local: bool) -> dict[str, Any]:
    context = api.context()
    state = start_server.read_state() if local else None
    sizes = args.prompts or [500, 4000, context * 3 // 4]
    result: dict[str, Any] = {"name": name, "model": api.model(), "context": context, "sizes": []}
    if state:
        keys = ("quantization", "profile", "speculative", "extra_args", "load_seconds")
        result |= {key: state[key] for key in keys}
    print(f"\n{name}: context {context}")
    if state:
        print(f"  model loaded in {state['load_seconds']} s")
    print("  prompt tokens | prompt tok/s | output tok/s | first token | total | longest gap")
    measure(api, make_prompt(api, 50), 16)  # warm up, not counted
    for size in sorted(set(sizes)):
        if size + args.output + 100 > context:
            print(f"  {size:>13} | does not fit in this context")
            continue
        runs = [measure(api, make_prompt(api, size), args.output) for _ in range(args.runs)]
        median = {key: statistics.median(run[key] for run in runs) for key in runs[0]}
        result["sizes"].append({"requested_tokens": size, "median": median, "runs": runs})
        print(
            f"  {median['prompt_tokens']:>13.0f} | {median['prompt_tokens_per_second']:>12.1f} | "
            f"{median['output_tokens_per_second']:>12.1f} | {median['first_token_seconds']:>9.2f} s"
            f" | {median['total_seconds']:>3.1f} s | {median['longest_gap_seconds']:.2f} s"
        )
        if args.units_per_hour:
            per_unit = median["output_tokens_per_second"] * 3600 / args.units_per_hour
            print(f"                  estimate: {per_unit:,.0f} output tokens per compute unit")
    result |= memory(state)
    for key, label in [
        ("vram_used_mib", "VRAM in use"),
        ("ram_peak_mib", "peak RAM, including pages of the model file"),
        ("ram_without_files_mib", "RAM without the model file"),
    ]:
        if key in result:
            print(f"  {label}: {result[key]} MiB")
    return result


def parse_variant(text: str) -> tuple[str, list[str]]:
    name, separator, options = text.partition("=")
    if not (name and separator):
        raise argparse.ArgumentTypeError('use "NAME=OPTIONS", for example "64K=--context 65536"')
    return name, shlex.split(options)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure a running server.")
    add_connection_options(parser)
    parser.add_argument("--prompts", type=int, nargs="+", help="prompt sizes in tokens")
    parser.add_argument("--output", type=int, default=256, help="tokens to generate per run")
    parser.add_argument("--runs", type=int, default=2, help="runs per size; the median is shown")
    parser.add_argument("--variant", type=parse_variant, action="append", default=[])
    parser.add_argument("--units-per-hour", type=float, help="your Colab rate, see 'colab usage'")
    args = parser.parse_args(argv)
    if args.runs < 1 or args.output < 2:
        parser.error("--runs must be at least 1 and --output at least 2")

    api = connect(args)
    state = start_server.read_state()
    local = state is not None and api.base_url == f"http://127.0.0.1:{state['port']}/v1"
    if args.variant and not local:
        parser.error("--variant needs the server to run on this machine")
    results: list[dict[str, Any]] = []
    failed = False
    try:
        results.append(benchmark(api, "current settings", args, local))
        for name, options in args.variant:
            print(f"\nStarting variant {name}", flush=True)
            try:
                if start_server.main([*state["arguments"], *options]) == 0:
                    results.append(benchmark(api, name, args, local))
                    continue
            except SystemExit:  # wrong options, argparse has printed why
                pass
            failed = True
            results.append({"name": name, "error": "the server did not start"})
    except (ApiError, OSError, subprocess.CalledProcessError) as error:
        print(f"error: {error}", file=sys.stderr)
        failed = True
    finally:
        if args.variant:
            print("\nRestoring the first settings", flush=True)
            failed |= start_server.main(state["arguments"]) != 0

    if results:
        now = datetime.now(UTC)
        report = {
            "measured_at": now.isoformat(timespec="seconds"),
            "hardware": state["hardware"] if local else None,
            "results": results,
        }
        RESULTS_DIR.mkdir(exist_ok=True)
        path = RESULTS_DIR / f"{now:%Y%m%d-%H%M%S}.json"
        path.write_text(json.dumps(report, indent=2))
        print(f"\nSaved to {path}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
