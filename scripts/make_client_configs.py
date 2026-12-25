"""Write OpenCode and Crush configs for a model.

    python3 scripts/make_client_configs.py ALIAS [--context N] [--profile NAME]

The files go to build/clients. Nothing outside this project is changed; merge the
"colab" entry into your own config by hand. OpenCode reads the API key from a file, Crush from LLM_API_KEY.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from model_config import ConfigError, ModelConfig, Preset, load_model

PROVIDER = "colab"
PROVIDER_NAME = "Google Colab"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "build" / "clients"
MINUTE = 60_000  # milliseconds


def reasoning_efforts(config: ModelConfig, profile: str) -> list[str]:
    """The levels a client can ask for. A profile without reasoning has it switched off."""
    if not config.profiles[profile].reasoning:
        return []
    return config.capabilities.reasoning_efforts


def opencode(config: ModelConfig, preset: Preset, profile: str, base_url: str) -> dict[str, Any]:
    efforts = reasoning_efforts(config, profile)
    model: dict[str, Any] = {
        "name": config.name,
        "tool_call": config.capabilities.tool_calling,
        "reasoning": config.profiles[profile].reasoning,
        "temperature": False,  # the server already uses the recommended sampling
        "limit": {"context": preset.context, "output": preset.max_output},
    }
    if config.profiles[profile].reasoning:
        model["interleaved"] = {"field": "reasoning_content"}
    if efforts:
        variants: dict[str, Any] = {level: {"reasoningEffort": level} for level in efforts}
        # OpenCode adds these by itself. Switch off the ones the model does not know.
        for level in ("low", "medium", "high"):
            variants.setdefault(level, {"disabled": True})
        model["variants"] = variants
    options = {
        "baseURL": base_url,
        # Not {env:...}: OpenCode's background service does not see variables set later.
        "apiKey": "{file:~/.config/opencode/keys/colab}",
        # A long prompt can take a while before the first token arrives.
        "timeout": 60 * MINUTE,
        "headerTimeout": 15 * MINUTE,
        "chunkTimeout": 15 * MINUTE,
    }
    provider = {
        "npm": "@ai-sdk/openai-compatible",
        "name": PROVIDER_NAME,
        "options": options,
        "models": {config.alias: model},
    }
    return {"$schema": "https://opencode.ai/config.json", "provider": {PROVIDER: provider}}


def crush(config: ModelConfig, preset: Preset, profile: str, base_url: str) -> dict[str, Any]:
    efforts = [level for level in reasoning_efforts(config, profile) if level != "off"]
    if not config.profiles[profile].reasoning:
        reasoning: dict[str, Any] = {"thinking": "never"}
    elif efforts:
        levels = [{"value": level, "display": level.capitalize()} for level in efforts]
        default = "high" if "high" in efforts else efforts[-1]
        reasoning = {
            "thinking": "toggleable",
            "effort_levels": levels,
            "default_effort_level": default,
        }
    else:
        reasoning = {"thinking": "always"}
    model = {
        "id": config.alias,
        "name": config.name,
        "context_window": preset.context,
        "default_max_tokens": preset.max_output,
        "pricing": {"input": 0, "output": 0},
        "capabilities": {"vision": False, "audio": False},
        "reasoning": reasoning,
    }
    provider = {
        "name": PROVIDER_NAME,
        "type": "llamacpp",
        "base_url": base_url,
        "api_key": "$LLM_API_KEY",
        "discover_models": False,
        "models": [model],
    }
    return {"$schema": "https://charm.land/crush.json", "providers": {PROVIDER: provider}}


def opencode_problems(generated: dict[str, Any], folder: Path, key: str | None) -> list[str]:
    """Compare the user's OpenCode config with the generated one. Only reads."""
    path = folder / "opencode.json"
    try:
        config = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        return [f"cannot read {path}: {error}"]
    problems = []
    mine = generated["provider"][PROVIDER]
    theirs = config.get("provider", {}).get(PROVIDER)
    if theirs != mine:
        what = "is missing from" if theirs is None else "is different in"
        problems.append(f'the "{PROVIDER}" entry {what} {path}')
    if PROVIDER not in config.get("enabled_providers", [PROVIDER]):
        problems.append(f'"{PROVIDER}" is not in the "enabled_providers" list of {path}')
    key_file = folder / "keys" / PROVIDER
    if not key_file.is_file() or (key and key_file.read_text().strip() != key):
        problems.append(f"{key_file} does not have the API key from .env")
    return problems


def write_configs(
    config: ModelConfig, preset: Preset, profile: str, base_url: str, output: Path
) -> list[Path]:
    if profile not in config.profiles:
        options = ", ".join(config.profiles)
        raise ConfigError(f"{config.alias} has no profile {profile!r}. Available: {options}")
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, make in (("opencode", opencode), ("crush", crush)):
        path = output / f"{name}.example.json"
        path.write_text(json.dumps(make(config, preset, profile, base_url), indent=2) + "\n")
        paths.append(path)
    return paths


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Write OpenCode and Crush configs.")
    parser.add_argument("alias")
    parser.add_argument("--gpu", help="default: the first GPU type in the model config")
    parser.add_argument("--quantization")
    parser.add_argument("--context", type=int, help="must be the context the server runs with")
    parser.add_argument("--profile", default="coding")
    parser.add_argument("--port", type=int, default=8080, help="local port of the SSH tunnel")
    parser.add_argument("--output", type=Path, default=OUTPUT_DIR)
    parser.add_argument(
        "--check-opencode", action="store_true", help="only explain what OpenCode still needs"
    )
    args = parser.parse_args(argv)
    try:
        config = load_model(args.alias)
        gpu = args.gpu or next(iter(config.gpus))
        preset = config.preset(gpu, quantization=args.quantization, context=args.context)
        base_url = f"http://127.0.0.1:{args.port}/v1"
        paths = write_configs(config, preset, args.profile, base_url, args.output)
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    if args.check_opencode:
        generated = json.loads(paths[0].read_text())
        folder = Path.home() / ".config" / "opencode"
        problems = opencode_problems(generated, folder, os.environ.get("LLM_API_KEY"))
        if not problems:
            print(f"OpenCode is set up. Run opencode and choose {config.name} with /models.")
            return 0
        print("OpenCode does not match this model yet:")
        for problem in problems:
            print(f"  - {problem}")
    for path in paths:
        print(f"Wrote {path}")
    print(f"""
OpenCode: copy the "{PROVIDER}" entry into "provider" in ~/.config/opencode/opencode.json.
  If that file has an "enabled_providers" list, add "{PROVIDER}" to it as well.
  Save the API key in ~/.config/opencode/keys/{PROVIDER} (see the README).
  Then: opencode run --model {PROVIDER}/{config.alias} "Say hello"
Crush: copy the "{PROVIDER}" entry into "providers" in ~/.config/crush/crush.json.
  It reads the API key from the environment variable LLM_API_KEY.""")
    return 0


if __name__ == "__main__":
    sys.exit(main())
