"""Load and check a model config from models/<alias>.toml.

Uses only the standard library, so it runs on a fresh Colab VM.
Run it directly to check a config: python3 scripts/model_config.py [alias]
"""

from __future__ import annotations

import os
import re
import sys
import tomllib
from dataclasses import MISSING, dataclass, field, fields
from pathlib import Path, PurePosixPath
from typing import Any, get_args, get_origin, get_type_hints

# LLM_MODELS_DIR lets the tests use their own configs.
MODELS_DIR = Path(
    os.environ.get("LLM_MODELS_DIR") or Path(__file__).resolve().parent.parent / "models"
)

# The server start script sets these, so a config must not.
RESERVED_ARGS = {
    "-m", "--model", "-c", "--ctx-size", "-a", "--alias", "-np", "--parallel",
    "--host", "--port", "--api-key", "--api-key-file", "--chat-template-kwargs", "--fit", "-fit",
}  # fmt: skip


class ConfigError(ValueError):
    """The config is missing, malformed or does not offer what was asked for."""


@dataclass(frozen=True)
class ModelFile:
    path: str  # inside the Hugging Face repo
    size: int
    sha256: str


@dataclass(frozen=True)
class Preset:
    """One quantization and context length that is meant to work on a GPU."""

    quantization: str
    context: int
    max_output: int
    estimated_vram_mib: int | None = None
    experimental: bool = False
    server_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Gpu:
    default_quantization: str
    default_context: int
    presets: list[Preset]


@dataclass(frozen=True)
class Profile:
    description: str
    reasoning: bool = False  # the model thinks before it answers
    sampling: dict[str, float] = field(default_factory=dict)
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    server_args: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Speculative:
    server_args: list[str]


@dataclass(frozen=True)
class Capabilities:
    max_context: int
    tool_calling: bool = False
    reasoning: bool = False
    reasoning_efforts: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class ModelConfig:
    alias: str
    name: str
    repo: str
    revision: str
    min_llama_cpp_build: int
    capabilities: Capabilities
    quantizations: dict[str, list[ModelFile]]  # the first file is the one to load
    gpus: dict[str, Gpu]
    profiles: dict[str, Profile]
    speculative: Speculative | None = None
    server_args: list[str] = field(default_factory=list)

    def preset(
        self, gpu: str, *, quantization: str | None = None, context: int | None = None
    ) -> Preset:
        """Return the exact preset asked for. Never falls back to a smaller one."""
        if gpu not in self.gpus:
            raise ConfigError(
                f"{self.alias} has no settings for GPU {gpu!r}. Available: {', '.join(self.gpus)}"
            )
        settings = self.gpus[gpu]
        quantization = quantization or settings.default_quantization
        context = settings.default_context if context is None else context
        for preset in settings.presets:
            if (preset.quantization, preset.context) == (quantization, context):
                return preset
        options = ", ".join(f"{p.quantization} at {p.context}" for p in settings.presets)
        raise ConfigError(
            f"{self.alias} has no {gpu} preset for {quantization} at {context}. "
            f"Available: {options}"
        )


def available_models(models_dir: Path = MODELS_DIR) -> list[str]:
    return sorted(path.stem for path in models_dir.glob("*.toml"))


def load_model(alias: str, models_dir: Path = MODELS_DIR) -> ModelConfig:
    if alias not in available_models(models_dir):
        options = ", ".join(available_models(models_dir)) or "none"
        raise ConfigError(f"no model config named {alias!r}. Available: {options}")
    path = models_dir / f"{alias}.toml"
    try:
        config = _convert(ModelConfig, tomllib.loads(path.read_text(encoding="utf-8")), "")
        _check(config, alias)
    except (tomllib.TOMLDecodeError, ConfigError) as error:
        raise ConfigError(f"{path.name}: {error}") from error
    return config


def _convert(kind: Any, value: Any, where: str) -> Any:
    """Turn parsed TOML into `kind`, rejecting unknown keys and wrong types."""
    if kind is Any:
        return value
    if hasattr(kind, "__dataclass_fields__"):
        if not isinstance(value, dict):
            raise ConfigError(f"{where} must be a table")
        prefix = f"{where}." if where else ""
        known = {f.name: f for f in fields(kind)}
        for key in value:
            if key not in known:
                raise ConfigError(f"unknown key {prefix}{key}")
        for key, f in known.items():
            if key not in value and f.default is MISSING and f.default_factory is MISSING:
                raise ConfigError(f"missing key {prefix}{key}")
        hints = get_type_hints(kind)
        return kind(**{k: _convert(hints[k], v, f"{prefix}{k}") for k, v in value.items()})
    if get_origin(kind) is list:
        if not isinstance(value, list):
            raise ConfigError(f"{where} must be a list")
        return [_convert(get_args(kind)[0], v, f"{where}[{i}]") for i, v in enumerate(value)]
    if get_origin(kind) is dict:
        if not isinstance(value, dict):
            raise ConfigError(f"{where} must be a table")
        return {k: _convert(get_args(kind)[1], v, f"{where}.{k}") for k, v in value.items()}
    if type(None) in get_args(kind):  # optional: TOML has no null, so a value is set
        return _convert(get_args(kind)[0], value, where)
    if kind is float and type(value) is int:
        return value  # keep whole numbers as written, so top_k stays 20 and not 20.0
    if type(value) is not kind:
        raise ConfigError(f"{where} must be {kind.__name__}, not {type(value).__name__}")
    return value


def _check(config: ModelConfig, alias: str) -> None:
    def require(ok: bool, message: str) -> None:
        if not ok:
            raise ConfigError(message)

    require(config.alias == alias, f"alias {config.alias!r} must match the file name")
    require(bool(re.fullmatch(r"[0-9a-f]{40}", config.revision)), "revision must be a full commit")
    for table in ("quantizations", "gpus", "profiles"):
        require(bool(getattr(config, table)), f"{table} must not be empty")

    for name, files in config.quantizations.items():
        where = f"quantizations.{name}"
        require(bool(files), f"{where} must list at least one file")
        paths = [f.path for f in files]
        require(len(set(paths)) == len(paths), f"{where} lists a file twice")
        for f in files:
            pure = PurePosixPath(f.path)
            safe = not pure.is_absolute() and ".." not in pure.parts and pure.suffix == ".gguf"
            require(safe, f"{where}: {f.path!r} must be a relative path to a .gguf file")
            require(f.size > 0, f"{where}: {f.path} needs a positive size")
            sha_ok = re.fullmatch(r"[0-9a-f]{64}", f.sha256)
            require(bool(sha_ok), f"{where}: {f.path} needs a SHA-256 value")

    for gpu, settings in config.gpus.items():
        where = f"gpus.{gpu}"
        seen = set()
        for p in settings.presets:
            label = f"{where} preset {p.quantization} at {p.context}"
            require(p.quantization in config.quantizations, f"{label}: unknown quantization")
            require(
                0 < p.context <= config.capabilities.max_context, f"{label}: context out of range"
            )
            require(0 < p.max_output < p.context, f"{label}: max_output out of range")
            require((p.quantization, p.context) not in seen, f"{label}: listed twice")
            seen.add((p.quantization, p.context))
        default = (settings.default_quantization, settings.default_context)
        require(default in seen, f"{where}: the default has no preset")

    for name, profile in config.profiles.items():
        known = config.capabilities.reasoning or not profile.reasoning
        require(known, f"profiles.{name}: the model has no reasoning capability")

    arg_lists = [config.server_args]
    arg_lists += [p.server_args for g in config.gpus.values() for p in g.presets]
    arg_lists += [p.server_args for p in config.profiles.values()]
    arg_lists += [config.speculative.server_args] if config.speculative else []
    for args in arg_lists:
        check_server_args(args)


def check_server_args(args: list[str]) -> None:
    for arg in args:
        if arg.split("=")[0] in RESERVED_ARGS:
            raise ConfigError(f"server_args: {arg} is set by the start script")


def _summary(config: ModelConfig) -> str:
    lines = [f"{config.alias}: {config.name}", "  quantizations:"]
    for name, files in config.quantizations.items():
        size = sum(f.size for f in files) / 1e9
        lines.append(f"    {name}: {len(files)} file(s), {size:.2f} GB")
    for gpu, settings in config.gpus.items():
        lines.append(f"  {gpu}:")
        for p in settings.presets:
            vram = f"~{p.estimated_vram_mib} MiB VRAM (estimated)" if p.estimated_vram_mib else ""
            default = (settings.default_quantization, settings.default_context)
            notes = [
                vram or "VRAM not estimated",
                "default" if (p.quantization, p.context) == default else "",
                "experimental" if p.experimental else "",
            ]
            lines.append(f"    {p.quantization} at {p.context}: " + ", ".join(filter(None, notes)))
    lines.append(f"  profiles: {', '.join(config.profiles)}")
    lines.append(f"  speculative decoding: {'available' if config.speculative else 'no'}")
    return "\n".join(lines)


def main() -> int:
    try:
        for alias in sys.argv[1:] or available_models():
            print(_summary(load_model(alias)))
    except ConfigError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
