from __future__ import annotations

from pathlib import Path

import pytest
from model_config import ConfigError, available_models, load_model

SHA = "a" * 64
# The least a model needs: one file, no thinking, tools or speculative decoding.
MINIMAL = f"""
alias = "tiny"
name = "Tiny"
repo = "someone/tiny-GGUF"
revision = "{"b" * 40}"
min_llama_cpp_build = 1

[capabilities]
max_context = 4096

[[quantizations.Q4]]
path = "tiny.gguf"
size = 10
sha256 = "{SHA}"

[gpus.T4]
default_quantization = "Q4"
default_context = 2048

[[gpus.T4.presets]]
quantization = "Q4"
context = 2048
max_output = 512

[profiles.chat]
description = "Chat"
"""


def load(tmp_path: Path, text: str, alias: str = "tiny"):
    (tmp_path / f"{alias}.toml").write_text(text)
    return load_model(alias, tmp_path)


@pytest.mark.parametrize("alias", available_models())
def test_every_shipped_config_loads(alias: str):
    config = load_model(alias)
    for gpu in config.gpus:
        assert config.preset(gpu).quantization in config.quantizations


def test_minimal_config_leaves_optional_features_off(tmp_path: Path):
    config = load(tmp_path, MINIMAL)
    assert config.speculative is None
    assert not config.capabilities.tool_calling
    assert not config.capabilities.reasoning
    assert config.preset("T4").estimated_vram_mib is None


def test_preset_can_be_chosen_by_context(tmp_path: Path):
    extra = '[[gpus.T4.presets]]\nquantization = "Q4"\ncontext = 4096\nmax_output = 1024\n'
    config = load(tmp_path, MINIMAL + extra)
    assert config.preset("T4").context == 2048
    assert config.preset("T4", context=4096).max_output == 1024


@pytest.mark.parametrize("choice", [{"context": 4096}, {"context": 0}, {"quantization": "Q8"}])
def test_missing_preset_is_an_error_not_a_downgrade(tmp_path: Path, choice: dict):
    with pytest.raises(ConfigError, match="Available: Q4 at 2048"):
        load(tmp_path, MINIMAL).preset("T4", **choice)


def test_unknown_gpu_and_model_list_the_options(tmp_path: Path):
    with pytest.raises(ConfigError, match="Available: T4"):
        load(tmp_path, MINIMAL).preset("L4")
    with pytest.raises(ConfigError, match="Available: tiny"):
        load_model("../tiny", tmp_path)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ('name = "Tiny"', 'nmae = "Tiny"', "unknown key nmae"),
        ('name = "Tiny"', "", "missing key name"),
        ("size = 10", 'size = "10"', "size must be int, not str"),
        ("size = 10", "size = 0", "positive size"),
        (SHA, "abc", "SHA-256"),
        ("tiny.gguf", "../tiny.gguf", "relative path"),
        ('alias = "tiny"', 'alias = "other"', "must match the file name"),
        ("max_output = 512", "max_output = 2048", "max_output out of range"),
        ("max_context = 4096", "max_context = 1024", "context out of range"),
        ("default_context = 2048", "default_context = 4096", "default has no preset"),
        ('description = "Chat"', 'server_args = ["--host=0.0.0.0"]', "missing key"),
        (
            'description = "Chat"',
            'description = "Chat"\nserver_args = ["--host=0.0.0.0"]',
            "set by the start script",
        ),
        ("[capabilities]", "[capabilities", "tiny.toml"),
    ],
)
def test_mistakes_are_reported(tmp_path: Path, old: str, new: str, message: str):
    assert old in MINIMAL
    with pytest.raises(ConfigError, match=message):
        load(tmp_path, MINIMAL.replace(old, new, 1))
