from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import make_client_configs
import pytest
from make_client_configs import crush, opencode
from mock_server import KEY, mock_server
from model_config import load_model

ROOT = Path(__file__).parent.parent
URL = "http://127.0.0.1:8080/v1"


def test_the_committed_examples_are_up_to_date(tmp_path: Path):
    alias = "qwen4-35b-heretic"
    assert make_client_configs.main([alias, "--output", str(tmp_path)]) == 0
    for path in tmp_path.iterdir():
        assert path.read_text() == (ROOT / "clients" / path.name).read_text()


def test_limits_follow_the_chosen_context(tmp_path: Path):
    args = ["qwen4-35b-heretic", "--context", "65536", "--output", str(tmp_path)]
    assert make_client_configs.main(args) == 0
    config = json.loads((tmp_path / "opencode.example.json").read_text())
    model = config["provider"]["colab"]["models"]["qwen4-35b-heretic"]
    assert model["limit"] == {"context": 65536, "output": 16384}


def test_only_known_thinking_levels_are_offered():
    config = load_model("qwen4-35b-heretic")
    model = opencode(config, config.preset("L4"), "coding", URL)
    variants = model["provider"]["colab"]["models"][config.alias]["variants"]
    assert variants["medium"] == {"disabled": True}
    assert variants["off"] == {"reasoningEffort": "off"}


def test_a_model_without_tools_or_thinking():
    config = load_model("stories260k", ROOT / "tests" / "models")
    preset = config.preset("CPU")
    model = opencode(config, preset, "coding", URL)["provider"]["colab"]["models"][config.alias]
    assert (model["tool_call"], model["reasoning"]) == (False, False)
    assert "variants" not in model
    entry = crush(config, preset, "coding", URL)["providers"]["colab"]["models"][0]
    assert entry["reasoning"] == {"thinking": "never"}


def test_no_key_ends_up_in_a_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_API_KEY", "secret-key")
    assert make_client_configs.main(["qwen4-35b-heretic", "--output", str(tmp_path)]) == 0
    for path in tmp_path.iterdir():
        assert "secret-key" not in path.read_text()
        assert "LLM_API_KEY" in path.read_text() or "{file:" in path.read_text()


def test_curl_examples():
    with mock_server() as (url, _):
        env = os.environ | {"LLM_BASE_URL": url, "LLM_API_KEY": KEY}
        script = ROOT / "clients" / "curl_examples.sh"
        result = subprocess.run([script], env=env, capture_output=True, text=True, check=True)
    assert "Paris" in result.stdout
    assert "[DONE]" in result.stdout
