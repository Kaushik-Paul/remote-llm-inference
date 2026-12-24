from __future__ import annotations

import json
from pathlib import Path

import benchmark
import pytest
from mock_server import KEY, mock_server


@pytest.fixture(autouse=True)
def isolated(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setenv("LLM_API_KEY", KEY)
    monkeypatch.setattr(benchmark, "RESULTS_DIR", tmp_path)
    monkeypatch.setattr(benchmark.start_server, "read_state", lambda: None)


def test_measures_and_saves(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    args = ["--prompts", "100", "40000", "--runs", "3", "--units-per-hour", "2"]
    with mock_server() as (url, seen):
        assert benchmark.main(["--base-url", url, *args]) == 0
    output = capsys.readouterr().out
    assert "40000 | does not fit in this context" in output
    assert "estimate: 90,000 output tokens per compute unit" in output  # 50 tok/s * 3600 / 2
    report = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert report["hardware"] is None  # the server is not on this machine
    assert len(report["results"][0]["sizes"][0]["runs"]) == 3
    prompts = [request["messages"][0]["content"] for request in seen]
    assert len(set(prompts)) == len(prompts)  # nothing can come from the prompt cache


def test_a_cut_stream_is_an_error(capsys: pytest.CaptureFixture[str]):
    with mock_server("cut") as (url, _):
        assert benchmark.main(["--base-url", url, "--prompts", "100"]) == 1
    assert "ended without [DONE]" in capsys.readouterr().err


@pytest.mark.parametrize("variant", ["no-separator", "MTP=--speculative"])
def test_variants_need_a_name_and_a_local_server(variant: str):
    with mock_server() as (url, _), pytest.raises(SystemExit):
        benchmark.main(["--base-url", url, "--variant", variant])
