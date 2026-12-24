from __future__ import annotations

import pytest
import smoke_test
from mock_server import KEY, mock_server


def smoke(url: str, monkeypatch: pytest.MonkeyPatch, *args: str) -> int:
    monkeypatch.setenv("LLM_API_KEY", KEY)
    return smoke_test.main(["--base-url", url, "--profile", "coding", *args])


def test_a_good_server_passes(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    with mock_server() as (url, _):
        assert smoke(url, monkeypatch) == 0
    output = capsys.readouterr().out
    assert "13 passed, 0 failed, 1 skipped" in output
    assert "read_file -> write_file" in output


@pytest.mark.parametrize(
    ("broken", "check"),
    [
        ("auth", "authentication"),
        ("tools", "single_tool_call"),
        ("tools", "sequential_tool_calls"),
        ("reasoning", "reasoning"),
        ("buffered", "streaming"),
        ("cut", "streaming"),
    ],
)
def test_a_broken_server_fails(broken: str, check: str, monkeypatch, capsys):
    with mock_server(broken) as (url, _):
        assert smoke(url, monkeypatch, "--only", check) == 1
    assert f"FAILED  {check}" in capsys.readouterr().out


def test_missing_capabilities_are_skipped(monkeypatch, capsys):
    with mock_server(model="qwen4-35b-heretic") as (url, _):
        monkeypatch.setenv("LLM_API_KEY", KEY)
        args = ["--base-url", url, "--profile", "chat", "--only", "reasoning"]
        assert smoke_test.main(args) == 0
    assert "skipped reasoning" in capsys.readouterr().out


def test_an_unreachable_server_is_one_clear_error(monkeypatch, capsys):
    assert smoke(f"http://127.0.0.1:{1}/v1", monkeypatch) == 1
    assert "cannot use http://127.0.0.1:1/v1" in capsys.readouterr().err
