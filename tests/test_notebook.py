from __future__ import annotations

import json
import os
import re
import shutil
import socket
from pathlib import Path

import pytest
from download_model import WEIGHTS_DIR
from start_server import LLAMA_DIR, PORT
from test_start_server import SMI, script

ROOT = Path(__file__).parent.parent
NOTEBOOK = json.loads((ROOT / "colab" / "inference.ipynb").read_text())
CODE = ["".join(c["source"]) for c in NOTEBOOK["cells"] if c["cell_type"] == "code"]


def test_the_notebook_is_clean_and_complete():
    text = "\n".join("".join(cell["source"]) for cell in NOTEBOOK["cells"])
    numbers = [int(n) for n in re.findall(r"^#+ (?:@title )?(\d+)", text, re.MULTILINE)]
    assert numbers == [1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 14]  # 7 also covers 8
    assert all(not c.get("outputs") for c in NOTEBOOK["cells"])
    aliases = [path.stem for path in (ROOT / "models").glob("*.toml")]
    assert not any(alias in code for alias in aliases for code in CODE[1:])


def test_it_stops_when_the_project_is_missing(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LLM_PROJECT", str(tmp_path))
    with pytest.raises(SystemExit, match=r"colab_session\.sh"):
        exec(CODE[0], {})  # noqa: S102


@pytest.mark.skipif(
    not (LLAMA_DIR / "llama-server").exists() or not (WEIGHTS_DIR / "stories260k").exists(),
    reason="needs the CPU build and the test model, see 'Conventions' in AGENTS.md",
)
def test_every_cell_runs_with_the_test_model(monkeypatch, tmp_path: Path, capsys):
    """The whole notebook with real scripts and a real server, on a machine that claims a GPU."""
    with socket.socket() as probe:
        if probe.connect_ex(("127.0.0.1", PORT)) == 0:
            pytest.skip("the server port is in use")
    project = tmp_path / "llm"
    for folder in ("scripts", "models"):
        shutil.copytree(ROOT / folder, project / folder)
    shutil.copy(ROOT / "tests" / "models" / "stories260k.toml", project / "models")
    shutil.copytree(ROOT / "build" / "llama.cpp", project / "build" / "llama.cpp", symlinks=True)
    shutil.copytree(WEIGHTS_DIR / "stories260k", project / "build" / "weights" / "stories260k")
    (project / "api_key").write_text("secret-key\n")
    script(tmp_path / "bin" / "nvidia-smi", SMI.replace("{row}", "Fake CPU, 24000, 23000, 1, 9"))
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}:{os.environ['PATH']}")
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    for name, value in {
        "PROJECT": project,
        "MODEL": "stories260k",
        "CONTEXT": "512",
        "PROFILE": "",  # empty means the default
        "LLAMA_BUILD": "cpu",
        "SMOKE_TESTS": "0",  # this model only writes nonsense stories
        "BENCHMARK": "1",
        "UNITS_PER_HOUR": "2",
    }.items():
        monkeypatch.setenv(f"LLM_{name}", str(value))

    namespace: dict = {}
    try:
        for code in CODE:
            exec(code, namespace)  # noqa: S102
    finally:
        namespace["script"]("start_server.py", "stop")
    output = capsys.readouterr().out
    assert "stories260k is ready" in output
    assert "Context: 512" in output
    assert '"context": 512' in output
    assert "Estimate:" in output
    assert "secret-key" not in output
