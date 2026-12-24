from __future__ import annotations

import os
import subprocess
from pathlib import Path

SCRIPT = Path(__file__).parent.parent / "scripts" / "install_llama_cpp.sh"


def install(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the script against a folder instead of GitHub."""
    no_pause = tmp_path / "bin" / "sleep"
    no_pause.parent.mkdir()
    no_pause.write_text("#!/bin/sh\n")
    no_pause.chmod(0o755)
    env = os.environ | {
        "LLAMA_CPP_BASE_URL": (tmp_path / "release").as_uri(),
        "PATH": f"{no_pause.parent}:{os.environ['PATH']}",
    }
    command = [str(SCRIPT), "--dir", str(tmp_path / "out"), *args]
    return subprocess.run(command, check=False, env=env, capture_output=True, text=True)


def test_a_file_with_the_wrong_hash_is_deleted_and_not_installed(tmp_path: Path):
    (tmp_path / "release").mkdir()
    name = "llama-b13368-bin-ubuntu-x64.tar.gz"
    (tmp_path / "release" / name).write_bytes(b"not the real archive")
    result = install(tmp_path, "--cpu")
    assert result.returncode == 1
    assert "SHA-256" in result.stderr
    assert not (tmp_path / "out" / name).exists()
    assert not (tmp_path / "out" / "current").exists()


def test_a_failed_download_is_reported(tmp_path: Path):
    result = install(tmp_path)
    assert result.returncode == 1
    assert "download failed" in result.stderr


def test_unknown_options_are_rejected(tmp_path: Path):
    assert install(tmp_path, "--gpu").returncode == 2
