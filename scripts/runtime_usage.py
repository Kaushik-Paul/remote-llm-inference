"""Show every Colab runtime of the account, and the memory and disk each one uses.

    COLAB_TOOL_PYTHON scripts/runtime_usage.py SESSIONS_FILE

colab_session.sh runs this with the Python of the colab tool, to use its login and runtime
list. The figures come from the request that Google's VS Code extension also uses. It only
reads: no SSH, and nothing runs on the runtime.
"""

from __future__ import annotations

import json
import sys
import urllib.request
from typing import Any

from start_server import usage

GIB = 1024**3


def fetch_resources(url: str, token: str) -> dict[str, Any]:
    request = urllib.request.Request(
        url.rstrip("/") + "/api/colab/resources", headers={"X-Colab-Runtime-Proxy-Token": token}
    )
    with urllib.request.urlopen(request, timeout=15) as response:
        # Google puts these characters before its JSON, so that web pages cannot load it.
        return json.loads(response.read().decode().removeprefix(")]}'"))


def describe(resources: dict[str, Any]) -> list[str]:
    lines = []
    for gpu in resources.get("gpus", []):
        total, used = gpu.get("memoryTotalBytes", 0), gpu.get("memoryUsedBytes", 0)
        if total:
            lines.append(f"GPU memory: {usage(total / GIB, (total - used) / GIB)}")
    memory = resources.get("memory", {})
    if memory.get("totalBytes"):
        lines.append(f"RAM: {usage(memory['totalBytes'] / GIB, memory.get('freeBytes', 0) / GIB)}")
    for disk in resources.get("disks", []):
        files = disk.get("filesystem", {})
        total, used = files.get("totalBytes", 0), files.get("usedBytes", 0)
        if total:
            lines.append(f"Disk: {usage(total / GIB, (total - used) / GIB)}")
    return lines


def main(sessions_file: str) -> int:
    try:
        from colab_cli.client import HIGH_MEM_ONLY_ACCELERATORS
        from colab_cli.common import state

        state.config_path = sessions_file
        # This also forgets a runtime of this project that Colab has ended by itself.
        sessions, runtimes = state.sync_sessions()
        ours = {session.endpoint for session in sessions.values()}
        found = []
        for runtime in runtimes:
            # The colab tool calls these "Standard", although they only exist with high RAM.
            high = runtime.accelerator in HIGH_MEM_ONLY_ACCELERATORS
            high = high or runtime.machine_shape.name == "HIGH_RAM"
            title = f"Runtime: {runtime.accelerator.value}, {'high' if high else 'standard'} RAM"
            title += f" ({runtime.endpoint})"
            if runtime.endpoint not in ours:
                title += ", not used by this project"
            found.append((title, runtime.runtime_proxy_info))
    except Exception as error:  # noqa: BLE001 - internals of the colab tool can change
        print(f"Could not read the runtimes: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    if not found:
        print("No runtime is running.")
    for title, connection in found:
        print(title)
        try:
            lines = describe(fetch_resources(connection.url, connection.token))
        except (OSError, ValueError, AttributeError, TypeError) as error:
            lines = [f"Memory and disk: the runtime did not answer ({error})"]
        print("\n".join(f"  {line}" for line in lines))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
