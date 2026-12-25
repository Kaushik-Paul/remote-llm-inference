"""A small client for the OpenAI-compatible API, shared by the smoke tests and the benchmark."""

from __future__ import annotations

import argparse
import json
import os
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import start_server

KEY_FILE = Path(__file__).resolve().parent.parent / "api_key"


class ApiError(RuntimeError):
    def __init__(self, status: int, body: str):
        super().__init__(f"HTTP {status}: {body[:500]}")
        self.status, self.body = status, body


class Api:
    def __init__(self, base_url: str, key: str | None, timeout: float = 900):
        self.base_url = base_url.rstrip("/")  # ends in /v1
        self.root = self.base_url.removesuffix("/v1")
        self.key, self.timeout = key, timeout

    def open(self, url: str, body: Any = None):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        data = None if body is None else json.dumps(body).encode()
        request = urllib.request.Request(url, data, headers)
        try:
            return urllib.request.urlopen(request, timeout=self.timeout)
        except urllib.error.HTTPError as error:
            raise ApiError(error.code, error.read().decode(errors="replace")) from error

    def get(self, url: str) -> Any:
        with self.open(url) as response:
            return json.load(response)

    def model(self) -> str:
        return self.get(f"{self.base_url}/models")["data"][0]["id"]

    def context(self) -> int:
        return self.get(f"{self.root}/props")["default_generation_settings"]["n_ctx"]

    def chat(self, messages: list[dict], **options: Any) -> dict:
        body = {"messages": messages, **options}
        with self.open(f"{self.base_url}/chat/completions", body) as response:
            return json.load(response)

    def stream(self, messages: list[dict], **options: Any) -> Iterator[tuple[float, dict]]:
        """Yield each chunk with the time it arrived. Fails if the stream ends early."""
        options.setdefault("stream_options", {"include_usage": True})
        body = {"messages": messages, "stream": True, **options}
        with self.open(f"{self.base_url}/chat/completions", body) as response:
            for line in response:
                if not line.startswith(b"data: "):
                    continue
                data = line.removeprefix(b"data: ").strip()
                if data == b"[DONE]":
                    return
                chunk = json.loads(data)
                if "error" in chunk:
                    raise ApiError(200, json.dumps(chunk["error"]))
                yield time.monotonic(), chunk
        raise ApiError(200, "the stream ended without [DONE]")


def add_connection_options(parser: argparse.ArgumentParser) -> None:
    """By default, use the server on this machine, or the SSH tunnel if there is none."""
    state = start_server.read_state()
    port = state["port"] if state else 8080
    default = os.environ.get("LLM_BASE_URL") or f"http://127.0.0.1:{port}/v1"
    parser.add_argument("--base-url", default=default)


def connect(args: argparse.Namespace) -> Api:
    """The key comes from LLM_API_KEY, or from the key file on the GPU machine."""
    key = os.environ.get("LLM_API_KEY")
    if not key and KEY_FILE.is_file():
        key = KEY_FILE.read_text().strip()
    return Api(args.base_url, key)
