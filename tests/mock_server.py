"""A stand-in for llama-server that answers the smoke tests like a good model would.

`broken` names one thing to do wrong, to prove that the smoke tests notice it.
"""

from __future__ import annotations

import http.server
import json
import re
import threading
import time
from contextlib import contextmanager
from typing import Any

KEY = "mock-key"


def call(name: str, number: int, **arguments: str) -> dict:
    function = {"name": name, "arguments": json.dumps(arguments)}
    return {"id": f"call_{number}", "type": "function", "function": function}


def answer(body: dict, broken: str) -> dict:
    """Return the assistant message."""
    messages = body["messages"]
    last = messages[-1]["content"] or ""
    names = [t["function"]["name"] for t in body.get("tools", [])]
    results = [m["content"] for m in messages if m["role"] == "tool"]
    message: dict[str, Any] = {"role": "assistant", "content": "OK"}
    if broken != "reasoning":
        message["reasoning_content"] = "Let me think."

    if broken == "tools" and names:
        message["content"] = '<tool_call>{"name": "get_weather"}</tool_call>'
    elif "get_weather" in names:
        if results:
            message["content"] = f"It is {results[0]}."
        else:
            message["tool_calls"] = [call("get_weather", 1, city="Paris")]
    elif "read_file" in names:
        if len(results) == 0:
            message["tool_calls"] = [call("read_file", 1, path="in.txt")]
        elif len(results) == 1:
            text = results[0].upper()
            message["tool_calls"] = [call("write_file", 2, path="out.txt", content=text)]
        else:
            message["content"] = "DONE"
    elif body.get("response_format"):
        message["content"] = '{"name": "Maria", "age": 34}'
    elif "capital of France" in last:
        message["content"] = "Paris"
    elif "Count from" in last:
        message["content"] = " ".join(map(str, range(1, 41)))
    elif "dog called?" in last:
        message["content"] = re.search(r"called (\w+)\.", messages[0]["content"])[1]
    elif messages[0]["role"] == "system":
        message["content"] = "4 PINEAPPLE"
    elif "is_prime" in last:
        message["content"] = "```python\ndef is_prime(n):\n    return n > 1\n```"
    elif "marbles" in last:
        message["content"] = "79"
    elif "vault code" in last:
        message["content"] = re.search(r"code is (\d+)", last)[1]
    if message.get("tool_calls"):
        message["content"] = None
    return message


class Handler(http.server.BaseHTTPRequestHandler):
    model = "qwen4-35b-heretic"
    broken = ""
    seen: list[dict]

    def log_message(self, *args):
        pass

    def send(self, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def allowed(self) -> bool:
        if self.broken == "auth" or self.headers.get("Authorization") == f"Bearer {KEY}":
            return True
        self.send(401, {"error": {"message": "Invalid API Key", "code": 401}})
        return False

    def do_GET(self):
        if self.path == "/health":
            self.send(200, {"status": "ok"})
        elif self.allowed():
            settings = {"default_generation_settings": {"n_ctx": 32768}}
            self.send(200, settings if self.path == "/props" else {"data": [{"id": self.model}]})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not self.allowed():
            return
        if self.path == "/tokenize":
            self.send(200, {"tokens": body["content"].split()})
            return
        if not isinstance(body.get("messages"), list):
            self.send(400, {"error": {"message": "'messages' must be an array", "code": 400}})
            return
        self.seen.append(body)
        message = answer(body, self.broken)
        finish = "tool_calls" if message.get("tool_calls") else "stop"
        usage = {"prompt_tokens": len(json.dumps(body["messages"])) // 4, "completion_tokens": 40}
        timings = {"prompt_n": 100, "prompt_per_second": 1000.0, "predicted_n": 40,
                   "predicted_per_second": 50.0}  # fmt: skip
        if not body.get("stream"):
            choice = {"index": 0, "finish_reason": finish, "message": message}
            self.send(200, {"choices": [choice], "usage": usage, "timings": timings})
            return
        self.stream(message, finish, usage, timings)

    def stream(self, message: dict, finish: str, usage: dict, timings: dict) -> None:
        deltas: list[dict] = [{"role": "assistant", "content": None}]
        if text := message.get("reasoning_content"):
            deltas += [{"reasoning_content": word} for word in re.findall(r"\S+\s*", text)]
        for index, item in enumerate(message.get("tool_calls") or []):
            start = {"name": item["function"]["name"], "arguments": ""}
            deltas.append({"tool_calls": [{**item, "index": index, "function": start}]})
            for piece in re.findall(r".{1,5}", item["function"]["arguments"]):
                deltas.append({"tool_calls": [{"index": index, "function": {"arguments": piece}}]})
        deltas += [{"content": word} for word in re.findall(r"\S+\s*", message["content"] or "")]
        chunks = [{"choices": [{"index": 0, "finish_reason": None, "delta": d}]} for d in deltas]
        chunks.append({"choices": [{"index": 0, "finish_reason": finish, "delta": {}}]})
        chunks.append({"choices": [], "usage": usage, "timings": timings})
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        lines = [f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks]
        if self.broken == "buffered":
            self.wfile.write(b"".join(lines))
        else:
            for line in lines:
                self.wfile.write(line)
                self.wfile.flush()
                time.sleep(0.002)
        if self.broken != "cut":
            self.wfile.write(b"data: [DONE]\n\n")


@contextmanager
def mock_server(broken: str = "", model: str = Handler.model):
    """Yield the base URL and the list of requests received."""
    seen: list[dict] = []
    handler = type("Mock", (Handler,), {"broken": broken, "model": model, "seen": seen})
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/v1", seen
    finally:
        server.shutdown()
        server.server_close()
