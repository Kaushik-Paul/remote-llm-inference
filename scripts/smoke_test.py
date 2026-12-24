"""Check a running server: API, streaming, tools, reasoning, JSON and long context.

    python3 scripts/smoke_test.py [--only NAME ...] [--profile NAME] [--restart]

Works on the GPU machine and through the SSH tunnel. Checks for something the model config
does not list are skipped and reported as skipped. Generated code is parsed, never run.
"""

from __future__ import annotations

import argparse
import ast
import json
import re
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import start_server
from api_client import Api, ApiError, add_connection_options, connect
from model_config import ConfigError, ModelConfig, load_model


class Skip(Exception):
    pass


@dataclass
class Context:
    api: Api
    config: ModelConfig
    profile: str
    context: int
    restart: bool

    @property
    def limit(self) -> int:
        """Enough tokens to think and answer, without letting a loop run for minutes."""
        return min(4096, self.context // 4)

    def ask(self, *messages: dict, **options: Any) -> dict:
        """Return the first choice of a normal answer."""
        reply = self.api.chat(list(messages), **{"max_tokens": self.limit, **options})
        return reply["choices"][0]

    def needs(self, capability: str) -> None:
        if not getattr(self.config.capabilities, capability):
            raise Skip(f"the model config does not list {capability}")


def user(text: str) -> dict:
    return {"role": "user", "content": text}


def tool(name: str, description: str, **parameters: str) -> dict:
    properties = {key: {"type": "string", "description": text} for key, text in parameters.items()}
    schema = {"type": "object", "properties": properties, "required": list(parameters)}
    function = {"name": name, "description": description, "parameters": schema}
    return {"type": "function", "function": function}


def expect(ok: Any, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def collect(chunks) -> tuple[dict, str | None, list[float]]:
    """Join the pieces of a streamed answer into one message."""
    message: dict[str, Any] = {"role": "assistant", "content": ""}
    calls: dict[int, dict] = {}
    finish, times = None, []
    for arrived, chunk in chunks:
        for choice in chunk["choices"]:
            finish = choice["finish_reason"] or finish
            delta = choice["delta"]
            if text := delta.get("content"):
                message["content"] += text
            if text := delta.get("reasoning_content"):
                message["reasoning_content"] = message.get("reasoning_content", "") + text
            for part in delta.get("tool_calls") or []:
                call = calls.setdefault(
                    part["index"],
                    {"id": "", "type": "function", "function": {"name": "", "arguments": ""}},
                )
                call["id"] += part.get("id") or ""
                call["function"]["name"] += part["function"].get("name") or ""
                call["function"]["arguments"] += part["function"].get("arguments") or ""
            times.append(arrived)
    if calls:
        message["tool_calls"] = [calls[i] for i in sorted(calls)]
    return message, finish, times


def check_call(call: dict, name: str) -> dict:
    expect(call["id"], "the tool call has no ID")
    expect(call["function"]["name"] == name, f"called {call['function']['name']}, not {name}")
    return json.loads(call["function"]["arguments"])


def health(c: Context) -> str:
    api = Api(c.api.base_url, None)
    expect(api.get(f"{api.root}/health")["status"] == "ok", "not healthy")
    return ""


def authentication(c: Context) -> str:
    for key in (None, "wrong-key"):
        try:
            Api(c.api.base_url, key).chat([user("Hi")], max_tokens=1)
        except ApiError as error:
            expect(error.status == 401, f"expected 401, got {error}")
        else:
            raise AssertionError(f"the server answered a request with key {key!r}")
    return ""


def basic(c: Context) -> str:
    choice = c.ask(user("What is the capital of France? Answer with one word."))
    expect(choice["finish_reason"] == "stop", f"finish_reason is {choice['finish_reason']}")
    expect("paris" in choice["message"]["content"].lower(), choice["message"]["content"])
    return ""


def streaming(c: Context) -> str:
    chunks = c.api.stream([user("Count from 1 to 40, separated by spaces.")], max_tokens=c.limit)
    message, finish, times = collect(chunks)
    expect(finish in ("stop", "length"), f"finish_reason is {finish}")
    expect(len(times) >= 10, f"only {len(times)} chunks")
    # If something buffers the stream, all chunks arrive together at the end.
    distinct = len({round(t, 3) for t in times})
    expect(distinct >= 5, "all chunks arrived at the same time, so the stream is buffered")
    if finish == "stop":
        expect("40" in message["content"], message["content"][-200:])
    return f"{len(times)} chunks in {times[-1] - times[0]:.1f} s"


def multi_turn(c: Context) -> str:
    first = user("My dog is called Biscuit. Just say OK.")
    answer = {"role": "assistant", "content": "OK."}
    choice = c.ask(first, answer, user("What is my dog called?"))
    expect("biscuit" in choice["message"]["content"].lower(), choice["message"]["content"])
    return ""


def system_prompt(c: Context) -> str:
    system = {"role": "system", "content": "End every answer with the word PINEAPPLE."}
    content = c.ask(system, user("What is 2 + 2?"))["message"]["content"]
    expect("PINEAPPLE" in content, content)
    return ""


def python_code(c: Context) -> str:
    content = c.ask(
        user("Write a Python function is_prime(n). Reply with one Python code block only.")
    )["message"]["content"]
    block = re.search(r"```(?:python)?\n(.*?)```", content, re.DOTALL)
    names = [n.name for n in ast.walk(ast.parse(block[1] if block else content))
             if isinstance(n, ast.FunctionDef)]  # fmt: skip
    expect("is_prime" in names, content)
    return "parsed, not run"


def json_output(c: Context) -> str:
    schema = {
        "type": "object",
        "properties": {"name": {"type": "string"}, "age": {"type": "integer"}},
        "required": ["name", "age"],
        "additionalProperties": False,
    }
    response_format = {"type": "json_schema", "json_schema": {"name": "person", "schema": schema}}
    content = c.ask(
        user("Extract the person as JSON: Maria is 34 years old."), response_format=response_format
    )["message"]["content"]
    expect(json.loads(content) == {"name": "Maria", "age": 34}, content)
    return ""


WEATHER = tool("get_weather", "Get the current weather in a city", city="City name")


def single_tool_call(c: Context) -> str:
    c.needs("tool_calling")
    question = user("What is the weather in Paris right now? Use the tool.")
    choice = c.ask(question, tools=[WEATHER])
    calls = choice["message"].get("tool_calls") or []
    expect(len(calls) == 1, f"{len(calls)} tool calls: {choice['message']}")
    expect(choice["finish_reason"] == "tool_calls", f"finish_reason {choice['finish_reason']}")
    arguments = check_call(calls[0], "get_weather")
    expect("paris" in arguments["city"].lower(), str(arguments))
    result = {"role": "tool", "tool_call_id": calls[0]["id"], "content": "17 degrees, light rain"}
    final = c.ask(question, choice["message"], result, tools=[WEATHER])["message"]
    expect("17" in (final["content"] or ""), f"the tool result was not used: {final}")
    return ""


def sequential_tool_calls(c: Context) -> str:
    """The way coding agents work: streamed calls, where each one needs the last result."""
    c.needs("tool_calling")
    tools = [
        tool("read_file", "Read a text file", path="File path"),
        tool("write_file", "Write a text file", path="File path", content="New content"),
    ]
    files = {"in.txt": "hello from colab"}
    messages = [user("Read in.txt, then write its text in upper case to out.txt. Then say DONE.")]
    order = []
    for _ in range(6):
        chunks = c.api.stream(messages, tools=tools, max_tokens=c.limit)
        message, finish, _ = collect(chunks)
        messages.append(message)
        if not message.get("tool_calls"):
            break
        expect(finish == "tool_calls", f"finish_reason {finish}")
        for call in message["tool_calls"]:
            name = call["function"]["name"]
            arguments = check_call(call, name)
            order.append(name)
            if name == "read_file":
                result = files.get(arguments["path"].removeprefix("./"), "error: no such file")
            else:
                files[arguments["path"].removeprefix("./")] = arguments["content"]
                result = "ok"
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": result})
    expect(files.get("out.txt", "").strip() == "HELLO FROM COLAB", f"{order}, {files}")
    return " -> ".join(order)


def reasoning(c: Context) -> str:
    if not c.config.profiles[c.profile].reasoning:
        raise Skip(f"the {c.profile} profile does not use reasoning")
    question = "Tom has 3 boxes with 4 bags of 7 marbles each, and loses 5. How many are left?"
    message = c.ask(user(question))["message"]
    expect(message.get("reasoning_content"), "there is no reasoning_content")
    expect("79" in message["content"], message["content"])
    expect("<think>" not in message["content"], "the thinking leaked into the answer")
    return ""


def long_context(c: Context) -> str:
    lines = [f"Entry {i}: the shelf holds ordinary books." for i in range(c.context // 30)]
    lines.insert(len(lines) // 2, "Entry X: the vault code is 7319.")
    prompt = "\n".join(lines) + "\n\nWhat is the vault code? Answer with the number."
    reply = c.api.chat([user(prompt)], max_tokens=c.limit)
    used = reply["usage"]["prompt_tokens"]
    content = reply["choices"][0]["message"]["content"]
    expect("7319" in content, f"{used} prompt tokens, answer: {content}")
    return f"{used} of {c.context} tokens"


def invalid_requests(c: Context) -> str:
    for body in ({"messages": "not a list"}, {}):
        try:
            c.api.open(f"{c.api.base_url}/chat/completions", body).close()
        except ApiError as error:
            expect(400 <= error.status < 500, str(error))
            expect("error" in json.loads(error.body), error.body)
        else:
            raise AssertionError(f"the server accepted {body}")
    return ""


def restart(c: Context) -> str:
    if not c.restart:
        raise Skip("only with --restart, on the GPU machine")
    expect(start_server.main(["restart"]) == 0, "the server did not restart")
    basic(c)
    return ""


CHECKS: list[Callable[[Context], str]] = [
    health, authentication, basic, streaming, multi_turn, system_prompt, python_code, json_output,
    single_tool_call, sequential_tool_calls, reasoning, long_context, invalid_requests, restart,
]  # fmt: skip


def run(context: Context, only: list[str] | None = None) -> dict[str, str]:
    results = {}
    for check in CHECKS:
        name = check.__name__
        if only and name not in only:
            continue
        started = time.monotonic()
        try:
            note, result = check(context), "passed"
        except Skip as reason:
            note, result = str(reason), "skipped"
        except AssertionError as error:
            note, result = str(error), "FAILED"
        except Exception:  # noqa: BLE001 - one broken check must not hide the others
            note, result = traceback.format_exc(limit=-2), "FAILED"
        seconds = time.monotonic() - started
        results[name] = result
        print(f"{result:8}{name} ({seconds:.1f} s){': ' + note if note else ''}", flush=True)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check a running server.")
    add_connection_options(parser)
    parser.add_argument(
        "--profile", help="the profile the server runs, default: detected or coding"
    )
    parser.add_argument("--restart", action="store_true", help="also restart the server")
    parser.add_argument("--only", nargs="+", choices=[check.__name__ for check in CHECKS])
    args = parser.parse_args(argv)
    api = connect(args)
    try:
        config = load_model(api.model())
        profile = args.profile or (start_server.read_state() or {}).get("profile", "coding")
        if profile not in config.profiles:
            raise ConfigError(f"unknown profile {profile!r}")
        context = Context(api, config, profile, api.context(), args.restart)
    except (ApiError, ConfigError, OSError) as error:
        print(f"error: cannot use {args.base_url}: {error}", file=sys.stderr)
        return 1
    print(f"Testing {config.alias}, {profile} profile, context {context.context}")
    results = list(run(context, args.only).values())
    counts = {name: results.count(name) for name in ("passed", "FAILED", "skipped")}
    print(", ".join(f"{count} {name.lower()}" for name, count in counts.items()))
    return 1 if counts["FAILED"] else 0


if __name__ == "__main__":
    sys.exit(main())
