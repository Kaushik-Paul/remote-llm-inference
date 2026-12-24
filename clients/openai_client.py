# /// script
# requires-python = ">=3.12"
# dependencies = ["openai>=2"]
# ///
"""Use the model with the OpenAI SDK: a streamed answer and a tool call.

LLM_API_KEY=... uv run clients/openai_client.py
"""

from __future__ import annotations

import json
import os

from openai import OpenAI

client = OpenAI(
    base_url=os.environ.get("LLM_BASE_URL", "http://127.0.0.1:8080/v1"),
    api_key=os.environ["LLM_API_KEY"],
    timeout=3600,
)
model = client.models.list().data[0].id
print(f"Model: {model}\n")

stream = client.chat.completions.create(
    model=model,
    messages=[{"role": "user", "content": "Count from 1 to 40, separated by spaces."}],
    max_tokens=2048,
    stream=True,
)
for chunk in stream:
    if not chunk.choices:
        continue
    delta = chunk.choices[0].delta
    # llama.cpp sends the thinking in an extra field that the SDK has no type for.
    print(getattr(delta, "reasoning_content", None) or delta.content or "", end="", flush=True)
print("\n")

weather = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}
messages = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]
reply = client.chat.completions.create(
    model=model, messages=messages, tools=[weather], max_tokens=2048
)
message = reply.choices[0].message
messages.append(message.model_dump(exclude_none=True))
for call in message.tool_calls or []:
    print(f"Tool call: {call.function.name}({json.loads(call.function.arguments)})")
    messages.append({"role": "tool", "tool_call_id": call.id, "content": "17 degrees, rain"})
final = client.chat.completions.create(
    model=model, messages=messages, tools=[weather], max_tokens=2048
)
print(f"Answer: {final.choices[0].message.content}")
