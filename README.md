# Colab LLM Inference

Runs an open-weight GGUF model with llama.cpp on a Google Colab GPU and exposes it to local coding tools (OpenCode, Crush, OpenAI SDK) through a private OpenAI-compatible API. Each model is one config file, so models can be swapped without code changes. The first is Qwen4-35B-A3B Uncensored Heretic v3.

**Status:** early. The model config and its loader work; nothing runs on Colab yet.

- Full requirements: [docs/SPEC.md](docs/SPEC.md)
- Model configs, and how to add one: [models/README.md](models/README.md)
- Instructions for coding agents: [AGENTS.md](AGENTS.md)
