# Colab LLM Inference

Run an open-weight GGUF model with llama.cpp on a Google Colab L4 and use it from local coding tools through a private OpenAI-compatible API. The current model is Qwen4-35B-A3B Uncensored Heretic v3; the code must not depend on it (see "Model-agnostic design").

- **Plan, decisions and evidence: [docs/PLAN.md](docs/PLAN.md).**
- **Full requirements: [docs/SPEC.md](docs/SPEC.md).** Read it before starting any work. It is the user's own spec, so don't edit it unless they ask. If it conflicts with this file, ask, except for the changes listed under "Model-agnostic design", which the user requested later, and "Changes from the spec" in the plan.
- This file is the single source of truth for agent instructions. `CLAUDE.md` only imports it; never add content there.
- When you learn something later sessions need (a verified fact, a decision, a gotcha), add it here in the same PR. Do not save it to agent memory.

## Status

All scripts are written. The first L4 run is in progress with the checklist in `README.md`: on 2026-12-25 `start` got no runtime, but `adopt`, setup, the tunnel and all API tests passed at 32K and 64K. Still open: OpenCode with a real task (step 5) and comparing settings (step 7). Keep this list current in every PR. Details are in the plan.

- [x] 1. Research and plan (`docs/PLAN.md`), including the Colab terms decision
- [x] 2. Model config format, loader and the Qwen4 config
- [x] 3. llama.cpp install script, pinned build
- [x] 4. Model download, with optional Drive cache
- [x] 5. Server start script: hardware detection, memory config, profiles
- [x] 6. Colab session script: start (does everything, also from a browser runtime), adopt, setup, connect, disconnect, stop
- [ ] First L4 run, only with the user's go-ahead
- [x] 7. API smoke tests, including tool calling
- [x] 8. Client configs: OpenCode, Crush, OpenAI SDK, curl
- [x] 9. Colab notebook tying the scripts together
- [x] 10. Benchmark utility
- [x] 11. README: setup, limits, Colab-side acceptance steps

The user said on 2026-12-24 to do all steps without stopping after each one. They started the first L4 run themselves on 2026-12-25.

Each item is one PR or a few small ones. Reorder or split them if the plan calls for it.

## Hard rules

1. **Follow "Rules for using Colab" in the plan.** The user chose `colab ssh` port forwarding on 2026-12-24 knowing that similar setups were reported blocked. One manual start, no retries, no automatic reconnect, one runtime.
2. No prohibited proxies or tunnels, anti-idle scripts or artificial keep-alive, or anything else that works around Colab limits or hides activity from Google.
3. Never download the model weights to the user's machine. Downloads and GPU inference happen only in Colab.
4. Never claim something was tested on a GPU when it wasn't. Label every number as measured or estimated.
5. Never commit secrets. Use `.env` or environment variables locally, and a private key file on the VM (the Colab CLI cannot read Colab Secrets).
6. Never overwrite or remove anything in `~/.config/opencode/`. Generate an example config and show how to merge it.
7. Starting a Colab GPU runtime spends the user's compute units. Ask first, and always stop the runtime afterwards.

## Model-agnostic design

The user wants to replace Qwen with another model later. Switching must mean adding one config file and changing one setting, with no code edits.

- Each model is one file, `models/<alias>.toml`, described in `models/README.md`. `scripts/model_config.py` loads and checks it. The first is `models/qwen4-35b-heretic.toml`. The notebook's settings cell picks the model by alias.
- Everything specific to a model lives in that file:
  - Hugging Face repo and revision, and per quantization the exact filenames and sizes
  - minimum llama.cpp build
  - default quantization, context length and memory flags per GPU type
  - coding and fast-chat profiles: sampling values, chat template arguments, extra server flags
  - capabilities: tool calling, reasoning, speculative decoding, context and output limits
- Scripts, notebook, tests and benchmarks read the config. They never contain a model name, filename, size or model-only flag, and never branch on the model.
- Optional features are optional in the config: one or many GGUF files, with or without an n-gram table, MTP or thinking. Tests for a capability the model lacks are skipped and reported as skipped.
- Client configs are generated from the model config. The provider ID is `colab` and its display name is `Google Colab`, replacing `colab-qwen` and `Google Colab Qwen` in the spec. The model ID is the alias, so the current reference is `colab/qwen4-35b-heretic`.
- The notebook is `colab/inference.ipynb`, replacing `qwen4_inference.ipynb` in the spec.
- Drive cache folders are separate per model, so switching back needs no new download.
- Scope: GGUF models that llama.cpp supports, one loaded at a time. Don't build support for other engines or for several models at once.

## Pull requests

- **Split work into several small PRs, never one big one.** Each PR covers one concern (for example the download script, the server start script, the client configs) and works on its own, so it can be reviewed and merged by itself.
- Never commit to `master` directly. Branch every PR from `master` unless it needs another PR's code.
- If it does, stack it: branch from that PR's branch, set that branch as the PR's base, and say so in the description. Merge the lower PR without `--delete-branch`, retarget the stacked one (`gh pr edit <n> --base master`), then delete the branch. GitHub closes a PR whose base branch is gone.
- Merge each PR yourself once it is open and checked (`gh pr merge <n> --merge`). Merge stacked PRs in order, lowest first.
- In the description, state what was checked locally and what still needs a real Colab run.

## Starting facts

Checked on 2026-12-24. Items marked *unverified* must be confirmed before anything relies on them. Memory figures, sources and tables are in the plan.

### Current model: Qwen4-35B-A3B Heretic v3
Files, sizes, SHA-256 values, sampling and flags are in `models/qwen4-35b-heretic.toml`. Don't repeat them here.
- The v3 files are in the repo root; `v1/` and `v2/` hold older releases, so download by exact filename.
- Start llama-server with the `-00001-of-00002` file; it loads the second (the n-gram table) by itself.
- `reasoning_effort` accepts `low`, `high` (the default), `xhigh` and `off`; `medium` raises an error. `enable_thinking: false` equals `off`.
- Tested with the real template on a local llama-server: requests can set `reasoning_effort` to any level only if the server has no `enable_thinking` default. With `enable_thinking: true` as default, `off` is silently ignored. With `false`, `low` and higher return an error. So the `coding` profile sets neither, and the `chat` profile cannot turn thinking on per request.
- The model natively supports a 1,048,576-token context, so GPU memory is the only limit on context length.
- MTP can also use `--spec-draft-n-max 3`. CPU expert offload is `--n-cpu-moe N`.
- The card says its evaluation used UD-Q4_K_XL; the other formats only got a load check and an MMLU-100 smoke test.

### GPU
- **Target the L4 (24 GB).** The UD-IQ4_XS main file alone is 20.5 GB (19.1 GiB), so it cannot fit in a T4's 16 GB.
- The n-gram table (11.5 GB) stays in the memory-mapped file by default (`--lazy-mode auto`). Never pass `--no-mmap`.
- Measured on 2026-12-25 with UD-IQ4_XS: 20,392 MiB in use at 32K and 21,200 MiB at 64K with a 60,000-token prompt, of 23,034 MiB. That is 340-350 MiB above the calculated values. No CPU offload needed.
- Measured speed: 49-56 tokens/s for replies, about 2,300 tokens/s for long prompts. The first load took 65 s, a restart 7 s.
- All 32 GB took 114 s on Colab with 16 connections, including the hash check (measured on 2026-12-25). The network reaches 370-380 MB/s; hashing, one file at a time, limits the total to about 280. With hashing, 8 connections gave 240 MB/s and 32 gave 264.
- An `HF_TOKEN` does not make downloads faster, even with a PRO account (measured on 2026-12-25: within 5% with our script, with and without hashing, and with `hf_hub_download`). It only raises the request limit from 3,000 to 12,000 per 5 minutes, and a full download needs about 480. The user still wanted theirs used (2026-12-25), so it is in `.env` and `setup` copies it to `hf_token` on the VM (mode 600). It can write to their whole account: never print it or pass it to `colab exec`. `download_model.py` sends it only to Hugging Face, not to the file server it redirects to.
- `hf_hub_download` reached 342 MB/s, but does not check our SHA-256 values. Hashing afterwards would cost more than it saves.
- The Drive cache stays off: it needs 32 GB of Drive space and a browser sign-in for every new runtime, and its speed was never measured.
- 64K is the default since 2026-12-25, after it passed the same tests as 32K. The user's OpenCode config has the 64K limits. Changing the default is one line, `default_context`.
- T4 is only an optional fallback, with a smaller quantization or CPU expert offload. Build and test for L4 first.

### llama.cpp
- Pinned: v1.2.0, build `b13368`. It includes Qwen4 support (PR #33626, merged 2026-12-03).
- Prebuilt Linux CUDA binaries are attached to the `b...` releases, not to `v...` ones. Use the CUDA 12.8 build plus its `cudart` archive. The only library missing from the archives is `libcuda.so.1`, which comes with the GPU driver. It runs on a Colab L4 (driver 580.82.07, 2026-12-25).
- `--fit` is on by default and changes unset arguments to fit memory. Pass `--fit off`, so nothing is downgraded silently.
- `--predict N` is only the default for requests without `max_tokens`; a request can ask for more (tested). The real cap is the output limit in the client configs.

### Colab terms
- The FAQ bans, for all managed runtimes, "file hosting, media serving, or other web service offerings not related to interactive compute with Colab" and "connecting to remote proxies". Paid plans do not lift these.
- Paid plans do lift the bans on "remote control such as SSH shells" and on "bypassing the notebook UI to interact primarily via a web UI".
- The current terms are `tos_v6.html` (13 August 2026), not the `tos_v3.html` in the spec.
- Neither the FAQ nor the terms say whether a private, single-user inference API counts as interactive compute. The user decided to go ahead; see the plan.

### Connectivity
- Google's own CLI, `google-colab-cli` (command `colab`, 0.8.1 checked), has `colab ssh`, which can act as an OpenSSH `ProxyCommand` (`--proxy-mode`). It accepts ed25519 and ecdsa keys, not RSA.
- We use local port forwarding, with llama-server bound to `127.0.0.1` on the VM and nothing exposed publicly:
  `ssh -N -L 8080:127.0.0.1:8090 -o ProxyCommand="colab --config FILE ssh --proxy-mode" root@colab-runtime`
- On the VM the server uses port 8090, because Colab's own web server has 8080 on every runtime. Locally the tunnel stays on 8080.
- Never add `-s NAME` there: it creates a new runtime when the name is missing. Without it the CLI prints one line before the SSH stream, which OpenSSH ignores (tested with 9.6).
- The CLI retries a failed allocation three times unless `COLAB_CLI_ASSIGN_RETRIES=0` is set, and shows an account block as a plain 503.
- `start` failed on 2026-12-25 with a 503 after 30 s, and the browser gave the same account an L4 a few minutes later. This is a known open problem with CLI 0.8.1 (google-colab-cli #282, #273, #292), with no confirmed cause or fix. One blocked user reported an instant 503 with `"outcome": 5` instead; `~/.config/colab-cli/colab.log` shows the response.
- The CLI writes all code it runs, including `exec --env` values, to `~/.config/colab-cli/history`. Never pass the API key that way; `colab_session.sh` copies it over SSH.
- `start` with an existing runtime only reopens the tunnel, or sets the server up again. The tunnel never reopens by itself; keep it that way.
- Agents must not run `scripts/colab_session.sh start` or `adopt`. Both refuse to run without a terminal, and that check must stay.
- The CLI has no command to attach to a runtime opened in the browser, but it fills in the token and address of any session record whose `endpoint` is in the account's runtime list (checked with 0.8.1 on a real runtime). `colab_session.sh adopt` relies on this. Such a runtime accepts SSH (measured on 2026-12-25).
- The user chose `adopt` on 2026-12-25, knowing that Google has not answered whether it is allowed ([discussion #49](https://github.com/googlecolab/google-colab-cli/discussions/49)).
- Port forwarding works, also for a 145 s stream (longest gap 0.2 s). The runtime accepts one SSH connection at a time, so the background tunnel is an OpenSSH master connection, and `setup` and `run` share it through `~/.local/state/remote-llm-inference/tunnel.sock` (tested on a real L4). A separate connection fails with HTTP 429.
- `status` lists every runtime of the account through `scripts/runtime_usage.py`, which runs with the colab tool's own Python and imports its internals (checked with 0.8.1; if they change, `status` falls back to `colab sessions`). Memory and disk come from `GET <runtime URL>/api/colab/resources`, an undocumented request that Google's VS Code extension also makes. It needs no SSH and runs nothing on the runtime (worked on a real T4, 2026-12-25). It is one request per manual `status`: never poll it. The CLI labels every L4 `Standard`, but its source says L4 only exists with high RAM.
- `colab exec` can time out while it starts a kernel (google-colab-cli #285). Running `setup` again fixed it.
- With this route the local base URL is `http://127.0.0.1:8080/v1`; SSH and the CLI's connection carry the traffic. Clients that call from someone else's server (possibly Janitor AI) could not reach it.

### Local machine
- OpenCode v2.6.7 is installed with an existing config in `~/.config/opencode/`. That file uses the old `provider` form and an `enabled_providers` list, so `colab` must be added to the list too; at the user's request it was added on 2026-12-25 with 64K limits (a backup is next to the file). OpenCode runs a background service that does not see variables exported later, so its key is in `~/.config/opencode/keys/colab`, a copy of the one in `.env`. `setup` compares both with the generated config and only reports differences. The user's `~/.zshrc` has the aliases `llm-start`, `llm-stop` and `llm-status`. Crush is not installed; its config was tested with v1.2.0 from a temp folder. Python 3.12, `uv` and `gh` are available.
- This project is standalone. Don't reuse code from, or depend on, the user's other Colab projects (they run on a T4). Only ever stop a Colab runtime that this project started or that the user adopted for it.

## Conventions

- Python 3.12, `uv`, type hints, `from __future__ import annotations`. Shell scripts use `set -euo pipefail`.
- The notebook stays thin: settings in one cell, logic in `scripts/`. `colab_session.sh` overrides them with `LLM_...` variables; an empty value means the default, because the Colab kernel keeps old values between runs.
- Checks: `uv run pytest`, `uv run ruff check .` and `uv run ruff format .`. Dependencies are in `pyproject.toml`, which replaces the spec's `requirements.txt`.
- `tests/test_start_server.py` also runs a real llama-server if the CPU build and a 1 MB test model are there. Get them once with `scripts/install_llama_cpp.sh --cpu` and `LLM_MODELS_DIR=tests/models python3 scripts/download_model.py stories260k --without-gpu`.
- Scripts that run on the VM use only the standard library where practical.
- Keep it simple: no extra services or layers unless the spec needs them.
