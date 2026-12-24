# Qwen Colab Inference

Run Qwen4-35B-A3B Uncensored Heretic v3 with llama.cpp on a Google Colab L4 and use it from local coding tools through a private OpenAI-compatible API.

- **Full requirements: [docs/SPEC.md](docs/SPEC.md).** Read it before starting any work. It is the user's own spec, so don't edit it unless they ask. If it conflicts with this file, ask.
- This file is the single source of truth for agent instructions. `CLAUDE.md` only imports it; never add content there.
- When you learn something later sessions need (a verified fact, a decision, a gotcha), add it here in the same PR. Do not save it to agent memory.

## Status

Planning. Only the skeleton exists. Keep this list current in every PR.

- [ ] 1. Research and plan (`docs/PLAN.md`), including the Colab terms decision
- [ ] 2. llama.cpp install script, pinned revision
- [ ] 3. Model download with Drive cache
- [ ] 4. Server start script: hardware detection, memory config, profiles
- [ ] 5. Connectivity and authentication
- [ ] 6. Colab notebook tying the scripts together
- [ ] 7. API smoke tests, including tool calling
- [ ] 8. Client configs: OpenCode, Crush, OpenAI SDK, curl
- [ ] 9. Benchmark utility
- [ ] 10. README: setup, limits, Colab-side acceptance steps

Each item is one PR or a few small ones. Reorder or split them if the plan calls for it.

## Hard rules

1. **Settle the Colab terms question first.** Connectivity (SPEC section 8) can invalidate the whole design, so decide it before writing code. See "Starting facts".
2. No prohibited proxies or tunnels, anti-idle scripts or artificial keep-alive, or anything else that works around Colab limits.
3. Never download the model weights to the user's machine. Downloads and GPU inference happen only in Colab.
4. Never claim something was tested on a GPU when it wasn't. Label every number as measured or estimated.
5. Never commit secrets. Use Colab Secrets on the VM and `.env` or environment variables locally.
6. Never overwrite or remove anything in `~/.config/opencode/`. Generate an example config and show how to merge it.
7. Starting a Colab GPU runtime spends the user's compute units. Ask first, and always stop the runtime afterwards.

## Pull requests

- **Split work into several small PRs, never one big one.** Each PR covers one concern (for example the download script, the server start script, the client configs) and works on its own, so it can be reviewed and merged by itself.
- Never commit to `master` directly. Branch every PR from `master` unless it needs another PR's code.
- If it does, stack it: branch from that PR's branch, set that branch as the PR's base, and say so in the description. Merge the lower PR without `--delete-branch`, retarget the stacked one (`gh pr edit <n> --base master`), then delete the branch. GitHub closes a PR whose base branch is gone.
- Merge each PR yourself once it is open and checked (`gh pr merge <n> --merge`). Merge stacked PRs in order, lowest first.
- In the description, state what was checked locally and what still needs a real Colab run.

## Starting facts

Checked on 2026-12-24. Items marked *unverified* must be confirmed before anything relies on them.

### Model
- Repo: `OS-Software/Qwen4-35B-A3B-Uncensored-Heretic-v3-GGUF`. The v3 files are in the repo root; `v1/` and `v2/` hold older releases, so download by exact filename.
- UD-IQ4_XS (preferred):
  - `Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-00001-of-00002.gguf`, 20,516,282,464 bytes
  - `Qwen4-35B-A3B-Uncensored-Heretic-v3-UD-IQ4_XS-00002-of-00002.gguf`, 11,520,258,240 bytes (n-gram table)
- UD-Q3_K_XL fallback: same naming, first file 19,360,743,520 bytes, second 11,520,258,240 bytes.
- Start llama-server with the `-00001-of-00002` file; it loads the second by itself.
- Model card command: `-ngl 99 -fa on -c 32768 --jinja --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0`
- Thinking off: `--chat-template-kwargs '{"enable_thinking": false}'` with `--temp 0.7 --top-p 0.8 --top-k 20 --min-p 0 --presence-penalty 1.5`
- MTP: `--spec-type draft-mtp --spec-draft-n-max 2` (or `3`). CPU expert offload: `--n-cpu-moe N`.
- The card says its evaluation used UD-Q4_K_XL; the other formats only got a load check and an MMLU-100 smoke test.

### GPU
- **Target the L4 (24 GB).** The UD-IQ4_XS main file alone is 20.5 GB (19.1 GiB), so it cannot fit in a T4's 16 GB.
- The n-gram table (11.5 GB) must stay in system RAM or on disk: both files together exceed the L4's VRAM. *Unverified:* how llama.cpp places it by default, and how much context fits in the VRAM left over.
- T4 is only an optional fallback, with a smaller quantization or CPU expert offload. Build and test for L4 first.

### llama.cpp
- Qwen4 support is PR #33626, merged 2026-12-03. The pinned revision must include it.
- *Unverified:* whether a prebuilt Linux CUDA binary exists. The latest release (`v1.2.0`, 2026-12-16) listed no asset with "cuda" or "ubuntu" in its name.

### Colab terms
- The FAQ bans, for all managed runtimes, "file hosting, media serving, or other web service offerings not related to interactive compute with Colab" and "connecting to remote proxies". Paid plans do not lift these.
- Paid plans do lift the bans on "remote control such as SSH shells" and on "bypassing the notebook UI to interact primarily via a web UI".
- Neither the FAQ nor `tos_v3.html` says whether a private, single-user inference API counts as interactive compute. This is a judgment call for the user: present it, don't decide it silently.
- The Colab CLI's README links to `https://research.google.com/colaboratory/tos_v6.html`, newer than the `tos_v3.html` in the spec. *Not read yet.* Find out which version applies.

### Connectivity candidate
- Google's own CLI, `google-colab-cli` (command `colab`, 0.8.1 checked), has `colab ssh`, which can act as an OpenSSH `ProxyCommand` (`--proxy-mode -s NAME`). It accepts ed25519 and ecdsa keys, not RSA.
- That suggests local port forwarding, with llama-server bound to `127.0.0.1` on the VM and nothing exposed publicly:
  `ssh -N -L 8080:127.0.0.1:8080 -o ProxyCommand="colab ssh --proxy-mode -s NAME" root@colab-runtime`
- *Unverified:* whether the runtime's SSH server allows port forwarding, whether it can attach to a runtime opened from the browser, how it behaves with long streams, and whether this use fits the terms.
- With this route the local base URL is `http://127.0.0.1:8080/v1`; SSH and the CLI's connection carry the traffic. Clients that call from someone else's server (possibly Janitor AI) could not reach it.

### Local machine
- OpenCode v2.6.7 is installed with an existing config in `~/.config/opencode/`. Crush is not installed. Python 3.12, `uv` and `gh` are available.
- This project is standalone. Don't reuse code from, or depend on, the user's other Colab projects (they run on a T4). Only ever stop a Colab runtime that this project started.

## Conventions

- Python 3.12, `uv`, type hints, `from __future__ import annotations`. Shell scripts use `set -euo pipefail`.
- The notebook stays thin: settings in one cell, logic in `scripts/`.
- Keep it simple: no extra services or layers unless the spec needs them.
