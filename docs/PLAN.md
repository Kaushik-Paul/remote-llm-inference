# Plan

Researched on 2026-12-24. No Colab runtime was started. Numbers are labelled **calculated**, **reported** (by other users) or **unverified**. Nothing here was measured on a GPU; the measurements of 2026-12-25 are in `README.md` and `AGENTS.md`.

## Decision: connect through `colab ssh`

The user chose this route on 2026-12-24, knowing the risk below.

```
OpenCode -> 127.0.0.1:8080 -> ssh -L -> colab ssh --proxy-mode -> llama-server on the VM's 127.0.0.1:8090
```

Nothing is exposed publicly. SSH and the CLI's TLS WebSocket carry the traffic, and the API key is still required.

### What the terms say
- The current terms are [v6, 13 August 2026](https://research.google.com/colaboratory/tos_v6.html). They bind users to the [FAQ](https://research.google.com/colaboratory/faq.html) restrictions and forbid access "other than as authorized by Google".
- For: a positive compute unit balance lifts the ban on SSH, and `colab ssh` is Google's own tool, documented as an SSH `ProxyCommand`.
- Against: on every plan the FAQ bans "web service offerings not related to interactive compute with Colab". Google does not say whether a private, single-user API counts.

### The risk
Four users who reached their own LLM on Colab over SSH reported "suspected abusive activity" blocks on 22-23 December 2026: colabtools [#6512](https://github.com/googlecolab/colabtools/issues/6512), [#6522](https://github.com/googlecolab/colabtools/issues/6522), [#6524](https://github.com/googlecolab/colabtools/issues/6524), [#6526](https://github.com/googlecolab/colabtools/issues/6526). All four also describe scripted starts or retry loops, and Google has not confirmed a cause. In #6524 the first request was already refused, so careful use lowers the risk but does not remove it. A block stops all Colab runtimes on the account.

### Rules for using Colab
These avoid the behaviour those users reported. They are not a way around detection: never rename processes, disguise traffic, or hide what the runtime does.

1. The user starts every runtime by hand. Agents, schedulers and scripts never start one unasked.
2. One start attempt. Set `COLAB_CLI_ASSIGN_RETRIES=0`, because the CLI otherwise retries a 503 three times by itself. After a failure, stop and open Colab in the browser: the CLI reports a block as an ordinary 503. If the browser works, the user can connect to an L4 there and run `colab_session.sh adopt` (chosen on 2026-12-25; Google has not said whether this is allowed, see [discussion #49](https://github.com/googlecolab/google-colab-cli/discussions/49)).
3. One runtime at a time, stopped with `colab stop` at the end of the session.
4. No automatic reconnect, no keep-alive. The tunnel may run in the background, but only a person reopens it. If the runtime idles out, it is gone.
5. Never use `-s NAME` with `--proxy-mode`: it creates a runtime when the name is missing. Without `-s` it only uses an existing one. A separate `--config` file keeps this project's session apart from the user's other Colab projects.
6. No `rclone` (runtimes are reported to be revoked within seconds, [#364](https://github.com/googlecolab/google-colab-cli/issues/364)), and no tunnels such as `frp`, ngrok or cloudflared.
7. If the account is blocked, stop, appeal, and do not try another account.

**Fallback:** a Google Cloud L4 VM with plain SSH. Scripts other than the session script must not depend on Colab, so the move stays small.

## Verified facts

### llama.cpp
- Pin **v1.2.0 = build b13368** (commit `7b923e60a`). It contains Qwen4 support (PR #33626).
- The binaries are attached to the `b13368` release, not to `v1.2.0`. Both files are needed:

| File | SHA-256 |
|---|---|
| `llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz` | `ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82` |
| `cudart-llama-b13368-bin-ubuntu-cuda-12.8-x64.tar.gz` | `c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22` |

- Colab's GPU image is Ubuntu 24.04 with CUDA 13.0 packages for driver 580 ([backend-info](https://github.com/googlecolab/backend-info)), so the CUDA 12.8 build should run. No compiling, so no binary cache is needed. *Unverified on a VM.*
- Every flag we need exists in that build, including MTP, `--n-cpu-moe`, `--api-key-file` and `--lazy-mode`. `/health` needs no API key.

### n-gram table
llama.cpp marks it for on-demand reading: with the default `--lazy-mode auto`, tables over 4 GiB stay in the memory-mapped file and never go to VRAM. This needs mmap, so do not pass `--no-mmap`. Keep the file on local disk, not Drive.

### L4 memory with UD-IQ4_XS
**Calculated** with b13368's `llama-fit-params` on the real GGUF headers. The compute buffer comes from the CPU backend and may differ on CUDA. Weights are 18,656 MiB without the MTP layer.

| Context | KV type | KV + compute (MiB) | Total (MiB) |
|---|---|---|---|
| 8K | f16 | 776 | 19,432 |
| 16K | f16 | 978 | 19,634 |
| 32K | f16 | 1,399 | **20,055** |
| **64K (default)** | f16 | 2,195 | 20,851 |
| 128K | q8_0 | 2,313 | 20,969 |
| 128K | f16 | 3,808 | 22,464 |

- An L4 is **reported** to show about 22.5 GB (roughly 23,000 MiB). CUDA itself also needs a few hundred MiB.
- 32K should fit with about 2.5 GiB to spare and no CPU offload. 64K looks realistic. 128K needs a quantized KV cache.
- MTP adds 566 MiB of weights plus its own buffers, estimated at 1.2 GiB in total. Start with it off, then benchmark.
- L4 runtimes are **reported** to have about 53 GB RAM and 235 GB disk.

### OpenCode 2.6.7
Tested locally against a mock server with isolated config folders:
- A tool call and its result work end to end, and `reasoning_content` is sent back to the server.
- V2 uses `providers`; the old `provider` form still works. The user's file uses the old form and has an `enabled_providers` list. **`colab` must be added to that list**, or OpenCode says "Model unavailable".
- The first request is about 45,000 characters, estimated at 11,000 tokens. That is a third of a 32K context, so 64K is worth testing early.
- The model's template accepts reasoning efforts `low`, `high`, `xhigh` and `off`. `medium` raises an error, so client configs must list the allowed values.

### Crush
Its schema has a `llamacpp` provider type with `base_url` and `api_key`. Not tested: Crush is not installed.

## Changes from the spec
- **Notebook:** it must run with `colab exec -f`, because SSH only reaches runtimes in the CLI's session file (started by it, or added with `adopt`), and opening those in the browser is reported broken ([#24](https://github.com/googlecolab/google-colab-cli/issues/24)). It will still open in the browser, but without the local API.
- **API key:** the CLI cannot read Colab Secrets ([#157](https://github.com/googlecolab/google-colab-cli/issues/157)). The key is generated into the local `.env` and copied to a private file on the VM.
- **Drive cache:** optional and off by default. `colab drivemount` is reported to time out ([#113](https://github.com/googlecolab/google-colab-cli/issues/113)), and it needs 32 GB of Drive space. The default is a direct Hugging Face download.
- **File names:** the API tests are `scripts/smoke_test.py`, so the notebook can run them without pytest. `pyproject.toml` replaces `requirements.txt`. The notebook has all 14 sections, but server start and memory settings share a cell.
- **T4:** no settings yet. Selecting a T4 gives a clear error.
- **Janitor AI:** not supported if it calls from its own servers, since the API is only on this machine.

## Pull requests

| PR | Content | Checked locally with |
|---|---|---|
| 1 | This plan | - |
| 2 | Model config format, loader, `models/qwen4-35b-heretic.toml` | Unit tests |
| 3 | `install_llama_cpp.sh`: pinned download, SHA-256 check | Real download, no GPU |
| 4 | `download_model.py`: exact files, resume, SHA-256, optional Drive cache | Small test files |
| 5 | `start_server.py`: hardware detection, memory choice, profiles, clear out-of-memory report | Fake hardware data, CPU build |
| 6 | `colab_session.sh`: start, connect, stop, following the rules above | Stubbed `colab` command |
| - | **First L4 run, with the user's go-ahead** | - |
| 7 | API smoke tests, including tool calling | Mock server |
| 8 | Client configs generated from the model config | OpenCode with isolated config |
| 9 | Notebook tying the scripts together | Notebook validation |
| 10 | Benchmark utility | Mock server |
| 11 | README: setup, limits, acceptance steps | - |

All of these are merged. The order changed slightly: the session script came after the notebook, because it runs it. The first L4 run started on 2026-12-25; the README has its checklist and `AGENTS.md` the state.

## First L4 run
One start by the user should answer all of these:

1. Does the runtime's SSH server allow port forwarding? (#6524 and #6526 describe it working.)
2. Does the CUDA 12.8 build start on the VM's driver?
3. What are the real VRAM use and speed at 32K, then 64K? The user asked for 64K to be tried too. If it is stable with memory to spare, suggest it as the default.
4. Does a long streamed answer survive, including past the CLI token's expiry?
5. Do tool calls work from OpenCode?

If port forwarding is refused, stop and return to the fallback.
