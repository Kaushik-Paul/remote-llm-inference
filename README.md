# Remote LLM Inference

Runs an open-weight GGUF model with llama.cpp on a Google Colab GPU and gives your local coding tools (OpenCode, Crush, OpenAI SDK) a private OpenAI-compatible API. Each model is one config file, so models can be swapped without code changes. The first is Qwen4-35B-A3B Uncensored Heretic v3.

**Status:** works on a Colab L4 at 32K and 64K context, with all API tests passing (2026-12-25). OpenCode answers through the tunnel. Not tested on Colab yet: a real coding task, Crush, the `chat` profile, MTP and 128K. Those steps are in the [first run checklist](#first-run-checklist).

## Before you start

> **Your Colab account could be blocked.** In December 2026, four users who reached their own LLM on Colab over SSH reported "suspected abusive activity" blocks. All four also described scripted starts or retry loops. These scripts avoid both, which lowers the risk but does not remove it. Google does not say whether a private API counts as allowed use. Details and rules: [docs/PLAN.md](docs/PLAN.md).

You need:

- Linux with Python 3.12, `ssh` and `curl`
- Colab with paid compute units (the free plan does not allow SSH)
- Google's CLI: `uv tool install google-colab-cli`. Tested against the source of 0.8.1.
- An ed25519 or ecdsa SSH key: `ssh-keygen -t ed25519`. Colab rejects RSA keys.

## Use it

1. Start. It asks before it uses compute units, then installs, downloads and tests everything, and opens a tunnel in the background.
   ```
   scripts/colab_session.sh start
   ```
   If Colab refuses with a 503 error, connect to an L4 runtime at https://colab.research.google.com when it asks you to, then press Enter. You can also connect in the browser first: `start` then uses that runtime.
2. Use the model, for example in `opencode`, where you choose it with `/models` (see [Connect your tools](#connect-your-tools)).
3. **Delete the runtime when you are done.** It uses compute units even when idle.
   ```
   scripts/colab_session.sh stop
   ```

If the tunnel breaks, for example after your computer slept, run `start` again. It keeps the runtime and only reopens the tunnel. `disconnect` closes the tunnel and keeps the runtime.

`status` shows the GPU and whether the runtime has standard or high RAM. For this project's runtime it also shows how much GPU memory, RAM and disk is used. Without an open tunnel it makes one short SSH connection for that.

Short names for `~/.zshrc` or `~/.bashrc`, with the path of your copy:

```
alias llm-start="$HOME/path/to/remote-llm-inference/scripts/colab_session.sh start"
alias llm-stop="$HOME/path/to/remote-llm-inference/scripts/colab_session.sh stop"
alias llm-status="$HOME/path/to/remote-llm-inference/scripts/colab_session.sh status"
```

The first run creates `.env` with a new API key. Defaults such as the model and context are set there. `HF_TOKEN` is optional: it raises Hugging Face's request limit and allows models that need a login, but does not make downloads faster. Options override them for one run.

### Change settings without a new runtime

`setup` restarts the server on the same runtime. It downloads nothing again unless the model or quantization changes.

```
scripts/colab_session.sh setup --context 32768     # shorter context
scripts/colab_session.sh setup --profile chat      # thinking off, faster replies
scripts/colab_session.sh setup --speculative       # MTP speculative decoding
```

`scripts/colab_session.sh help` lists all options. An open tunnel stays open.

## Connect your tools

`start` and `setup` write configs for the running settings to `build/clients/`. Examples for the defaults are in `clients/`. They also say if your OpenCode config does not match yet.

**OpenCode**
1. Copy the `colab` entry from `build/clients/opencode.example.json` into `provider` in `~/.config/opencode/opencode.json`. Leave your other providers as they are.
2. If that file has an `enabled_providers` list, add `"colab"` to it. Otherwise OpenCode says "Model unavailable".
3. Save the key where the config expects it. An environment variable is not enough, because OpenCode's background service does not see it. Repeat this if the key in `.env` changes.
   ```
   mkdir -p ~/.config/opencode/keys
   (umask 077 && sed -n 's/^LLM_API_KEY=//p' .env | tr -d '\n' > ~/.config/opencode/keys/colab)
   ```
4. Test it with the tunnel open:
   ```
   opencode run --model colab/qwen4-35b-heretic "Say hello"
   ```
   Add `#low`, `#high`, `#xhigh` or `#off` to the model to choose how much it thinks.

**Crush:** copy the `colab` entry from `build/clients/crush.example.json` into `providers` in `~/.config/crush/crush.json`. It reads the key from `LLM_API_KEY`.

**Anything else that speaks the OpenAI API:** base URL `http://127.0.0.1:8080/v1`, model `qwen4-35b-heretic`, and your key. See `clients/openai_client.py` and `clients/curl_examples.sh`.

After changing the context, copy the new limits into your client configs too.

## Memory on an L4 (24 GB)

An L4 has 23,034 MiB. Estimates are calculated from the model files. Measured values are from one run on 2026-12-25.

| Context | Estimated VRAM | Measured VRAM | Longest reply | |
|---|---|---|---|---|
| 8,192 | 19,432 MiB | - | 2,048 | |
| 16,384 | 19,634 MiB | - | 4,096 | |
| 32,768 | 20,055 MiB | 20,392 MiB | 8,192 | |
| 65,536 | 20,851 MiB | 21,200 MiB | 16,384 | default |
| 131,072 | 20,969 MiB | - | 32,768 | experimental, compressed KV cache |

Measured speed at 64K: about 50 tokens per second for replies and 2,300 for long prompts. A new 48,000-token prompt takes 20 seconds before the reply starts.

- OpenCode's first request is about 11,000 tokens, a sixth of the 64K context.
- Thinking counts towards the longest reply, and may use at most half of it.
- If the model does not fit, the script says so and lists smaller settings. It never switches by itself.
- There are no T4 settings yet. The model file alone is larger than a T4's memory.

## First run checklist

Do these in order. If one fails, stop there and run `scripts/colab_session.sh stop`.

1. `scripts/colab_session.sh start`. The GPU line should say L4, and the API tests should end with `0 failed`. Note "VRAM in use (measured)".
2. It should end with `Ready: http://127.0.0.1:8080/v1`.
3. Run the same tests through the tunnel:
   ```
   export LLM_API_KEY="$(sed -n 's/^LLM_API_KEY=//p' .env)"
   python3 scripts/smoke_test.py
   ```
4. Test a long stream through the tunnel. "Longest gap" should stay small:
   ```
   python3 scripts/benchmark.py --prompts 500 --output 8000 --runs 1
   ```
5. Give OpenCode a small real task in an empty folder, without secrets nearby:
   ```
   mkdir -p /tmp/llm-try && cd /tmp/llm-try && git init
   opencode run --auto --model colab/qwen4-35b-heretic "Write fizzbuzz.py with a pytest test, run the test and fix any failure"
   ```
6. Try another context with `scripts/colab_session.sh setup --context N`, and repeat step 3.
7. Compare settings on the runtime, with your hourly rate from `colab usage`:
   ```
   scripts/colab_session.sh run 'python3 scripts/benchmark.py --units-per-hour RATE --variant "MTP=--speculative" --variant "FA off=--extra-args \"--flash-attn off\"" --variant "KV q8=--extra-args \"--cache-type-k q8_0 --cache-type-v q8_0\""'
   ```
8. `scripts/colab_session.sh stop`. It should end with "No active sessions found".

## Limits

- Colab can end a runtime at any time, and everything on it is lost. Nothing reconnects by itself.
- The API only exists on your computer while the tunnel is open. Services that call it from their own servers, possibly Janitor AI, cannot reach it.
- One request at a time.
- Every new runtime downloads the model again (32 GB). `--drive-cache` keeps a copy on Google Drive, but mounting Drive from the CLI is reported to time out, and it needs 32 GB of Drive space.
- The tunnel only reaches runtimes started with `colab_session.sh start` or taken over from the browser.
- The model has reduced safety training. Treat its answers and tool calls as untrusted.

## If something goes wrong

| Problem | What to do |
|---|---|
| `start` gets no runtime (503) | Don't retry. `start` records the refusal and refuses to call `colab new` again until you connect in the browser or remove `~/.local/state/remote-llm-inference/refused`. The Colab CLI often fails to get an L4 while the browser works ([#282](https://github.com/googlecolab/google-colab-cli/issues/282)). Connect to an L4 in the browser, then press Enter or run `start` again. If the browser says your account is blocked, stop there. |
| The setup fails | Fix the cause and run `setup`, or run `stop`. The runtime keeps using compute units until then. |
| Out of memory | Use one of the settings it lists. |
| "Already-active SSH session" | Colab allows one SSH connection at a time. Close other connections to the runtime, or run `disconnect` and then `connect`. |
| "Connection was lost" during the setup | The Colab CLI timed out. Run `setup` again. |
| Wrong or slow answers | `scripts/colab_session.sh run 'tail -50 build/run/server.log'` |

## Another model

1. Copy `models/qwen4-35b-heretic.toml` to `models/<alias>.toml` and change the values. [models/README.md](models/README.md) explains them.
2. Check it: `python3 scripts/model_config.py <alias>`
3. Set `LLM_MODEL=<alias>` in `.env`.

## Development

```
uv run pytest
uv run ruff check . && uv run ruff format --check .
```

Two tests also run a real llama-server, if these are installed (25 MB and 1 MB):

```
scripts/install_llama_cpp.sh --cpu
LLM_MODELS_DIR=tests/models python3 scripts/download_model.py stories260k --without-gpu
```

- Requirements: [docs/SPEC.md](docs/SPEC.md)
- Plan, decisions and evidence: [docs/PLAN.md](docs/PLAN.md)
- Instructions for coding agents: [AGENTS.md](AGENTS.md)

## License

[MIT](LICENSE). This covers the code in this repository. The models and llama.cpp are downloaded separately and have their own licenses.
