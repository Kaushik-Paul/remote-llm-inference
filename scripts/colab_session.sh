#!/usr/bin/env bash
# Run the model on a Colab GPU and reach it from this computer.
#
#   scripts/colab_session.sh start [options]   do everything until the model answers here. Uses
#                                              the runtime that is there, or a new one (asks first)
#   scripts/colab_session.sh adopt [options]   use a runtime you started in the browser (asks first)
#   scripts/colab_session.sh setup [options]   set up again, or change settings
#   scripts/colab_session.sh connect           open the tunnel in the background
#   scripts/colab_session.sh disconnect        close the tunnel, keep the runtime
#   scripts/colab_session.sh run "COMMAND"     run a command in the project folder on the runtime
#   scripts/colab_session.sh status            GPU, RAM size, memory and disk in use, compute units, tunnel
#   scripts/colab_session.sh stop              close the tunnel and delete the runtime
#
# Options: --model NAME, --context N, --quantization NAME, --profile NAME, --speculative,
#          --extra-args "FLAGS", --drive-cache, --benchmark, --no-tests
#
# It follows "Rules for using Colab" in docs/PLAN.md: a person starts each runtime, there is
# one attempt and one runtime, and nothing reconnects or keeps the runtime alive.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
STATE="${XDG_STATE_HOME:-$HOME/.local/state}/remote-llm-inference"
SESSIONS="$STATE/sessions.json" # a separate file, so other Colab projects are never touched
TUNNEL="$STATE/tunnel.sock"
REFUSED="$STATE/refused" # set after a failed "colab new", so start will not retry by itself
NAME=llm
REMOTE=/content/llm
REMOTE_PORT=8090 # the default in start_server.py

say() { echo "$@" >&2; }
die() { say "error: $*" && exit 1; }
usage() { sed -n '2,/^set /{/^set /d;s/^# \{0,1\}//;p}' "$0"; }

colab_cli() { command colab --config "$SESSIONS" "$@"; }
has_session() { [[ -s "$SESSIONS" ]] && python3 -c 'import json, sys; sys.exit(not json.load(open(sys.argv[1])))' "$SESSIONS"; }
need_session() { has_session || die "no runtime from this project. Start one with: $0 start, or adopt"; }

load_settings() {
  if [[ ! -f "$ROOT/.env" ]]; then
    (umask 077 && cp "$ROOT/.env.example" "$ROOT/.env")
    say "Created .env from .env.example"
  fi
  chmod 600 "$ROOT/.env"
  # shellcheck source=/dev/null
  source "$ROOT/.env"
  if [[ -z "${LLM_API_KEY:-}" ]]; then
    LLM_API_KEY="$(python3 -c 'import secrets; print(secrets.token_urlsafe(32))')"
    sed -i '/^LLM_API_KEY=/d' "$ROOT/.env"
    echo "LLM_API_KEY=$LLM_API_KEY" >>"$ROOT/.env"
    say "Created an API key in .env"
  fi
  SSH_KEY="${LLM_SSH_KEY:-$HOME/.ssh/id_ed25519}"
  PORT="${LLM_LOCAL_PORT:-8080}"
}

# shellcheck disable=SC2034 # setup reads these through ${!variable}
parse_options() {
  while (($#)); do
    case "$1" in
      --model) LLM_MODEL="${2:?--model needs a value}" && shift ;;
      --context) LLM_CONTEXT="${2:?--context needs a value}" && shift ;;
      --quantization) LLM_QUANTIZATION="${2:?--quantization needs a value}" && shift ;;
      --profile) LLM_PROFILE="${2:?--profile needs a value}" && shift ;;
      --extra-args) LLM_EXTRA_ARGS="${2:?--extra-args needs a value}" && shift ;;
      --speculative) LLM_SPECULATIVE=1 ;;
      --drive-cache) LLM_DRIVE_CACHE=1 ;;
      --benchmark) LLM_BENCHMARK=1 ;;
      --no-tests) LLM_SMOKE_TESTS=0 ;;
      *) die "unknown option $1" ;;
    esac
    shift
  done
}

# Check the settings on this computer first, so a typo costs no compute units.
check_settings() {
  [[ -n "${LLM_MODEL:-}" ]] || die "set LLM_MODEL in .env"
  [[ -f "$SSH_KEY" ]] || die "no SSH key at $SSH_KEY. Create one: ssh-keygen -t ed25519"
  local options=("$LLM_MODEL" --gpu "${LLM_GPU:-L4}" --profile "${LLM_PROFILE:-coding}")
  [[ -z "${LLM_CONTEXT:-}" ]] || options+=(--context "$LLM_CONTEXT")
  [[ -z "${LLM_QUANTIZATION:-}" ]] || options+=(--quantization "$LLM_QUANTIZATION")
  local server_options=("${options[@]}" --extra-args="${LLM_EXTRA_ARGS:-}")
  [[ "${LLM_SPECULATIVE:-0}" != 1 ]] || server_options+=(--speculative)
  python3 "$ROOT/scripts/start_server.py" start "${server_options[@]}" --dry-run >/dev/null
  CLIENT_OPTIONS=("${options[@]}" --port "$PORT")
}

vm_ssh() {
  # Without "-s NAME": with it, the colab tool would create a runtime if none exists.
  # The host key is new for every runtime. Google's tool does not check it either; the
  # connection itself runs through its authenticated TLS WebSocket. Colab allows one
  # connection at a time, so an open tunnel is shared through its control socket.
  local proxy
  proxy="$(printf '%q ' colab --config "$SESSIONS" ssh --proxy-mode --identity "$SSH_KEY")"
  # shellcheck disable=SC2086
  ${WRAPPER:-} ssh -o "ProxyCommand=$proxy" -o StrictHostKeyChecking=no -o UserKnownHostsFile=/dev/null \
    -o LogLevel=ERROR -o IdentitiesOnly=yes -i "$SSH_KEY" -o "ControlPath=$TUNNEL" "$@"
}

setup() {
  say "Copying the scripts and the keys to the runtime"
  local stage
  stage="$(mktemp -d)"
  # shellcheck disable=SC2064
  trap "rm -rf '$stage'" EXIT
  cp -R "$ROOT/scripts" "$ROOT/models" "$stage/"
  rm -rf "$stage/scripts/__pycache__"
  # Over SSH, because the colab tool writes everything it runs to a local history file.
  # Without HF_TOKEN the file is empty, which also clears an older one.
  (umask 077 && echo "$LLM_API_KEY" >"$stage/api_key" && echo "${HF_TOKEN:-}" >"$stage/hf_token")
  tar -czf - -C "$stage" scripts models api_key hf_token |
    vm_ssh root@colab-runtime "mkdir -p $REMOTE && tar -xzf - -C $REMOTE" ||
    die "could not reach the runtime over SSH. Run '$0 disconnect', then '$0 setup'. The runtime is still running: '$0 stop' deletes it"

  # Always pass every setting: the notebook's kernel remembers the values of the last run.
  local name settings=()
  for name in MODEL QUANTIZATION CONTEXT PROFILE SPECULATIVE EXTRA_ARGS DRIVE_CACHE SMOKE_TESTS \
    BENCHMARK UNITS_PER_HOUR; do
    local variable="LLM_$name"
    settings+=(--env "$variable=${!variable:-}")
  done
  say "Running the notebook. The first time takes several minutes, mostly for the download"
  cp "$ROOT/colab/inference.ipynb" "$STATE/inference.ipynb"
  colab_cli exec -f "$STATE/inference.ipynb" --timeout 0 "${settings[@]}" ||
    die "the setup failed, see above. If a kernel or connection timed out, run '$0 setup' again. The runtime is still running: '$0 stop' deletes it"

  connect
  LLM_API_KEY="$LLM_API_KEY" python3 "$ROOT/scripts/make_client_configs.py" "${CLIENT_OPTIONS[@]}" --check-opencode
}

start() {
  [[ -t 0 && -t 2 ]] || die "start needs a person at a terminal. Do not run it from a script or an agent"
  local active
  # This also forgets a runtime of this project that Colab has ended by itself.
  active="$(colab_cli sessions)" || die "the colab tool failed: $active"
  if has_session; then
    rm -f "$REFUSED"
    say "This project already has a runtime."
    if ((OPTION_COUNT == 0)); then
      connect
      healthy && return
    fi
    setup
    return
  fi
  if [[ "$active" != *"No active sessions found"* ]]; then
    adopt # one runtime at a time, so use the one that is there or stop
    return
  fi
  if [[ -f "$REFUSED" ]]; then
    local ago
    ago="$((($(date +%s) - $(<"$REFUSED")) / 60))"
    say "Colab refused the last start ($ago minutes ago), so this will not try again."
    say "Check https://colab.research.google.com first. If it works, connect to a ${LLM_GPU:-L4} there"
    say "and run '$0 start' again. To allow another CLI start: rm \"$REFUSED\""
    exit 1
  fi
  local answer
  read -r -p "Start a ${LLM_GPU:-L4} runtime for $LLM_MODEL? It uses compute units until you stop it. [y/N] " answer
  [[ "$answer" == [yY] ]] || die "nothing was started"

  # The tool would otherwise repeat a refused request three times by itself.
  if ! COLAB_CLI_ASSIGN_RETRIES=0 colab_cli new -s "$NAME" --gpu "${LLM_GPU:-L4}"; then
    date +%s >"$REFUSED"
    say
    say "Colab did not give you a runtime. Do not try again right away."
    say "This often happens with the colab tool while the browser still works. Instead, open"
    say "https://colab.research.google.com, choose a ${LLM_GPU:-L4} runtime and click Connect."
    say "If the browser says your account is blocked, press Ctrl+C and stop there."
    read -r -p "Press Enter when the browser is connected, or Ctrl+C to give up. "
    adopt
    return
  fi
  rm -f "$REFUSED"
  date +%s >"$STATE/started"
  setup
}

# The colab tool can only use runtimes it started itself, but it completes a session record
# from the account's runtime list. So this writes the record and lets the tool fill it in.
adopt() {
  [[ -t 0 && -t 2 ]] || die "adopt needs a person at a terminal. Do not run it from a script or an agent"
  local gpu="${LLM_GPU:-L4}" active lines endpoint hardware
  active="$(colab_cli sessions)" || die "the colab tool failed: $active"
  has_session && die "this project already has a runtime. Use: $0 setup, connect or stop"
  lines="$(grep '^\[.*| Hardware: ' <<<"$active" || true)"
  [[ -n "$lines" ]] || die "your account has no runtime. Connect to a $gpu runtime in the browser first"
  say "$lines"
  [[ "$(wc -l <<<"$lines")" == 1 ]] || die "your account has several runtimes. Stop the ones you do not need first"
  endpoint="$(sed -n 's/^\[[^]]*\] \([A-Za-z0-9._-]*\) | .*/\1/p' <<<"$lines")"
  hardware="$(sed -n 's/.*| Hardware: \([^ ]*\).*/\1/p' <<<"$lines")"
  [[ -n "$endpoint" ]] || die "could not read the runtime's name from the line above"
  [[ "$hardware" == "$gpu" ]] || die "this runtime has $hardware, not $gpu"
  local answer
  read -r -p "Use this runtime for $LLM_MODEL? '$0 stop' will delete it, with everything on it. [y/N] " answer
  [[ "$answer" == [yY] ]] || die "nothing was changed"

  (umask 077 && printf '{"%s": {"name": "%s", "token": "", "url": "", "endpoint": "%s", "variant": "GPU", "accelerator": "%s"}}\n' \
    "$NAME" "$NAME" "$endpoint" "$gpu" >"$SESSIONS")
  colab_cli sessions >/dev/null || die "the colab tool failed. Run '$0 adopt' again"
  has_session || die "the runtime is gone. Connect to a new one in the browser"
  rm -f "$REFUSED"
  rm -f "$STATE/started" # its real start time is unknown
  setup
}

healthy() { curl -fsS --max-time 5 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; }
close_tunnel() { ssh -o "ControlPath=$TUNNEL" -O exit root@colab-runtime >/dev/null 2>&1 || true; }

# The tunnel runs in the background, and the other commands share its connection. It is never
# reopened by itself: if it breaks, a person runs "start" or "connect" again.
connect() {
  if healthy && ssh -o "ControlPath=$TUNNEL" -O check root@colab-runtime 2>/dev/null; then
    say "The tunnel is already open."
  else
    close_tunnel
    say "Opening the tunnel"
    # setsid: closing the terminal must not end the tunnel.
    if ! WRAPPER="setsid --wait" vm_ssh -f -N -o ControlMaster=yes -o ExitOnForwardFailure=yes \
      -L "127.0.0.1:$PORT:127.0.0.1:$REMOTE_PORT" root@colab-runtime \
      </dev/null >"$STATE/tunnel.log" 2>&1; then
      cat "$STATE/tunnel.log" >&2
      die "could not open the tunnel. The runtime is still running: '$0 stop' deletes it"
    fi
  fi
  if ! healthy; then
    say "The tunnel is open, but the model does not answer. Run '$0 setup' to start it."
    return
  fi
  say "Ready: http://127.0.0.1:$PORT/v1"
  say "The runtime uses compute units until you run '$0 stop'."
}

disconnect() {
  close_tunnel
  say "The tunnel is closed. The runtime is still running and uses compute units."
}

run() {
  (($# == 1)) || die "give one command in quotes, for example: $0 run 'tail build/run/server.log'"
  vm_ssh root@colab-runtime "cd $REMOTE && $1"
}

# Turns the colab tool's session lines into "Runtime: T4, standard RAM (ID)". Other lines stay.
describe_runtimes() {
  sed -E \
    -e 's/^\[([^]]*)\] ([^ ]+) \| Hardware: ([^ ]+) \| Shape: ([^ ]+)( \|.*)?$/Runtime: \3, \4 RAM (\2) [\1]/' \
    -e '/^Runtime: /{s/, Standard RAM/, standard RAM/;s/, High-RAM RAM/, high RAM/;}' \
    -e 's/^(Runtime: L4), standard RAM/\1, high RAM (the only size for an L4)/' \
    -e '/^Runtime: /{s/ \[\?\]$/, not used by this project/;s/ \[[^]]*\]$//;}'
}

# Asks the runtime itself. It shares the tunnel's connection, or opens a short one without it.
runtime_usage() {
  local code=0
  WRAPPER="timeout 30" vm_ssh -o BatchMode=yes root@colab-runtime \
    "cd $REMOTE && python3 scripts/start_server.py status" </dev/null || code=$?
  # 1 means that the server is not running; the memory and disk lines are still there.
  ((code <= 1)) || echo "Memory and disk: the runtime did not answer. Try '$0 connect', or '$0 setup' if it was never set up"
}

status() {
  colab_cli sessions | describe_runtimes
  if has_session; then
    runtime_usage
  fi
  colab_cli usage || true
  if has_session && [[ -f "$STATE/started" ]]; then
    echo "Started $((($(date +%s) - $(<"$STATE/started")) / 60)) minutes ago"
  fi
  if [[ -f "$REFUSED" ]]; then
    echo "Last start was refused $((($(date +%s) - $(<"$REFUSED")) / 60)) minutes ago (clear with: rm \"$REFUSED\")"
  fi
  if healthy; then
    echo "Tunnel: connected, the model is ready on http://127.0.0.1:$PORT/v1"
  else
    echo "Tunnel: not connected, or the model is not ready"
  fi
}

stop() {
  close_tunnel
  colab_cli sessions >/dev/null # forgets a runtime that Colab has ended by itself
  if has_session; then
    colab_cli stop
  else
    say "No runtime from this project is running."
  fi
  rm -f "$STATE/started"
  colab_cli sessions # shows anything that is still running on the account
}

action="${1:-}"
(($#)) && shift
case "$action" in
  start | adopt | setup | connect | disconnect | run | status | stop) ;;
  help | -h | --help) usage && exit 0 ;;
  *) usage >&2 && exit 2 ;;
esac
command -v colab >/dev/null || die "the colab tool is missing. Install it: uv tool install google-colab-cli"
(umask 077 && mkdir -p "$STATE")
load_settings
OPTION_COUNT=$#
if [[ "$action" == start || "$action" == adopt || "$action" == setup ]]; then
  parse_options "$@"
  check_settings
elif [[ "$action" != run ]] && (($#)); then
  die "$action takes no options"
fi
[[ "$action" == setup || "$action" == connect || "$action" == run ]] && need_session
if [[ "$action" == run ]]; then run "$@"; else "$action"; fi
