#!/usr/bin/env bash
# Install the pinned llama.cpp build. Nothing is compiled.
#
#   scripts/install_llama_cpp.sh [--cpu] [--dir DIR]
#
# --cpu installs the build without CUDA, for local testing.
# The programs end up in DIR/current. Running it again does nothing if they are there.
set -euo pipefail

BUILD=b13368 # llama.cpp v1.2.0
CUDA_FILES=(
  "llama-$BUILD-bin-ubuntu-cuda-12.8-x64.tar.gz ded84158a9ea5af84349398dee449a17ab266584a2aa77ddfd1cf8dd7729cf82"
  "cudart-llama-$BUILD-bin-ubuntu-cuda-12.8-x64.tar.gz c9bd3c9415eecbd5295e160845264d153e6715977be83b3469130d2900f5bc22"
)
CPU_FILES=(
  "llama-$BUILD-bin-ubuntu-x64.tar.gz 20bc773e5520fd593df1cd7f51d9845f4b7e565296fbda940db739727358ba83"
)
BASE_URL="${LLAMA_CPP_BASE_URL:-https://github.com/ggml-org/llama.cpp/releases/download/$BUILD}"

variant=cuda
files=("${CUDA_FILES[@]}")
dir="$(cd "$(dirname "$0")/.." && pwd)/build/llama.cpp"
while (($#)); do
  case "$1" in
    --cpu) variant=cpu files=("${CPU_FILES[@]}") ;;
    --dir) dir="${2:?--dir needs a value}" && shift ;;
    *) echo "usage: $0 [--cpu] [--dir DIR]" >&2 && exit 2 ;;
  esac
  shift
done

hash_ok() { echo "$2  $dir/$1" | sha256sum --check --status 2>/dev/null; }

# Not curl's own --retry: curl 8.14.1 exits 0 when the retries run out.
download() {
  local try
  hash_ok "$1" "$2" && return # finished in an earlier run
  for try in 1 2 3; do
    ((try == 1)) || sleep "$try"
    curl -fL --no-progress-meter -C - -o "$dir/$1" "$BASE_URL/$1" && return
  done
  return 1
}

target="$dir/$BUILD-$variant"
if [[ ! -x "$target/llama-server" ]]; then
  mkdir -p "$dir"
  work="$target.tmp"
  rm -rf "$work" && mkdir "$work"
  pids=()
  for entry in "${files[@]}"; do
    read -r name sha <<<"$entry"
    echo "Downloading $name"
    download "$name" "$sha" &
    pids+=($!)
  done
  failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  ((failed == 0)) || { echo "error: a download failed. Run this again to resume it." >&2 && exit 1; }
  for entry in "${files[@]}"; do
    read -r name sha <<<"$entry"
    if ! hash_ok "$name" "$sha"; then
      rm -f "$dir/$name"
      echo "error: $name does not match its SHA-256 value. It was deleted; run this again." >&2
      exit 1
    fi
    tar -xzf "$dir/$name" -C "$work"
  done
  # The archives hold one folder each. Put the programs and libraries side by side,
  # because the programs look for their libraries in their own folder.
  mkdir "$work/out"
  find "$work" -path "$work/out" -prune -o \( -type f -o -type l \) -exec mv -t "$work/out" {} +
  [[ -f "$work/out/llama-server" ]] || { echo "error: no llama-server in the archive" >&2 && exit 1; }
  rm -rf "$target" && mv "$work/out" "$target"
  rm -rf "$work"
  for entry in "${files[@]}"; do rm -f "$dir/${entry%% *}"; done
fi

if ! version="$("$target/llama-server" --version 2>&1)"; then
  echo "error: llama-server does not start on this machine:" >&2
  echo "$version" >&2
  exit 1
fi
ln -sfn "$BUILD-$variant" "$dir/current"
echo "llama.cpp $BUILD ($variant) is ready in $dir/current"
