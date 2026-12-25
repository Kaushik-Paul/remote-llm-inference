"""Download the files of one quantization, check their SHA-256 and optionally cache them.

    python3 scripts/download_model.py ALIAS [--quantization NAME] [--cache DIR]

Only the files named in the model config are downloaded. An interrupted download
continues where it stopped. A file gets its final name only after its hash was checked,
so a file that exists under that name is complete.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from model_config import ConfigError, ModelConfig, ModelFile, load_model

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "build" / "weights"
TOKEN_FILE = Path(__file__).resolve().parent.parent / "hf_token"
HUB_URL = os.environ.get("HF_ENDPOINT", "https://huggingface.co")
CHUNK = 64 * 1024 * 1024
BLOCK = 1024 * 1024
CONNECTIONS = 16  # measured on Colab with hashing: 8 gave 240 MB/s, 16 gave 277, 32 gave 264
TRIES = 4


class DownloadError(RuntimeError):
    pass


def hub_token() -> str:
    """The optional Hugging Face token: from the environment, or the file setup copies here."""
    token = os.environ.get("HF_TOKEN", "")
    if not token and TOKEN_FILE.is_file():
        token = TOKEN_FILE.read_text()
    return token.strip()


class Progress:
    """Print a line every few seconds. Colab output does not redraw lines well."""

    def __init__(self, label: str, total: int, done: int = 0, every: float = 5.0):
        self.label, self.total, self.done, self.every = label, total, done, every
        self.first = done
        self.started = self.printed = time.monotonic()
        self.lock = threading.Lock()

    def add(self, count: int) -> None:
        with self.lock:
            self.done += count
            now = time.monotonic()
            if now - self.printed >= self.every:
                self.printed = now
                speed = (self.done - self.first) / (now - self.started) / 1e6
                percent = 100 * self.done / self.total
                gb = f"{self.done / 1e9:.1f} of {self.total / 1e9:.1f} GB"
                print(f"  {self.label}: {percent:.0f}% ({gb}, {speed:.0f} MB/s)", flush=True)


def model_dir(config: ModelConfig, base: Path) -> Path:
    """Each model has its own folder, so switching back needs no new download."""
    return base / config.alias


def is_complete(path: Path, file: ModelFile) -> bool:
    return path.is_file() and path.stat().st_size == file.size


def _fetch_chunk(
    url: str, fd: int, start: int, end: int, progress: Progress, token: str = ""
) -> None:
    """Write bytes start..end-1 of the URL into the open file."""
    for attempt in range(1, TRIES + 1):
        position = start
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end - 1}"})
            if token:
                # Not passed on to the file server that Hugging Face redirects to.
                request.add_unredirected_header("Authorization", f"Bearer {token}")
            with urllib.request.urlopen(request, timeout=60) as response:
                if response.status != 206:
                    raise DownloadError(f"the server ignored the range request for {url}")
                while position < end and (block := response.read(min(BLOCK, end - position))):
                    os.pwrite(fd, block, position)
                    position += len(block)
                    progress.add(len(block))
            if position < end:
                raise OSError("the connection closed early")
            return
        except OSError as error:  # includes URLError, HTTPError and timeouts
            progress.add(start - position)
            permanent = isinstance(error, urllib.error.HTTPError) and error.code in (401, 403, 404)
            if permanent or attempt == TRIES:
                hint = ""
                if permanent and error.code in (401, 403):
                    hint = ". Check HF_TOKEN in .env" if token else ". It may need HF_TOKEN in .env"
                raise DownloadError(f"{url}: {error}{hint}") from error
            time.sleep(2**attempt)


def _hash_in_order(
    fd: int, chunks: list[tuple[int, int, int]], ready: list[threading.Event], stop: threading.Event
) -> str | None:
    """Hash the file while it is downloaded. Each chunk is read back once it is complete."""
    digest = hashlib.sha256()
    for index, start, end in chunks:
        ready[index].wait()
        while start < end:
            if stop.is_set():
                return None
            block = os.pread(fd, min(8 * BLOCK, end - start), start)
            if not block:
                return ""  # damaged: treated like a wrong hash
            digest.update(block)
            start += len(block)
    return digest.hexdigest()


def download(url: str, target: Path, file: ModelFile) -> None:
    """Download in parallel chunks into target.part, check the hash on the way and rename."""
    part = target.with_name(target.name + ".part")
    log = target.with_name(target.name + ".part.log")  # the chunks that are finished
    target.parent.mkdir(parents=True, exist_ok=True)

    header = f"{file.sha256} {CHUNK}"
    lines = log.read_text().splitlines() if log.exists() and part.exists() else []
    finished = {int(n) for n in lines[1:] if n.isdigit()} if lines[:1] == [header] else set()
    if not finished:
        part.unlink(missing_ok=True)
        log.write_text(header + "\n")

    chunks = [(i, s, min(s + CHUNK, file.size)) for i, s in enumerate(range(0, file.size, CHUNK))]
    done = sum(end - start for i, start, end in chunks if i in finished)
    if done:
        print(f"  continuing after {done / 1e9:.1f} GB")
    progress = Progress("download", file.size, done)
    ready = [threading.Event() for _ in chunks]
    for index in finished:
        ready[index].set()
    stop = threading.Event()
    token = hub_token()

    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        with log.open("a") as log_file, ThreadPoolExecutor(CONNECTIONS + 1) as pool:
            checksum = pool.submit(_hash_in_order, fd, chunks, ready, stop)

            def work(chunk: tuple[int, int, int]) -> None:
                index, start, end = chunk
                _fetch_chunk(url, fd, start, end, progress, token)
                with progress.lock:
                    log_file.write(f"{index}\n")
                    log_file.flush()
                ready[index].set()

            jobs = [pool.submit(work, chunk) for chunk in chunks if chunk[0] not in finished]
            try:
                for job in jobs:
                    job.result()
            except BaseException:
                stop.set()
                for event in ready:
                    event.set()
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            sha256 = checksum.result()
    finally:
        os.close(fd)

    if sha256 != file.sha256:
        part.unlink()
        log.unlink()
        raise DownloadError(f"{target.name} has the wrong SHA-256 value and was deleted")
    part.rename(target)
    log.unlink()


def copy_checked(source: Path, target: Path, file: ModelFile, label: str) -> bool:
    """Copy a file and check its hash on the way. Returns False if it does not match."""
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".copy")
    digest = hashlib.sha256()
    progress = Progress(label, file.size)
    with source.open("rb") as reader, part.open("wb") as writer:
        while block := reader.read(8 * BLOCK):
            digest.update(block)
            writer.write(block)
            progress.add(len(block))
    if digest.hexdigest() != file.sha256:
        part.unlink()
        return False
    part.replace(target)
    return True


def _same_file(config: ModelConfig, folder: Path, file: ModelFile) -> Path | None:
    """Find a finished file with the same content: quantizations can share a file."""
    for files in config.quantizations.values():
        for other in files:
            if other.sha256 == file.sha256 and is_complete(folder / other.path, other):
                return folder / other.path
    return None


def fetch_model(
    config: ModelConfig, quantization: str, weights: Path, cache: Path | None = None
) -> Path:
    """Make sure all files are in place and return the one llama-server must load."""
    if quantization not in config.quantizations:
        options = ", ".join(config.quantizations)
        raise ConfigError(f"{config.alias} has no {quantization!r}. Available: {options}")
    files = config.quantizations[quantization]
    folder = model_dir(config, weights)

    missing = [
        f
        for f in files
        if not is_complete(folder / f.path, f) and not _same_file(config, folder, f)
    ]
    needed = sum(f.size for f in missing)
    folder.mkdir(parents=True, exist_ok=True)
    started = sum(p.stat().st_blocks * 512 for p in folder.rglob("*.part"))
    free = shutil.disk_usage(folder).free
    if needed - started > free:
        raise DownloadError(f"{needed / 1e9:.1f} GB needed, but only {free / 1e9:.1f} GB is free")

    for number, file in enumerate(files, start=1):
        target = folder / file.path
        cached = model_dir(config, cache) / file.path if cache else None
        print(f"[{number}/{len(files)}] {file.path} ({file.size / 1e9:.2f} GB)", flush=True)
        if is_complete(target, file):
            print("  already here")
        elif same := _same_file(config, folder, file):
            target.parent.mkdir(parents=True, exist_ok=True)
            os.link(same, target)
            print(f"  same content as {same.name}, linked")
        elif (
            cached
            and is_complete(cached, file)
            and copy_checked(cached, target, file, "from cache")
        ):
            print("  copied from the cache")
            continue
        else:
            path = urllib.parse.quote(file.path)
            download(f"{HUB_URL}/{config.repo}/resolve/{config.revision}/{path}", target, file)
            print("  downloaded and checked")
            if cached and is_complete(cached, file):
                print("  the cached copy was damaged and will be replaced")
                cached.unlink()
        if cached and not is_complete(cached, file):
            free = shutil.disk_usage(cache).free
            if free < file.size:
                print(f"  not cached: only {free / 1e9:.1f} GB is free in {cache}")
            elif copy_checked(target, cached, file, "to cache"):
                print("  saved to the cache")
    return folder / files[0].path


def main() -> int:
    parser = argparse.ArgumentParser(description="Download the files of one model.")
    parser.add_argument("alias")
    parser.add_argument("--quantization", help="default: the first one in the config")
    parser.add_argument("--dir", type=Path, default=WEIGHTS_DIR, help="default: build/weights")
    parser.add_argument("--cache", type=Path, help="existing folder, such as one on Google Drive")
    parser.add_argument(
        "--without-gpu", action="store_true", help="download even if this machine has no GPU"
    )
    args = parser.parse_args()
    try:
        config = load_model(args.alias)
        if not args.without_gpu and not shutil.which("nvidia-smi"):
            raise DownloadError(
                "this machine has no NVIDIA GPU, so this is probably not where the model "
                "should go. Pass --without-gpu to download anyway"
            )
        if args.cache and not args.cache.is_dir():
            raise DownloadError(f"the cache folder {args.cache} does not exist. Is it mounted?")
        quantization = args.quantization or next(iter(config.quantizations))
        print(f"Ready: {fetch_model(config, quantization, args.dir, args.cache)}")
    except (ConfigError, DownloadError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
