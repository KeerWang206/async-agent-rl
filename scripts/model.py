"""Fetch an immutable Qwen snapshot, with resumable byte ranges and LFS checks."""

import argparse
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.request
from pathlib import Path


def fetch(url):
    with urllib.request.urlopen(url, timeout=45) as f:
        return json.load(f)


def download(model, rev):
    dest = Path("models") / model.split("/")[-1]
    dest.mkdir(parents=True, exist_ok=True)
    base = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    manifest = fetch(f"{base}/api/models/{model}/revision/{rev}?blobs=true")
    rev = manifest["sha"]
    files = [
        x
        for x in manifest["siblings"]
        if x["rfilename"].endswith((".json", ".safetensors", ".txt"))
        or x["rfilename"] == "LICENSE"
    ]
    for entry in files:
        filename = entry["rfilename"]
        if "/" in filename or "\\" in filename:
            continue
        path = dest / filename
        size = entry["size"]
        if not path.is_file() or path.stat().st_size != size:
            part = path.with_suffix(path.suffix + ".part")
            if not part.exists() or part.stat().st_size != size:
                with part.open("wb") as dst:
                    dst.truncate(size)
                for marker in dest.glob(filename + ".ok.*"):
                    marker.unlink()
            chunk_size = 32 * 1024**2

            def one(
                start, filename=filename, chunk_size=chunk_size, size=size, part=part
            ):
                marker = dest / f"{filename}.ok.{start}"
                if marker.exists():
                    return
                end = min(start + chunk_size, size) - 1
                for attempt in range(6):
                    try:
                        url = f"{base}/{model}/resolve/{rev}/{filename}?download=true&part={start}&retry={attempt}"
                        req = urllib.request.Request(
                            url, headers={"Range": f"bytes={start}-{end}"}
                        )
                        with urllib.request.urlopen(req, timeout=150) as response:
                            if (
                                size > chunk_size
                                and response.headers.get("Content-Range")
                                != f"bytes {start}-{end}/{size}"
                            ):
                                raise ValueError("unexpected Range response")
                            data = response.read(end - start + 2)
                        if len(data) != end - start + 1:
                            raise ValueError("short read")
                        with part.open("r+b") as fp:
                            fp.seek(start)
                            fp.write(data)
                        marker.touch()
                        return
                    except Exception as exc:
                        print("retry", filename, start, exc, flush=True)
                        if attempt == 5:
                            raise
                        time.sleep(2**attempt)

            with concurrent.futures.ThreadPoolExecutor(6) as pool:
                list(pool.map(one, range(0, size, chunk_size)))
            part.replace(path)
            for marker in dest.glob(filename + ".ok.*"):
                marker.unlink()
        if entry.get("lfs"):
            with path.open("rb") as f:
                if (
                    hashlib.file_digest(f, "sha256").hexdigest()
                    != entry["lfs"]["sha256"]
                ):
                    raise ValueError(f"checksum mismatch for {path}")
        print("ok", filename, size, flush=True)
    (dest / "REVISION").write_text(rev + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--revision")
    args = parser.parse_args()
    pinned = {
        "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    }
    download(args.model, args.revision or pinned[args.model])
