#!/usr/bin/env python3
"""
Copy finished ComfyUI outputs from the local output folder to a global volume.

ComfyUI writes videos to local disk: an MP4 muxer seeks back to patch headers,
and in-place edits are what object storage does worst. This loop copies a file
over only once it has stopped changing, never deletes anything, and re-copies a
file whose size on the global volume differs (a copy cut short by a pod stop).

Usage: sync_outputs.py <local_output_dir> <global_output_dir> [--once]
"""

from __future__ import annotations

import shutil
import sys
import time
from pathlib import Path

SETTLE_SECONDS = 15  # a file untouched this long is treated as finished
INTERVAL_SECONDS = 20


def sync_once(src: Path, dst: Path, now: float | None = None) -> list[Path]:
    now = time.time() if now is None else now
    copied = []
    for f in sorted(src.rglob("*")):
        if not f.is_file() or f.name.startswith("."):
            continue
        st = f.stat()
        if now - st.st_mtime < SETTLE_SECONDS:
            continue
        target = dst / f.relative_to(src)
        try:
            if target.exists() and target.stat().st_size == st.st_size:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Plain byte copy: copy2/copystat would try chmod, which a global volume refuses.
            with open(f, "rb") as fsrc, open(target, "wb") as fdst:
                shutil.copyfileobj(fsrc, fdst, length=16 * 1024 * 1024)
            copied.append(target)
        except OSError as exc:
            print(f"[h3] WARN output sync: {f.name}: {exc}", file=sys.stderr, flush=True)
    return copied


def main(argv: list[str]) -> int:
    once = "--once" in argv
    argv = [a for a in argv if a != "--once"]
    if len(argv) != 2:
        print(__doc__)
        return 1
    src, dst = Path(argv[0]), Path(argv[1])
    src.mkdir(parents=True, exist_ok=True)
    dst.mkdir(parents=True, exist_ok=True)
    while True:
        for target in sync_once(src, dst):
            print(f"[h3] saved to global volume: {target}", flush=True)
        if once:
            return 0
        time.sleep(INTERVAL_SECONDS)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
