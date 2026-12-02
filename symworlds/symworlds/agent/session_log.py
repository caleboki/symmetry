"""Exclusive, append only session journal with torn tail recovery."""
import fcntl
import json
import os
from contextlib import contextmanager
from pathlib import Path


def session_path(root, model, tag, world, setup, seed):
    parts = [model, tag, world, setup]
    if tag not in ("calibration", "pilot") or any(
            not p or p in (".", "..") or "/" in p or "\\" in p for p in parts):
        raise ValueError("Invalid session path")
    return Path(root).joinpath(*parts, f"seed{seed}.jsonl")


@contextmanager
def journal(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        events = []
        for line in stream:
            if not line.endswith(b"\n"):
                stream.truncate(stream.tell() - len(line))
                break
            events.append(json.loads(line))

        def append(kind, data):
            event = {"kind": kind, "data": data}
            stream.write((json.dumps(event, allow_nan=False) + "\n").encode())
            stream.flush()
            os.fsync(stream.fileno())
            events.append(event)

        yield events, append
