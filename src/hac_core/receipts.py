"""Verify job-local outputs against the snapshots registered in MLflow."""

import hashlib
import json
import os
import re
import stat
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def recording(path: Path):
    if not (job := os.getenv("HAC_LAB_RUN_DIR")):
        yield None
        return
    import fcntl  # Only set by Linux Slurm jobs.

    saved = Path(job) / "saved"
    if saved.is_symlink():
        raise ValueError("Unexpected symlink in lab storage.")
    saved.mkdir(mode=0o700, exist_ok=True)
    record = saved / (hashlib.sha256(os.fsencode(path)).hexdigest() + ".json")
    fd = os.open(record, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
            raise ValueError("Invalid artifact record.")
        # Serialize retries. An empty record after a failed upload blocks cleanup.
        fcntl.flock(fd, fcntl.LOCK_EX)
        stream.truncate(0)
        yield stream


def outputs_saved(repo: Path) -> bool:
    from .artifacts import _is_directory, _scan

    saved = repo.parent / "saved"
    outputs = repo / "outputs"
    try:
        known = set()
        if repo.is_symlink():
            return False
        if "saved" in {child.name for child in repo.parent.iterdir()}:
            if not _is_directory(saved):
                return False
            for record in saved.iterdir():
                if not re.fullmatch(r"[0-9a-f]{64}\.json", record.name) or _is_directory(record):
                    return False
                snapshot = json.loads(record.read_bytes())
                if not isinstance(snapshot, dict) or not snapshot:
                    return False
                known.update(snapshot.items())

        if "outputs" not in {child.name for child in repo.iterdir()}:
            return True
        if not _is_directory(outputs):
            return False
        # A separately saved file also covers its parent directories, never its siblings.
        for entry in reversed(list(_scan(outputs, outputs))):
            path = outputs / entry["path"]
            if (str(path), entry.get("sha256")) not in known:
                return False
            known.add((str(path.parent), None))
        return True
    except (OSError, TypeError, ValueError, RecursionError):
        return False
