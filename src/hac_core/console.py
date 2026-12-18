"""Bounded, best-effort console capture for MLflow run contexts."""

import os
import re
import sys
import traceback
import warnings
from contextlib import suppress
from threading import Lock

import mlflow

_LIMIT = 1024 * 1024
_REDACTED = "[REDACTED]"
_SENSITIVE = {"CF_ACCESS_CLIENT_ID", "HAC_DRIVE_FOLDER_ID", "MLFLOW_TRACKING_URI", "KAGGLE_KEY"}
# Include quoted dictionary keys, HTTP headers and rclone's JSON token line.
_CREDENTIAL = re.compile(
    r"""(?ix)
    (?: (?:authorization|cookie|client[-_]id|token|secret|password|signature|
            api[-_]?key|kaggle[-_]key|private[-_]key|secret[-_]access[-_]key)
        ["']?[^\S\r\n]*[:=] | KGAT_ | \bbearer\s+ | https?://[^\s/]+@ )
    [^\r\n]*"""
)


def _secrets(values):
    return {
        value
        for key, value in values.items()
        if value
        and (
            key in _SENSITIVE
            or key.endswith(("_TOKEN", "_SECRET", "_PASSWORD", "_API_KEY", "_ACCESS_KEY"))
        )
    }


def _warn(message):
    # Even -W error must not replace a training exception.
    with suppress(Exception):
        warnings.warn(message, RuntimeWarning, stacklevel=3)


class _Tail:
    """Keep recent bytes, trimming in batches even for many tiny writes."""

    def __init__(self):
        self.data = bytearray()
        self.lock = Lock()

    def write(self, text):
        with self.lock:
            if self.data is None:
                return
            # Bound the allocation even for a single very large write.
            self.data.extend(text[-(_LIMIT + 1) :].encode("utf-8", errors="replace"))
            if len(self.data) > 2 * _LIMIT:
                del self.data[: -(_LIMIT + 1)]

    def finish(self, secrets):
        with self.lock:
            data, self.data = self.data, None
        if len(data) > _LIMIT:
            # Drop a cut line rather than leaking a partial credential.
            recent = data[-(_LIMIT + 1) :]
            boundary = re.search(rb"\r\n?|\n", recent)
            data = b"[... earlier output truncated ...]\n"
            if boundary:
                data += recent[boundary.end() :]
        text = data.decode("utf-8")
        text = _CREDENTIAL.sub(_REDACTED, text)
        for secret in sorted(secrets, key=len, reverse=True):
            text = text.replace(secret, _REDACTED if len(secret) >= len(_REDACTED) else "*")
        return text


class _Tee:
    def __init__(self, stream, tail):
        self.stream = stream
        self.tail = tail

    def write(self, text):
        written = self.stream.write(text)
        self.tail.write(text)
        return written

    def writelines(self, lines):
        for line in lines:
            self.write(line)

    def __getattr__(self, name):
        return getattr(self.stream, name)


class ConsoleRun(mlflow.ActiveRun):
    """Keep immediate start and manual end_run semantics. Only tee inside 'with'."""

    # Keep redaction data out of vars(run) and the MLflow run returned by __enter__.
    __slots__ = ("_secrets", "_uri")

    def __init__(self, run, values):
        super().__init__(run)
        self._run = run
        self._uri = mlflow.get_tracking_uri()
        self._secrets = _secrets(values)

    def __reduce__(self):
        # A serialized run must never contain the redaction values or buffered output.
        return mlflow.ActiveRun, (self._run,)

    def __enter__(self):
        self._secrets.update(_secrets(os.environ))
        self._tail = _Tail()
        self._stdout, self._stderr = sys.stdout, sys.stderr
        if self._stdout is not None:
            sys.stdout = _Tee(self._stdout, self._tail)
        if self._stderr is not None:
            sys.stderr = _Tee(self._stderr, self._tail)
        return self._run

    def __exit__(self, exc_type, exc, tb):
        sys.stdout, sys.stderr = self._stdout, self._stderr
        try:
            if exc_type is not None:
                self._tail.write("\n")
                traceback.print_exception(exc_type, exc, tb, file=self._tail)
            text = self._tail.finish(self._secrets | _secrets(os.environ))
            if mlflow.get_tracking_uri() != self._uri:
                raise ValueError("Tracking server changed during the run.")
            mlflow.log_text(text, "logs/console.log", run_id=self.info.run_id)
        except Exception:  # noqa: BLE001 - artifact backends can raise arbitrary exceptions
            # Upload errors can include credentials.
            _warn("Could not save logs/console.log to MLflow.")
        finally:
            self._secrets.clear()
        try:
            return self._run.__exit__(exc_type, exc, tb)
        except Exception:
            if exc_type is None:
                raise
            _warn("Could not mark the MLflow run as failed.")
            return False
