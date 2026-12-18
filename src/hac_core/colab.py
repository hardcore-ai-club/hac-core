"""Run a committed experiment on a temporary Google Colab runtime."""

import argparse
import configparser
import io
import json
import os
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path

from . import metadata, tracking
from .artifacts import _credential


@contextmanager
def defer_interrupts():
    # Colab must finish registering the session before stop can find it.
    previous = signal.pthread_sigmask(
        signal.SIG_BLOCK, {signal.SIGHUP, signal.SIGINT, signal.SIGTERM}
    )
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


def command(argv, label, *, capture=False, check=True, **kwargs):
    try:
        result = subprocess.run(
            argv, stdout=subprocess.PIPE if capture else None, check=False, **kwargs
        )
    except (OSError, subprocess.SubprocessError):
        raise RuntimeError(f"{label} could not start") from None
    if check and result.returncode:
        raise RuntimeError(f"{label} failed (exit {result.returncode})")
    return result


def credentials():
    env = tracking.colab_env()
    remote = env["HAC_RCLONE_REMOTE"]
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", remote):
        raise ValueError("Invalid HAC_RCLONE_REMOTE")
    config = command(
        ["rclone", "config", "show", remote, "--ask-password=false"],
        "Reading rclone configuration",
        capture=True,
        stderr=subprocess.DEVNULL,
        text=True,
    ).stdout
    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(config)
    except configparser.Error:
        raise ValueError("Invalid rclone configuration") from None
    parser.defaults().clear()
    if not parser.has_section(remote):
        raise ValueError("Configure a Google Drive OAuth remote in rclone")
    selected = parser[remote]
    if selected.get("type") != "drive" or not selected.get("token"):
        raise ValueError("Configure a Google Drive OAuth remote in rclone")
    filtered = configparser.ConfigParser(interpolation=None)
    filtered[remote] = {
        key: selected[key]
        for key in ("type", "token", "client_id", "client_secret", "team_drive")
        if key in selected
    }
    output = io.StringIO()
    filtered.write(output)
    return {"env": env, "rclone": output.getvalue()}


def project_archive(commit, script):
    archive = command(
        [
            "git",
            "archive",
            "--format=tar.gz",
            "--prefix=project/",
            commit,
            "--",
            ":(exclude)references",
        ],
        "Archiving Git HEAD",
        capture=True,
        stderr=subprocess.DEVNULL,
    ).stdout
    found = False
    try:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            for entry in tar:
                path = Path(entry.name)
                if (
                    path.parts[:1] != ("project",)
                    or ".." in path.parts
                    or _credential(path.name)
                    or path.name.casefold() in {".env", ".kaggle", ".ssh"}
                    or (path.name.casefold().startswith(".env.") and path.name != ".env.example")
                    or not (entry.isfile() or entry.isdir())
                ):
                    raise ValueError("Git archive contains an unsafe path or file type")
                found |= entry.isfile() and path == Path("project", script)
    except (tarfile.TarError, EOFError):
        raise ValueError("Could not read Git archive") from None
    if not found:
        raise ValueError("Python script must be a regular file included in the Git archive")
    return archive


def run(args: argparse.Namespace) -> int:
    if not hasattr(signal, "pthread_sigmask"):
        raise RuntimeError("Use Google Colab CLI from Linux or WSL")
    script = args.script
    if script.is_absolute() or ".." in script.parts or script.suffix != ".py":
        raise ValueError("Expected a relative Python script path")
    commit, prefix = command(
        ["git", "rev-parse", "HEAD", "--show-prefix"],
        "Reading Git HEAD",
        capture=True,
        stderr=subprocess.DEVNULL,
        text=True,
    ).stdout.split("\n", 1)
    if prefix.strip() or not re.fullmatch(r"(?:[0-9a-f]{40}|[0-9a-f]{64})", commit):
        raise ValueError("Run Colab from the Git repository root")
    archive = project_archive(commit, script)
    payload = credentials() if args.hac else {}
    if args.data is not None:
        from .datasets import CONFIG, select_data, short_token

        config = command(
            ["git", "show", f"{commit}:{CONFIG}"],
            "Reading the committed dataset configuration",
            capture=True,
            stderr=subprocess.DEVNULL,
            encoding="utf-8",
        ).stdout
        select_data(config, args.data)
        payload.update(data=args.data, kaggle_token=short_token())
    payload.update(
        experiment=metadata.experiment_name(), commit=commit, argv=[script.as_posix(), *args.args]
    )
    stdin = json.dumps(payload).encode()
    bootstrap = Path(__file__).with_name("_colab_run.py").read_text(encoding="utf-8")
    name = "hac-" + uuid.uuid4().hex[:12]
    cli = ["colab", "--auth", args.auth]
    gpu = ["--gpu", args.gpu] if args.gpu else []
    with tempfile.TemporaryDirectory() as tmp:
        key = str(Path(tmp) / "key")
        command(
            ["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", key],
            "Generating temporary SSH key",
        )
        ssh = [*cli, "ssh", "-s", name, "-i", key, "--"]
        # Colab's SSH proxy runs python -m locally. Never import from the checkout.
        local_env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
        local_env["PYTHONSAFEPATH"] = "1"
        local_env.pop("PYTHONPATH", None)
        transport = {"cwd": tmp, "env": local_env}
        print(f"session={name} commit={commit}", flush=True)
        handlers = {
            sig: signal.signal(sig, signal.default_int_handler)
            for sig in (signal.SIGHUP, signal.SIGTERM)
        }
        try:
            try:
                with defer_interrupts():
                    command(
                        [*cli, "new", "-s", name, *gpu],
                        "Starting Colab",
                        start_new_session=True,
                        **transport,
                    )
                command(
                    [*ssh, "tar", "xzf", "-"], "Uploading Git archive", input=archive, **transport
                )
                result = command(
                    [*ssh, "python3", "-c", bootstrap],
                    "Running Colab",
                    input=stdin,
                    check=False,
                    **transport,
                )
            finally:
                stop = None
                try:
                    with defer_interrupts():
                        stop = command(
                            [*cli, "stop", "-s", name],
                            "Stopping Colab",
                            check=False,
                            start_new_session=True,
                            **transport,
                        )
                except RuntimeError:
                    pass
                finally:
                    if stop is None or stop.returncode:
                        print(
                            f"Check colab sessions and stop {name} if still running.",
                            file=sys.stderr,
                        )
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)
        return result.returncode or (stop.returncode if stop is not None else 1)
