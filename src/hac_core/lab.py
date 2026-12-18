"""Submit independent Slurm checkouts and reclaim successful runs."""

import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import time
from pathlib import Path


def _directory(*parts: str, create: bool = True) -> Path:
    path = Path.home()
    for part in (".local", "share", "hac-lab", *parts):
        path /= part
        if path.is_symlink():
            raise ValueError("Unexpected symlink in lab storage.")
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
    return path


def _repo_id() -> str:
    value = os.getenv("GITHUB_REPOSITORY_ID", "")
    if not re.fullmatch("[0-9]+", value):
        raise ValueError("Invalid repository ID.")
    return value


def _run(*command: str, cwd: Path, batch: str | None = None) -> str:
    # Keep runner credentials and Git configuration out of child processes.
    source = Path.cwd()
    env = {
        "HOME": str(Path.home()),
        "PATH": os.pathsep.join(
            p
            for p in os.get_exec_path()
            if os.path.isabs(p) and not Path(p).resolve().is_relative_to(source)
        ),
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_ALLOW_PROTOCOL": "file",
    }
    if not env["PATH"]:
        raise RuntimeError("No trusted executable search path.")
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            env=env,
            input=batch,
            capture_output=True,
            text=True,
            check=True,
            timeout=15 if command[0] == "sacct" else None,
            umask=0o077,
        ).stdout
    except (OSError, UnicodeError, subprocess.SubprocessError):
        raise RuntimeError(f"{command[0]} failed.") from None


def _job_id(output: str) -> str | None:
    match = re.fullmatch(r"([1-9][0-9]*)(?:;[A-Za-z0-9_.-]+)?\n?", output)
    return match[1] if match else None


def _command(script: str, repo: Path) -> list[str]:
    if script == "@dataset":
        return ["hac", "dataset", "download"]
    path = Path(script)
    if (
        path.is_absolute()
        or path.suffix != ".py"
        or ".." in path.parts
        or not (repo / path).resolve().is_relative_to(repo)
        or not (repo / path).is_file()
    ):
        raise ValueError("Expected a Python script within the checkout.")
    return ["python", "--", str(path)]


def submit() -> None:
    repo_id = _repo_id()
    experiment = os.getenv("GITHUB_REPOSITORY", "").split("/")[-1]
    sha = os.getenv("COMMIT_SHA", "").lower()
    user = os.getenv("HAC_USER", "")
    script = os.getenv("PYTHON_SCRIPT", "")
    if not user or experiment in (".", "..") or not re.fullmatch("[a-zA-Z0-9_.-]+", experiment):
        raise ValueError("Invalid experiment or missing HAC_USER.")
    git = ("git", "-c", "core.hooksPath=/dev/null")
    source = Path.cwd()
    if (
        not re.fullmatch("[a-f0-9]{40}", sha)
        or _run(*git, "rev-parse", "HEAD", cwd=source).strip() != sha
    ):
        raise ValueError("COMMIT_SHA must match HEAD.")
    try:
        args = json.loads(os.getenv("ARGS_JSON", ""))
    except (ValueError, RecursionError):
        args = None
    if not isinstance(args, list) or any(not isinstance(a, str) or "\0" in a for a in args):
        raise ValueError("Expected a JSON array of strings without NUL bytes.")
    _command(script, source)
    runs = _directory("runs", repo_id)
    try:
        cleanup()
    except (ValueError, RuntimeError, OSError):
        print("::warning::Skipped cleanup")

    suffix = secrets.token_hex(4)
    folder = runs / f"run.{suffix}"
    folder.mkdir(mode=0o700)
    print(f"Run directory: {folder}", flush=True)
    name = f"hac-{repo_id}-{suffix}"
    repo = folder / "repo"
    _run(*git, "clone", "--no-local", "--no-checkout", "--", ".", str(repo), cwd=source)
    _run(*git, "checkout", "--detach", sha, cwd=repo)
    command = _command(script, repo)
    data = repo / "data"
    out = repo / "outputs"
    if data.is_symlink() or out.is_symlink() or os.path.lexists(out / ".saved"):
        raise ValueError("Unsafe data or outputs path in checkout.")
    data.mkdir(mode=0o700, exist_ok=True)
    for kind in ("raw", "external", "processed", "features"):
        (data / kind).symlink_to(_directory("data", experiment, kind))

    home = Path.home()
    batch = f"""#!/bin/bash
set -eu
umask 077
export HOME={shlex.quote(str(home))} HAC_EXPERIMENT={experiment} HAC_USER={shlex.quote(user)}
export HAC_LAB_RUN_DIR={shlex.quote(str(folder))}
export PATH="$HOME/.local/bin:/usr/local/bin:/usr/bin:/bin"
export UV_CACHE_DIR="$HOME/.cache/hac-lab/uv" HF_HOME="$HOME/.cache/hac-lab/huggingface"
export PYTHONUNBUFFERED=1
exec uv run --locked {shlex.join(command + args)}
"""
    result = _run(
        "sbatch",
        "--parsable",
        f"--job-name={name}",
        "--qos=background",
        "--gres=gpu:1",
        "--cpus-per-task=12",
        "--mem=32G",
        "--export=NIL",
        f"--chdir={repo}",
        f"--output={folder / 'slurm.log'}",
        cwd=home,
        batch=batch,
    )
    job = _job_id(result)
    if not job:
        raise RuntimeError("Unknown Slurm job ID. Check the queue before resubmitting.")
    with (folder / "job_id").open("x") as marker:
        marker.write(result)
    message = f"Submitted Slurm job {job} ({name})"
    print(message)
    if summary := os.getenv("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as stream:
            print(message, file=stream)


def _reclaim(folder: Path) -> None:
    from .receipts import outputs_saved

    repo = folder / "repo"
    saved = folder / "saved"
    if (
        repo.is_symlink()
        or (repo / "outputs").is_symlink()
        or (folder / "slurm.log").is_symlink()
        or saved.is_symlink()
    ):
        return
    if repo.is_dir():
        if outputs_saved(repo):
            shutil.rmtree(repo)
            if saved.is_dir():
                for record in saved.iterdir():
                    if (
                        re.fullmatch(r"[a-f0-9]{64}\.json", record.name)
                        and not record.is_symlink()
                        and record.is_file()
                    ):
                        record.unlink()
                if not any(saved.iterdir()):
                    saved.rmdir()
    elif time.time() - folder.stat().st_mtime > 7 * 86400:
        files = list(folder.iterdir())
        if all(
            p.name in {"job_id", "slurm.log"} and not p.is_symlink() and p.is_file() for p in files
        ):
            for path in files:
                path.unlink()
            folder.rmdir()


def cleanup() -> None:
    import pwd

    repo_id = _repo_id()
    runs = _directory("runs", repo_id, create=False)
    jobs: dict[str, Path | None] = {}
    for folder in runs.glob("run.*"):
        marker = folder / "job_id"
        if (
            not re.fullmatch(r"run\.[a-zA-Z0-9]{8}", folder.name)
            or folder.is_symlink()
            or marker.is_symlink()
            or not marker.is_file()
        ):
            continue
        job = _job_id(marker.read_bytes().decode("ascii", "replace"))
        if job:
            jobs[job] = None if job in jobs else folder

    ids = [job for job, folder in jobs.items() if folder]
    if not ids:
        return
    try:
        owner = pwd.getpwuid(os.getuid()).pw_name
    except KeyError:
        raise RuntimeError("Cannot determine Slurm account.") from None
    for start in range(0, len(ids), 200):
        group = ids[start : start + 200]
        history = _run(
            "sacct",
            "-X",
            "-nP",
            "--duplicates",
            "-u",
            owner,
            "-j",
            ",".join(group),
            "-o",
            "JobIDRaw,JobName%64,State%40,ExitCode",
            cwd=Path.home(),
        )
        rows: dict[str, list[str] | None] = {}
        for line in history.splitlines():
            job, *fields = line.split("|")
            if len(fields) != 3:
                raise RuntimeError("Invalid Slurm accounting response.")
            rows[job] = None if job in rows else fields
        for job in group:
            folder = jobs[job]
            if folder and rows.get(job) == [f"hac-{repo_id}-{folder.name[4:]}", "COMPLETED", "0:0"]:
                _reclaim(folder)
