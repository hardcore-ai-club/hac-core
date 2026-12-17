"""Collect experiment metadata for MLflow runs."""

import getpass
import os
import platform
import subprocess
from importlib import metadata


def _command(*args: str) -> str | None:
    try:
        return subprocess.run(
            args,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            errors="replace",
            check=True,
            timeout=1,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def collect_tags(user: str | None = None) -> dict[str, str]:
    """Return MLflow tags for the current process and its working tree.

    Optional tags are omitted when their values are unavailable.
    """
    if user is None:
        try:
            user = getpass.getuser()
        except (OSError, KeyError, ImportError):
            user = "unknown"

    environment = "local"
    if os.environ.get("SLURM_JOB_ID"):
        environment = "slurm"
    elif os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU"):
        environment = "colab"

    tags = {
        "mlflow.user": user,
        "hac.os": platform.system(),
        "hac.arch": platform.machine(),
        "hac.python.version": platform.python_version(),
        "hac.environment": environment,
    }
    for distribution in ("hac-core", "mlflow"):
        try:
            tags[f"hac.{distribution}.version"] = metadata.version(distribution)
        except metadata.PackageNotFoundError:
            if distribution == "mlflow":
                try:
                    tags["hac.mlflow.version"] = metadata.version("mlflow-skinny")
                except metadata.PackageNotFoundError:
                    pass

    gpu_names = _command("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
    if gpu_names:
        tags["hac.gpu.name"] = ", ".join(gpu_names.splitlines())

    git = ("git", "--no-optional-locks")
    commit = _command(*git, "rev-parse", "--verify", "HEAD")
    if commit:
        tags["hac.git.commit"] = commit
        tags["mlflow.source.git.commit"] = commit
    branch = _command(*git, "symbolic-ref", "--quiet", "--short", "HEAD")
    if branch:
        tags["hac.git.branch"] = branch
    status = _command(*git, "status", "--porcelain", "--untracked-files=normal")
    if status is not None:
        tags["hac.git.dirty"] = "true" if status else "false"
    return tags
