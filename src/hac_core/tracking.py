"""Configure the standard MLflow client and start tagged runs."""

import os
from pathlib import Path
from typing import NamedTuple
from urllib.parse import urlsplit

import mlflow
from dotenv import dotenv_values

from .auth import bind_access
from .console import ConsoleRun
from .metadata import collect_tags, experiment_name


class Settings(NamedTuple):
    user: str | None
    remote: str
    folder_id: str


def _read_env():
    path = Path.home() / ".config" / "hac-core" / ".env"
    return dotenv_values(path, interpolate=False) if path.is_file() else {}


def configure() -> Settings:
    """Load the user's connection settings for hac-core and native MLflow calls."""
    return _configure(_read_env())


def _configure(values) -> Settings:
    env = _connection(values)
    mlflow.set_tracking_uri(env["MLFLOW_TRACKING_URI"])
    return Settings(env["HAC_USER"] or None, env["HAC_RCLONE_REMOTE"], env["HAC_DRIVE_FOLDER_ID"])


def colab_env() -> dict[str, str]:
    env = _connection(_read_env())
    env.pop("HAC_RCLONE_REMOTE")
    if not all(env.values()):
        raise ValueError("Colab --hac requires Cloudflare Access, HAC_USER and Drive settings.")
    return env


def _connection(values) -> dict[str, str]:
    def value(key: str, default: str = "") -> str:
        return os.getenv(key, values.get(key) or default)

    uri = value("MLFLOW_TRACKING_URI")
    try:
        parsed = urlsplit(uri)
        port = parsed.port
    except ValueError:
        raise ValueError("Invalid MLFLOW_TRACKING_URI host or port.") from None
    if not uri.startswith("sqlite:///") and (
        parsed.scheme not in ("https", "http")
        or not parsed.hostname
        or parsed.username is not None
        or parsed.query
        or parsed.fragment
        or "\\" in uri
        or any(c.isspace() for c in uri)
        or port == 0
    ):
        raise ValueError("Set MLFLOW_TRACKING_URI to a server URL without credentials or query.")
    if mlflow.active_run() is not None and mlflow.get_tracking_uri() != uri:
        raise ValueError("Cannot change MLFLOW_TRACKING_URI during an active run.")

    # Treat the server and both credentials as a unit across configuration sources.
    keys = ("CF_ACCESS_CLIENT_ID", "CF_ACCESS_CLIENT_SECRET")
    source = os.environ if any(key in os.environ for key in keys) else values
    client_id, secret = (source.get(key) or "" for key in keys)
    if (client_id or secret) and not (
        client_id and secret and source.get("MLFLOW_TRACKING_URI") == uri
    ):
        raise ValueError("Set MLFLOW_TRACKING_URI and both CF_ACCESS credentials together.")
    bind_access(uri, client_id, secret)
    return {
        "MLFLOW_TRACKING_URI": uri,
        "CF_ACCESS_CLIENT_ID": client_id,
        "CF_ACCESS_CLIENT_SECRET": secret,
        "HAC_USER": value("HAC_USER"),
        "HAC_RCLONE_REMOTE": value("HAC_RCLONE_REMOTE", "gdrive"),
        "HAC_DRIVE_FOLDER_ID": value("HAC_DRIVE_FOLDER_ID"),
    }


def start_run(
    experiment: str | None = None,
    run_name: str | None = None,
    *,
    tags: dict[str, str] | None = None,
    capture_logs: bool = True,
) -> mlflow.ActiveRun:
    """Start a tagged MLflow run. In a with block, save console output on exit by default."""
    values = _read_env()
    settings = _configure(values)
    if mlflow.active_run() is not None or os.getenv("MLFLOW_RUN_ID"):
        raise ValueError("Use mlflow.start_run directly to resume a run or start a nested run.")
    mlflow.set_experiment(experiment_name() if experiment is None else experiment)
    metadata = collect_tags(settings.user)
    # Override MLflow defaults which can include private URLs and absolute script paths.
    metadata.update({"mlflow.source.git.repoURL": "", "mlflow.source.name": "hac-core"})
    run = mlflow.start_run(run_name=run_name, tags=metadata | (tags or {}))
    return ConsoleRun(run, values) if capture_logs else run
