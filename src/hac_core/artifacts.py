"""Store only validated Drive references in MLflow, one tag per file."""

import hashlib
import json
import os
import re
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from . import drive
from .tracking import configure

_PREFIX = "hac.drive.v1."
_CREDENTIALS = {
    "kaggle.json",
    "service-account.json",
    "application_default_credentials.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
}


def _validate_name(name: str) -> None:
    if (
        not isinstance(name, str)
        or not name
        or name.startswith(".")
        or name.endswith((" ", "."))
        or not name.isprintable()
        or re.search(r'[<>:"/\\|?*]', name)
        or re.fullmatch(
            r"con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[1-9¹²³]",
            name.partition(".")[0].rstrip().casefold(),
        )
        or name.casefold() in _CREDENTIALS
        or name.casefold().startswith(
            ("rclone.conf", "credentials.", "credentials-", "credentials_")
        )
        or name.casefold().endswith((".pem", ".key", ".p12", ".pfx"))
    ):
        raise ValueError("Expected a portable filename without hidden or credential files.")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _references(client: mlflow.MlflowClient, run_id: str) -> list[dict]:
    if not isinstance(run_id, str) or not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("Expected a 32-character MLflow run ID.")
    run = client.get_run(run_id)
    if run.info.lifecycle_stage != "active":
        raise ValueError("The MLflow run has been deleted.")
    files = {}
    for key, value in run.data.tags.items():
        if not key.startswith(_PREFIX):
            continue
        file_id = key.removeprefix(_PREFIX)
        entry = json.loads(value)
        if (
            not isinstance(entry, dict)
            or not re.fullmatch("[A-Za-z0-9_-]+", file_id)
            or entry.get("file_id") != file_id
            or type(entry.get("size_bytes")) is not int
            or entry["size_bytes"] < 0
            or not isinstance(entry.get("sha256"), str)
            or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
        ):
            raise ValueError("Invalid Drive reference in MLflow.")
        name = entry.get("name")
        _validate_name(name)
        if name.casefold() in files:
            raise ValueError("Multiple Drive references have the same filename.")
        files[name.casefold()] = entry
    return [files[key] for key in sorted(files)]


def list_artifacts(run_id: str) -> list[dict]:
    """List Drive references without contacting Google Drive."""
    configure()
    return _references(mlflow.MlflowClient(), run_id)


def save_artifact(path: str | Path, *, run_id: str | None = None) -> dict:
    """Upload one file from this machine and register it on an existing run."""
    path = Path(path)
    _validate_name(path.name)
    # rclone cleans '..' lexically, which can select a different file after a symlink.
    path = path.parent.resolve(strict=True) / path.name
    if path.is_symlink() or not path.is_file():
        raise ValueError("Choose a regular file, not a symlink or directory.")
    if run_id is None:
        run = mlflow.active_run()
        if run is None:
            raise ValueError("Start a run or pass run_id.")
        run_id = run.info.run_id

    settings = configure()
    if not settings.folder_id:
        raise ValueError("Set HAC_DRIVE_FOLDER_ID to the shared folder ID.")
    client = mlflow.MlflowClient()
    references = _references(client, run_id)
    size = path.stat().st_size
    digest = _digest(path)
    existing = next((r for r in references if r["name"].casefold() == path.name.casefold()), None)
    if existing and (existing["name"], existing["size_bytes"], existing["sha256"]) != (
        path.name,
        size,
        digest,
    ):
        raise FileExistsError("This run already has a different artifact with that name.")

    file_id = drive.upload(
        settings.remote,
        settings.folder_id,
        run_id,
        path,
        size,
        digest,
        expected_id=existing["file_id"] if existing else None,
    )
    if existing:
        return existing
    reference = {
        "name": path.name,
        "file_id": file_id,
        "size_bytes": size,
        "sha256": digest,
        "url": f"https://drive.google.com/open?id={file_id}",
    }
    try:
        client.set_tag(
            run_id, _PREFIX + file_id, json.dumps(reference, ensure_ascii=False), synchronous=True
        )
    except Exception as exc:
        raise RuntimeError(
            f"Drive upload verified, MLflow registration unconfirmed. Retry hac save {run_id} "
            "with the same file."
        ) from exc
    return reference


def fetch_artifacts(run_id: str, destination: str | Path, *, name: str | None = None) -> Path:
    """Verify one or all Drive files before publishing a new local directory."""
    out = Path(destination)
    if os.path.lexists(out):
        raise FileExistsError("Choose a destination directory that does not exist.")
    settings = configure()
    files = _references(mlflow.MlflowClient(), run_id)
    if name is not None:
        _validate_name(name)
        files = [ref for ref in files if ref["name"] == name]
    if not files:
        raise ValueError("No matching Drive artifacts on this run.")

    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent.resolve(strict=True), prefix=".hac-") as tmp:
        stage = Path(tmp) / "files"
        stage.mkdir(mode=0o700)
        for ref in files:
            path = stage / ref["name"]
            drive.download(settings.remote, ref["file_id"], path)
            if path.stat().st_size != ref["size_bytes"] or _digest(path) != ref["sha256"]:
                raise OSError(
                    "Drive artifact size or SHA-256 mismatch. Check the source and retry."
                )
        # POSIX rename may replace an empty directory. Reserve it exclusively first.
        if os.name == "posix":
            out.mkdir(mode=0o700)
        try:
            stage.rename(out)
        except OSError:
            if os.name == "posix":
                with suppress(OSError):
                    out.rmdir()
            raise
    return out
