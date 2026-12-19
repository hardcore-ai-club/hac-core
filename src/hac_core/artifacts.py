"""Store one verified Drive reference per file or directory in MLflow."""

import hashlib
import json
import os
import re
import stat
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

import mlflow

from . import drive, receipts
from .tracking import configure

_PREFIX = "hac.drive.v1."
_DIRECTORY = "hac.drive.directory.v1."
_MANIFEST = ".hac-manifest.json"
_CREDENTIALS = {
    "kaggle.json",
    "drive.json",
    "service-account.json",
    "application_default_credentials.json",
    "id_rsa",
    "id_ed25519",
    "id_ecdsa",
    "id_dsa",
}


def _credential(name: str) -> bool:
    name = name.casefold()
    return (
        name in _CREDENTIALS
        or bool(re.fullmatch(r"(credentials|client_secret|service-account).*\.json", name))
        or name.startswith(
            ("access_token", "rclone.conf", "credentials.", "credentials-", "credentials_")
        )
        or name.endswith((".pem", ".key", ".p12", ".pfx"))
    )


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
        or _credential(name)
    ):
        raise ValueError("Expected a portable filename without hidden or credential files.")


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _get_run(client: mlflow.MlflowClient, run_id: str):
    if not isinstance(run_id, str) or not re.fullmatch("[0-9a-f]{32}", run_id):
        raise ValueError("Expected a 32-character MLflow run ID.")
    run = client.get_run(run_id)
    if run.info.lifecycle_stage != "active":
        raise ValueError("The MLflow run has been deleted.")
    return run


def _validate_file(entry: dict) -> None:
    if (
        not isinstance(entry, dict)
        or not isinstance(entry.get("file_id"), str)
        or not re.fullmatch("[A-Za-z0-9_-]+", entry["file_id"])
        or type(entry.get("size_bytes")) is not int
        or entry["size_bytes"] < 0
        or not isinstance(entry.get("sha256"), str)
        or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])
    ):
        raise ValueError("Invalid Drive reference.")


def _references(run) -> list[dict]:
    files = {}
    for key, value in run.data.tags.items():
        if not key.startswith((_PREFIX, _DIRECTORY)):
            continue
        entry = json.loads(value)
        _validate_file(entry)
        folder = entry.get("type") == "directory"
        if key != (_DIRECTORY if folder else _PREFIX) + entry["file_id"]:
            raise ValueError("Drive reference does not match its MLflow tag.")
        if folder and (
            type(entry.get("manifest_bytes")) is not int or entry["manifest_bytes"] <= 0
        ):
            raise ValueError("Invalid Drive manifest size.")
        if folder or "experiment" in entry:
            _validate_name(entry.get("experiment"))
        name = entry.get("name")
        _validate_name(name)
        if name.casefold() in files:
            raise ValueError("Multiple Drive references have the same filename.")
        files[name.casefold()] = entry
    return [files[key] for key in sorted(files)]


def list_artifacts(run_id: str) -> list[dict]:
    """List Drive references without contacting Google Drive."""
    configure()
    return _references(_get_run(mlflow.MlflowClient(), run_id))


def _is_directory(path: Path) -> bool:
    info = path.lstat()
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT or not (
        stat.S_ISDIR(info.st_mode) or stat.S_ISREG(info.st_mode)
    ):
        raise ValueError("Artifacts cannot contain symlinks, junctions or special files.")
    return stat.S_ISDIR(info.st_mode)


def _scan(root: Path, directory: Path):
    names = set()
    for child in sorted(directory.iterdir(), key=lambda p: p.name):
        _validate_name(child.name)
        if child.name.casefold() in names:
            raise ValueError("Artifact names must be unique ignoring case.")
        names.add(child.name.casefold())
        relative = child.relative_to(root).as_posix()
        if _is_directory(child):
            yield {"path": relative, "type": "directory"}
            yield from _scan(root, child)
        else:
            yield {"path": relative, "size_bytes": child.stat().st_size, "sha256": _digest(child)}


def _download(remote: str, entry: dict, path: Path) -> None:
    drive.download(remote, entry["file_id"], path)
    size = entry["manifest_bytes"] if entry.get("type") == "directory" else entry["size_bytes"]
    if path.stat().st_size != size or _digest(path) != entry["sha256"]:
        raise OSError("Drive artifact size or SHA-256 mismatch. Check the source and retry.")


def _read_manifest(remote: str, ref: dict, path: Path) -> list[dict]:
    _download(remote, ref, path)
    manifest = json.loads(path.read_bytes())
    path.unlink()
    if (
        not isinstance(manifest, dict)
        or manifest.get("name") != ref["name"]
        or not isinstance(manifest.get("entries"), list)
    ):
        raise ValueError("Invalid Drive manifest.")

    # Each parent must already exist with identical spelling, even on case-insensitive disks.
    directories = {""}
    seen = set()
    total = 0
    for entry in manifest["entries"]:
        if (
            not isinstance(entry, dict)
            or not entry.get("path")
            or not isinstance(entry["path"], str)
        ):
            raise ValueError("Invalid Drive manifest entry.")
        relative = entry["path"]
        parent, _, name = relative.rpartition("/")
        _validate_name(name)
        if relative.startswith("/") or parent not in directories or relative.casefold() in seen:
            raise ValueError("Invalid or duplicate Drive manifest path.")
        seen.add(relative.casefold())
        if entry.get("type") == "directory" and set(entry) == {"path", "type"}:
            directories.add(relative)
        elif set(entry) == {"path", "file_id", "size_bytes", "sha256"}:
            _validate_file(entry)
            total += entry["size_bytes"]
        else:
            raise ValueError("Invalid Drive manifest entry.")
    if total != ref["size_bytes"]:
        raise ValueError("Drive manifest total size mismatch.")
    return manifest["entries"]


def _save_directory(settings, base: str, path: Path, existing: dict | None) -> tuple[dict, list]:
    entries = list(_scan(path, path))
    manifest = {"name": path.name, "entries": entries}
    # The retry path depends on the local snapshot, before Drive assigns file IDs.
    tree_hash = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    directory = f"{base}/{tree_hash}"
    with TemporaryDirectory() as tmp:
        marker = Path(tmp).resolve() / _MANIFEST
        expected = {}
        if existing:
            previous = _read_manifest(settings.remote, existing, marker)
            for item in previous:
                if "file_id" in item:
                    expected[item["path"]] = item.pop("file_id")
            if previous != entries:
                raise FileExistsError("This run already has a different directory with that name.")
        for item in entries:
            if "sha256" not in item:
                continue
            source = path / item["path"]
            parent = source.parent.relative_to(path.parent).as_posix()
            item["file_id"] = drive.upload(
                settings.remote,
                settings.folder_id,
                f"{directory}/{parent}",
                source,
                item["size_bytes"],
                item["sha256"],
                expected_id=expected.get(item["path"]),
            )
        marker.write_bytes(json.dumps(manifest, sort_keys=True).encode())
        size, digest = marker.stat().st_size, _digest(marker)
        file_id = drive.upload(
            settings.remote,
            settings.folder_id,
            directory,
            marker,
            size,
            digest,
            expected_id=existing["file_id"] if existing else None,
        )
    return {
        "type": "directory",
        "file_id": file_id,
        "sha256": digest,
        "manifest_bytes": size,
        "size_bytes": sum(item.get("size_bytes", 0) for item in entries),
    }, [{"path": ""}, *entries]


def save_artifact(path: str | Path, *, run_id: str | None = None) -> dict:
    """Upload a file or directory and register it only after all transfers succeed."""
    path = Path(path)
    _validate_name(path.name)
    # Normalizing '..' lexically, which can select a different file after a symlink.
    path = path.parent.resolve(strict=True) / path.name
    with receipts.recording(path) as record:
        reference, entries = _save(path, run_id)
        if record:
            # Use only the verified upload snapshot, never a later scan.
            json.dump({str(path / item["path"]): item.get("sha256") for item in entries}, record)
        return reference


def _save(path: Path, run_id: str | None):
    folder = _is_directory(path)
    if run_id is None:
        run = mlflow.active_run()
        if run is None:
            raise ValueError("Start a run or pass run_id.")
        run_id = run.info.run_id

    settings = configure()
    if not settings.folder_id:
        raise ValueError("Set HAC_DRIVE_FOLDER_ID to the shared folder ID.")
    client = mlflow.MlflowClient()
    run = _get_run(client, run_id)
    references = _references(run)
    existing = next((r for r in references if r["name"].casefold() == path.name.casefold()), None)
    if existing and (
        existing["name"] != path.name or (existing.get("type") == "directory") != folder
    ):
        raise FileExistsError("This run already has a different artifact with that name.")

    # Legacy file tags omit the experiment and point directly below the shared root.
    if existing:
        experiment = existing.get("experiment")
    else:
        experiment = client.get_experiment(run.info.experiment_id).name
        _validate_name(experiment)
    base = f"{experiment}/{run_id}" if experiment else run_id
    if folder:
        reference, entries = _save_directory(settings, base, path, existing)
    else:
        size, digest = path.stat().st_size, _digest(path)
        if existing and (existing["size_bytes"], existing["sha256"]) != (size, digest):
            raise FileExistsError("This run already has a different file with that name.")
        file_id = drive.upload(
            settings.remote,
            settings.folder_id,
            f"{base}/{digest}",
            path,
            size,
            digest,
            expected_id=existing["file_id"] if existing else None,
        )
        reference = {"file_id": file_id, "size_bytes": size, "sha256": digest}
        entries = [{"path": "", "sha256": digest}]
    if not existing:
        _register(client, run_id, reference, path, experiment, folder)
    return existing or reference, entries


def _register(client, run_id, reference, path, experiment, folder):
    file_id = reference["file_id"]
    reference.update(
        name=path.name, experiment=experiment, url=f"https://drive.google.com/open?id={file_id}"
    )
    prefix = _DIRECTORY if folder else _PREFIX
    try:
        client.set_tag(
            run_id, prefix + file_id, json.dumps(reference, ensure_ascii=False), synchronous=True
        )
    except Exception as exc:
        raise RuntimeError(
            f"Drive upload verified, MLflow registration unconfirmed. Retry hac save {run_id} "
            "with the same file."
        ) from exc


def fetch_artifacts(run_id: str, destination: str | Path, *, name: str | None = None) -> Path:
    """Verify one or all Drive files before publishing a new local directory."""
    out = Path(destination)
    if os.path.lexists(out):
        raise FileExistsError("Choose a destination directory that does not exist.")
    settings = configure()
    files = _references(_get_run(mlflow.MlflowClient(), run_id))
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
            if ref.get("type") != "directory":
                _download(settings.remote, ref, path)
                continue
            entries = _read_manifest(settings.remote, ref, Path(tmp) / _MANIFEST)
            path.mkdir()
            for item in entries:
                target = path / item["path"]
                if item.get("type") == "directory":
                    target.mkdir()
                else:
                    _download(settings.remote, item, target)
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
