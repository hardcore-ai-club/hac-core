"""Transfer artifacts through an rclone Google Drive remote."""

import json
import re
import subprocess
from pathlib import Path

_TRANSFER_TIMEOUT = 24 * 60 * 60
_DRIVE_ID = re.compile(r"[A-Za-z0-9_-]+")


def _run(
    command: str,
    *args: str,
    timeout: int = 120,
    missing_directory_ok: bool = False,
) -> str:
    try:
        result = subprocess.run(
            # Match rclone's Standard encoding so it never translates local path components.
            [
                "rclone",
                "--ask-password=false",
                "--interactive=false",
                "--local-encoding=Slash,Ctl,Del,Dot",
                command,
                *args,
            ],
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except FileNotFoundError:
        raise OSError("Install rclone and make it available on PATH.") from None
    except subprocess.TimeoutExpired:
        raise OSError(
            f"rclone {command} timed out. Check the Drive connection and retry."
        ) from None
    except OSError:
        raise OSError("Could not start rclone. Check its installation and permissions.") from None
    if missing_directory_ok and result.returncode == 3:
        return "[]"
    if result.returncode:
        raise OSError(
            f"rclone {command} failed (exit {result.returncode}). "
            "Check the rclone configuration and Drive permissions."
        )
    return result.stdout


def _objects(output: str) -> list[dict]:
    try:
        entries = json.loads(output)
    except ValueError:
        raise OSError("Invalid JSON from rclone. Check your rclone version.") from None
    if not isinstance(entries, list) or any(not isinstance(entry, dict) for entry in entries):
        raise OSError("Unexpected JSON from rclone. Check your rclone version.")
    return entries


def check_remote(remote: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", remote):
        raise ValueError(
            "Expected an rclone remote name using letters, digits, hyphens or underscores."
        )
    remotes = _objects(_run("listremotes", "--json"))
    if not any(item.get("name") == remote and item.get("type") == "drive" for item in remotes):
        raise ValueError("Configure a Google Drive remote with rclone config.")


def _root(remote: str, folder_id: str) -> str:
    if not _DRIVE_ID.fullmatch(folder_id):
        raise ValueError(
            "Expected a Drive folder ID using letters, digits, hyphens or underscores."
        )
    check_remote(remote)
    return f"{remote},root_folder_id={folder_id}:"


def probe(remote: str, folder_id: str) -> None:
    _objects(_run("lsjson", "--", _root(remote, folder_id)))


def _artifact_id(directory: str, name: str, size: int, sha256: str) -> str | None:
    entries = _objects(
        _run("lsjson", "--hash-type", "SHA-256", "--", directory, missing_directory_ok=True)
    )
    matches = [entry for entry in entries if entry.get("Name") == name]
    if not matches:
        return None
    if len(matches) > 1:
        raise OSError(
            "Multiple Drive entries share the artifact name. Resolve the duplicate entries."
        )
    entry = matches[0]
    file_id = entry.get("ID")
    hashes = entry.get("Hashes")
    if (
        entry.get("IsDir") is not False
        or type(entry.get("Size")) is not int
        or entry["Size"] != size
        or not isinstance(hashes, dict)
        or hashes.get("sha256") != sha256
        or not isinstance(file_id, str)
        or not _DRIVE_ID.fullmatch(file_id)
    ):
        raise OSError(
            "Drive artifact metadata does not match. Check the file ID, size and SHA-256."
        )
    return file_id


def upload(
    remote: str,
    folder_id: str,
    directory: str,
    path: Path,
    size: int,
    sha256: str,
    *,
    expected_id: str | None = None,
) -> str:
    directory = _root(remote, folder_id) + directory
    file_id = _artifact_id(directory, path.name, size, sha256)
    if expected_id is not None and file_id != expected_id:
        raise OSError("Registered Drive file is missing or has a different ID. Check the folder.")
    if file_id is not None:
        return file_id
    # A directory passed to copyto would upload its entire unvalidated subtree.
    if not path.is_file() or path.resolve(strict=True) != path:
        raise ValueError("The upload source changed or became a symlink.")
    _run(
        "copyto",
        "--immutable",
        "--checksum",
        "--",
        str(path.absolute()),
        f"{directory}/{path.name}",
        timeout=_TRANSFER_TIMEOUT,
    )
    file_id = _artifact_id(directory, path.name, size, sha256)
    if file_id is None:
        raise OSError("Uploaded artifact is missing from the Drive listing. Retry the upload.")
    return file_id


def download(remote: str, file_id: str, target: Path) -> None:
    check_remote(remote)
    if target.exists() or target.is_symlink():
        raise FileExistsError("Choose a new temporary file path for the download.")
    _run(
        "backend",
        "copyid",
        "--",
        f"{remote}:",
        file_id,
        str(target.absolute()),
        timeout=_TRANSFER_TIMEOUT,
    )
