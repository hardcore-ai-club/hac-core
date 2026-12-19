"""Transfer artifacts through Google Drive API v3."""

import re
import time
from contextlib import contextmanager
from pathlib import Path

from google.auth.exceptions import GoogleAuthError, TransportError
from googleapiclient.discovery import build
from googleapiclient.errors import Error, HttpError
from googleapiclient.http import MediaFileUpload, MediaIoBaseDownload
from httplib2 import HttpLib2Error

from .drive_auth import credentials

_DRIVE_ID = re.compile(r"[A-Za-z0-9_-]+")
_FOLDER = "application/vnd.google-apps.folder"
_FIELDS = "id,mimeType,size,sha256Checksum"
_CHUNK_SIZE = 8 * 1024 * 1024
_RETRIES = 3


class _DriveError(OSError):
    pass


@contextmanager
def _drive_errors():
    try:
        yield
    except _DriveError:
        raise
    except (Error, GoogleAuthError, HttpLib2Error, OSError) as error:
        status = f" (HTTP {error.resp.status})" if isinstance(error, HttpError) else ""
        raise OSError(
            f"Google Drive request failed{status}. Check the connection and Drive permissions."
        ) from None


def check_remote(remote: str) -> None:
    credentials(remote)


def _files(remote: str):
    auth = credentials(remote)
    with _drive_errors():
        return build("drive", "v3", credentials=auth, cache_discovery=False).files()


def _validate_id(value: str, kind: str) -> None:
    if not _DRIVE_ID.fullmatch(value):
        raise ValueError(
            f"Expected a Drive {kind} ID using letters, digits, hyphens or underscores."
        )


def _folder(files, folder_id: str) -> dict:
    metadata = files.get(
        fileId=folder_id, fields="mimeType,trashed,driveId", supportsAllDrives=True
    ).execute(num_retries=_RETRIES)
    if metadata.get("mimeType") != _FOLDER or metadata.get("trashed"):
        raise ValueError("Expected an accessible Google Drive folder.")
    return metadata


def probe(remote: str, folder_id: str) -> None:
    _validate_id(folder_id, "folder")
    files = _files(remote)
    with _drive_errors():
        _folder(files, folder_id)


def _lookup(files, parent: str, name: str, scope: dict) -> dict | None:
    literal = name.replace("\\", "\\\\").replace("'", "\\'")
    page_token = None
    match = None
    while True:
        page = files.list(
            q=f"'{parent}' in parents and name = '{literal}' and trashed = false",
            fields=f"nextPageToken,incompleteSearch,files({_FIELDS})",
            pageToken=page_token,
            supportsAllDrives=True,
            includeItemsFromAllDrives=True,
            **scope,
        ).execute(num_retries=_RETRIES)
        if page.get("incompleteSearch"):
            raise _DriveError("Google Drive returned an incomplete listing. Retry the upload.")
        for item in page.get("files", []):
            if match is not None:
                raise _DriveError(
                    "Multiple Drive entries share the same name. Resolve the duplicates."
                )
            match = item
        page_token = page.get("nextPageToken")
        if not page_token:
            return match


def _entry_id(entry: dict) -> str:
    file_id = entry.get("id")
    if not isinstance(file_id, str) or not _DRIVE_ID.fullmatch(file_id):
        raise _DriveError("Drive returned an invalid entry ID.")
    return file_id


def _artifact_id(entry: dict, size: int, sha256: str) -> str:
    if (
        entry.get("mimeType", "").startswith("application/vnd.google-apps.")
        or entry.get("size") != str(size)
        or entry.get("sha256Checksum") != sha256
    ):
        raise _DriveError("Drive artifact metadata does not match. Check the size and SHA-256.")
    return _entry_id(entry)


def _send_media(request):
    failures = 0
    while True:
        try:
            _, response = request.next_chunk()
        except (HttpError, HttpLib2Error, TransportError, OSError) as error:
            if isinstance(error, HttpError) and not (
                error.resp.status in {408, 429} or 500 <= error.resp.status < 600
            ):
                raise
            if failures == _RETRIES:
                raise
            failures += 1
            time.sleep(2 ** (failures - 1))
        else:
            failures = 0
            if response is not None:
                return response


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
    _validate_id(folder_id, "folder")
    components = directory.split("/")
    if any(part in {"", ".", ".."} for part in components):
        raise ValueError("Expected a relative Drive artifact directory.")
    files = _files(remote)
    with _drive_errors():
        root = _folder(files, folder_id)
        scope = {"corpora": "drive", "driveId": root["driveId"]} if root.get("driveId") else {}
        parent = folder_id
        for name in components:
            entry = _lookup(files, parent, name, scope)
            if entry is None:
                if expected_id is not None:
                    raise _DriveError("Registered Drive file is missing or has a different ID.")
                files.create(
                    body={"name": name, "mimeType": _FOLDER, "parents": [parent]},
                    fields="id",
                    supportsAllDrives=True,
                ).execute()
                entry = _lookup(files, parent, name, scope)
            if entry is None or entry.get("mimeType") != _FOLDER:
                raise _DriveError("Drive artifact directory is missing or is not a folder.")
            parent = _entry_id(entry)
        entry = _lookup(files, parent, path.name, scope)
        if expected_id is not None and (entry is None or entry.get("id") != expected_id):
            raise _DriveError("Registered Drive file is missing or has a different ID.")
        if entry is not None:
            return _artifact_id(entry, size, sha256)
        if not path.is_file() or path.resolve(strict=True) != path or path.stat().st_size != size:
            raise ValueError("The upload source changed or became a symlink.")
        media = MediaFileUpload(
            str(path),
            mimetype="application/octet-stream",
            chunksize=_CHUNK_SIZE,
            resumable=size > 0,
        )
        with media.stream():
            request = files.create(
                body={"name": path.name, "parents": [parent]},
                media_body=media,
                fields=_FIELDS,
                supportsAllDrives=True,
            )
            created = _send_media(request) if size else request.execute()
        file_id = _artifact_id(created, size, sha256)
        entry = _lookup(files, parent, path.name, scope)
        if entry is None or _artifact_id(entry, size, sha256) != file_id:
            raise _DriveError(
                "Uploaded artifact is missing or has a different ID. Check the folder."
            )
        return file_id


def download(remote: str, file_id: str, target: Path) -> None:
    _validate_id(file_id, "file")
    if target.exists() or target.is_symlink():
        raise FileExistsError("Choose a new temporary file path for the download.")
    files = _files(remote)
    stream = target.open("xb")
    try:
        with stream, _drive_errors():
            request = files.get_media(fileId=file_id, supportsAllDrives=True)
            downloader = MediaIoBaseDownload(stream, request, chunksize=_CHUNK_SIZE)
            done = False
            while not done:
                _, done = downloader.next_chunk(num_retries=_RETRIES)
    except BaseException:
        target.unlink(missing_ok=True)
        raise
