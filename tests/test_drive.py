import json
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from googleapiclient.errors import HttpError
from googleapiclient.http import HttpRequest, MediaIoBaseUpload
from httplib2 import Response

from hac_core import drive

SHA256 = "a" * 64
ENTRY = {
    "id": "file_id",
    "size": "3",
    "mimeType": "application/octet-stream",
    "sha256Checksum": SHA256,
}
FOLDER = {"id": "dir_id", "mimeType": drive._FOLDER}


@pytest.fixture
def files(monkeypatch):
    files = Mock()
    build = Mock()
    build.return_value.files.return_value = files
    monkeypatch.setattr(drive, "build", build)
    monkeypatch.setattr(drive, "credentials", lambda remote: remote)
    files.get.return_value.execute.return_value = FOLDER | {"driveId": "shared"}
    return files


def test_probe(files):
    drive.probe("remote", "folder_id")
    assert files.get.call_args.kwargs["supportsAllDrives"] is True
    assert files.get.call_args.kwargs["fileId"] == "folder_id"


def test_invalid_ids(files, tmp_path):
    with pytest.raises(ValueError):
        drive.probe("remote", "folder,scope=drive")
    with pytest.raises(ValueError):
        drive.download("remote", "file/id", tmp_path / "target")
    assert not files.mock_calls


@pytest.mark.parametrize("size", [0, 3])
def test_upload_new_artifact(files, tmp_path, size):
    path = tmp_path / "artifact.bin"
    path.write_bytes(b"x" * size)
    entry = dict(ENTRY, size=str(size))
    files.list.return_value.execute.side_effect = [
        {"files": []},
        {"files": [FOLDER]},
        {"files": []},
        {"files": [entry]},
    ]
    request = Mock()
    request.execute.return_value = entry
    request.next_chunk.return_value = (None, entry)
    files.create.side_effect = [Mock(), request]

    assert drive.upload("remote", "folder_id", "o'clock\\logs", path, size, SHA256) == "file_id"
    folder, artifact = (call.kwargs for call in files.create.call_args_list)
    assert folder["body"] == {
        "name": "o'clock\\logs",
        "mimeType": drive._FOLDER,
        "parents": ["folder_id"],
    }
    assert artifact["body"] == {"name": "artifact.bin", "parents": ["dir_id"]}
    assert artifact["media_body"].resumable() == bool(size)
    assert request.next_chunk.called == bool(size)
    assert request.execute.called == (size == 0)
    query = files.list.call_args_list[0].kwargs
    assert query["driveId"] == "shared"
    assert query["corpora"] == "drive"
    assert "name = 'o\\'clock\\\\logs'" in query["q"]


@pytest.mark.parametrize(
    ("entries", "expected_id", "error"),
    [
        ([ENTRY], None, None),
        ([ENTRY], "file_id", None),
        ([ENTRY], "different", "Registered Drive file"),
        ([], "file_id", "Registered Drive file"),
        ([ENTRY, ENTRY], None, "Multiple Drive entries"),
        ([dict(ENTRY, size="1")], None, "metadata does not match"),
        ([dict(ENTRY, sha256Checksum="b" * 64)], None, "metadata does not match"),
        ([dict(ENTRY, id="")], None, "invalid entry ID"),
        ([dict(ENTRY, mimeType=drive._FOLDER)], None, "metadata does not match"),
    ],
)
def test_upload_existing_artifact(files, tmp_path, entries, expected_id, error):
    files.list.return_value.execute.side_effect = [{"files": [FOLDER]}, {"files": entries}]
    args = ("remote", "folder_id", "run", tmp_path / "artifact.bin", 3, SHA256)
    if error:
        with pytest.raises(OSError, match=error):
            drive.upload(*args, expected_id=expected_id)
    else:
        assert drive.upload(*args, expected_id=expected_id) == "file_id"
    files.create.assert_not_called()


def test_duplicate_on_next_page(files, tmp_path):
    files.list.return_value.execute.side_effect = [
        {"files": [FOLDER]},
        {"files": [ENTRY], "nextPageToken": "next"},
        {"files": [ENTRY]},
    ]
    with pytest.raises(OSError, match="Multiple Drive entries"):
        drive.upload("remote", "folder_id", "run", tmp_path / "artifact.bin", 3, SHA256)
    assert files.list.call_args.kwargs["pageToken"] == "next"
    files.create.assert_not_called()


def test_resumable_upload_queries_status_after_transport_error(monkeypatch):
    session = "https://example.com/session"
    http = Mock()
    http.request.side_effect = [
        (Response({"status": "200", "location": session}), b""),
        TimeoutError("secret"),
        (Response({"status": "200"}), json.dumps(ENTRY).encode()),
    ]
    media = MediaIoBaseUpload(BytesIO(b"xxx"), "application/octet-stream", resumable=True)
    request = HttpRequest(
        http,
        lambda response, body: json.loads(body),
        "https://example.com/upload",
        method="POST",
        resumable=media,
    )
    monkeypatch.setattr(drive.time, "sleep", Mock())
    assert drive._send_media(request) == ENTRY
    assert http.request.call_count == 3
    http.request.assert_called_with(
        session, "PUT", headers={"Content-Range": "bytes */3", "content-length": "0"}
    )


def test_download(files, tmp_path, monkeypatch):
    target = tmp_path / "artifact.tmp"

    def downloader(stream, request, **kwargs):
        stream.write(b"artifact")
        return Mock(next_chunk=Mock(return_value=(None, True)))

    monkeypatch.setattr(drive, "MediaIoBaseDownload", downloader)
    drive.download("remote", "file_id", target)
    assert target.read_bytes() == b"artifact"
    files.get_media.assert_called_once_with(fileId="file_id", supportsAllDrives=True)
    with pytest.raises(FileExistsError):
        drive.download("remote", "file_id", target)
    assert target.read_bytes() == b"artifact"


def test_download_removes_partial_output_and_hides_response(files, tmp_path, monkeypatch):
    target = tmp_path / "artifact.tmp"
    error = HttpError(SimpleNamespace(status=403, reason="secret"), b"secret", uri="secret")

    def downloader(stream, request, **kwargs):
        stream.write(b"partial")
        return Mock(next_chunk=Mock(side_effect=error))

    monkeypatch.setattr(drive, "MediaIoBaseDownload", downloader)
    with pytest.raises(OSError, match="HTTP 403") as caught:
        drive.download("remote", "file_id", target)
    assert "secret" not in str(caught.value)
    assert caught.value.__suppress_context__
    assert not target.exists()
