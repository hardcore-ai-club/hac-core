import json
import os
import shutil
import subprocess

import pytest

from hac_core import drive

SHA256 = "a" * 64
ENTRY = {
    "Name": "artifact.bin",
    "Size": 42,
    "IsDir": False,
    "ID": "file_id",
    "Hashes": {"sha256": SHA256},
}


@pytest.fixture
def rclone(monkeypatch):
    calls = []
    responses = [[{"name": "remote", "type": "drive"}]]

    def run(argv, **kwargs):
        assert argv[:3] == ["rclone", "--ask-password=false", "--interactive=false"]
        assert kwargs["stdin"] == subprocess.DEVNULL
        assert kwargs["capture_output"]
        assert argv[3] == "--local-encoding=Slash,Ctl,Del,Dot"
        calls.append((argv[4:], kwargs["timeout"]))
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        if isinstance(response, int):
            return subprocess.CompletedProcess(argv, response, "", "secret")
        return subprocess.CompletedProcess(argv, 0, json.dumps(response), "")

    monkeypatch.setattr(drive.subprocess, "run", run)
    return calls, responses


@pytest.mark.skipif(not shutil.which("rclone"), reason="Requires the rclone executable")
def test_local_transfer_keeps_literal_paths(tmp_path, monkeypatch):
    for key in tuple(os.environ):
        if key.startswith("RCLONE_"):
            monkeypatch.delenv(key)
    monkeypatch.setenv("RCLONE_CONFIG", os.devnull)
    source = tmp_path / "‛"
    source.write_bytes(b"weights")
    sibling = tmp_path / "‛‛"
    sibling.mkdir()
    (sibling / ".env").write_bytes(b"dummy")
    dest = tmp_path / "out" / "␁"
    drive._run("copyto", "--immutable", "--checksum", "--", str(source), str(dest))
    assert dest.read_bytes() == b"weights"


def test_probe(rclone):
    calls, responses = rclone
    responses.append([])
    drive.probe("remote", "folder_id")
    assert calls[0][0] == ["listremotes", "--json"]
    assert calls[1][0] == ["lsjson", "--", "remote,root_folder_id=folder_id:"]


def test_invalid_names(rclone):
    calls, _ = rclone
    with pytest.raises(ValueError):
        drive.check_remote("remote:")
    with pytest.raises(ValueError):
        drive.probe("remote", "folder,scope=drive")
    assert not calls


def test_non_drive_remote(rclone):
    _, responses = rclone
    responses[:] = [[{"name": "remote", "type": "local"}]]
    with pytest.raises(ValueError, match="Google Drive"):
        drive.check_remote("remote")


def test_upload_new_artifact(rclone, tmp_path):
    calls, responses = rclone
    responses.extend([3, 0, [ENTRY]])
    path = tmp_path / "artifact.bin"
    path.touch()
    relative = f"example/run/{SHA256}"
    assert drive.upload("remote", "folder_id", relative, path, 42, SHA256) == "file_id"
    directory = f"remote,root_folder_id=folder_id:{relative}"
    assert calls[1][0] == calls[3][0] == ["lsjson", "--hash-type", "SHA-256", "--", directory]
    assert calls[2][0] == [
        "copyto",
        "--immutable",
        "--checksum",
        "--",
        str(path),
        f"{directory}/{path.name}",
    ]
    assert calls[2][1] > calls[1][1]


def test_upload_existing_artifact(rclone, tmp_path):
    calls, responses = rclone
    responses.append([ENTRY])
    assert (
        drive.upload("remote", "folder_id", "run", tmp_path / ENTRY["Name"], 42, SHA256)
        == "file_id"
    )
    assert len(calls) == 2


@pytest.mark.parametrize("entries", [[], [ENTRY]])
def test_registered_file_must_still_match(rclone, tmp_path, entries):
    calls, responses = rclone
    responses.append(entries)
    with pytest.raises(OSError, match="Registered Drive file"):
        drive.upload(
            "remote",
            "folder_id",
            "run",
            tmp_path / ENTRY["Name"],
            42,
            SHA256,
            expected_id="different",
        )
    assert len(calls) == 2


@pytest.mark.parametrize(
    "entries",
    [
        [ENTRY, ENTRY],
        [dict(ENTRY, Size=1)],
        [dict(ENTRY, Hashes={})],
        [dict(ENTRY, Hashes={"sha256": "b" * 64})],
        [dict(ENTRY, ID="")],
        [dict(ENTRY, IsDir=True)],
    ],
)
def test_upload_rejects_conflicts(rclone, tmp_path, entries):
    calls, responses = rclone
    responses.append(entries)
    with pytest.raises(OSError):
        drive.upload("remote", "folder_id", "run", tmp_path / ENTRY["Name"], 42, SHA256)
    assert len(calls) == 2


def test_upload_verifies_remote_after_copy(rclone, tmp_path):
    _, responses = rclone
    responses.extend([[], 0, [dict(ENTRY, Hashes={})]])
    (tmp_path / ENTRY["Name"]).touch()
    with pytest.raises(OSError, match="metadata does not match"):
        drive.upload("remote", "folder_id", "run", tmp_path / ENTRY["Name"], 42, SHA256)


def test_download(rclone, tmp_path):
    calls, responses = rclone
    responses.append(0)
    target = tmp_path / "artifact.tmp"
    drive.download("remote", "file_id", target)
    assert calls[0][0] == ["listremotes", "--json"]
    assert calls[1][0] == ["backend", "copyid", "--", "remote:", "file_id", str(target)]
    assert calls[1][1] > calls[0][1]


def test_download_rejects_existing_target(rclone, tmp_path):
    calls, _ = rclone
    target = tmp_path / "artifact.tmp"
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        drive.download("remote", "file_id", target)
    assert target.read_bytes() == b"existing"
    assert len(calls) == 1


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (3, "exit 3"),
        (FileNotFoundError("secret"), "Install rclone"),
        (subprocess.TimeoutExpired(["secret"], 120, stderr="secret"), "timed out"),
    ],
)
def test_probe_errors_hide_rclone_diagnostics(rclone, response, message):
    _, responses = rclone
    responses.append(response)
    with pytest.raises(OSError, match=message) as error:
        drive.probe("remote", "folder_id")
    assert "secret" not in str(error.value)
    assert error.value.__suppress_context__ or error.value.__context__ is None
