import json
import os
import subprocess
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import requests

from hac_core.cli import main

TOKEN = "test-only-token"
GROUP = {"groupSlug": "hardcore-ai-club", "role": "READER"}
META = {"id": "member/features", "title": "Features", "licenses": [{"name": "other"}]}


@pytest.fixture
def dataset(isolated, monkeypatch, tmp_path):
    folder = tmp_path / "images"
    folder.mkdir()
    (folder / "dataset-metadata.json").write_text(json.dumps(META))
    (folder / "train.csv").write_bytes(b"x\n1")
    monkeypatch.setenv("KAGGLE_API_TOKEN", TOKEN)
    monkeypatch.setenv("KAGGLE_API_V1_TOKEN", "another-identity")
    monkeypatch.setenv("KAGGLE_USERNAME", "another-user")
    monkeypatch.setenv("KAGGLE_KEY", "another-key")
    monkeypatch.delenv("KAGGLE_API_ENVIRONMENT", raising=False)
    state = SimpleNamespace(
        username="member",
        calls=[],
        info={
            "datasetId": 100,
            "datasetSlug": "features",
            "ownerUser": "member",
            "isPrivate": True,
            "title": META["title"],
            "licenses": META["licenses"],
            "description": "keep me",
            "subtitle": "also keep me",
            "keywords": ["example"],
            "data": [{"name": "train.csv", "description": "training"}],
            "userSpecifiedSources": "source",
            "expectedUpdateFrequency": "monthly",
            "collaborators": [
                {"username": "writer", "role": "WRITER"},
                {"groupSlug": "other", "role": "READER"},
            ],
        },
        persist=True,
        upload=Mock(
            return_value=subprocess.CompletedProcess(
                [], 0, b"Your private Dataset is being created."
            )
        ),
    )
    monkeypatch.setattr(subprocess, "run", state.upload)

    # Exercise the real SDK's wire format without contacting Kaggle.
    def send(session, request, **kwargs):
        assert request.headers["Authorization"] == "Bearer " + TOKEN
        if not request.url.startswith("https://api.kaggle.com/"):
            pytest.fail("Unexpected API host")
        body = json.loads(request.body)
        method = request.url.split("/")[-1]
        state.calls.append(method)
        if method == "IntrospectToken":
            reply = {"active": True, "username": state.username}
        elif method == "GetDatasetMetadata":
            assert body == {"ownerSlug": "member", "datasetSlug": "features"}
            if getattr(state, "processing", False):
                state.processing = False
                reply = {"errorMessage": "processing"}
            else:
                reply = {"info": state.info}
        elif method == "UpdateDatasetMetadata":
            state.update = body["settings"]
            if state.persist:
                state.info.update(body["settings"])
            reply = {}
        else:
            pytest.fail(method)
        response = requests.Response()
        response.status_code = 200
        response.headers["Content-Type"] = "application/json"
        response._content = json.dumps(reply).encode()
        return response

    monkeypatch.setattr(requests.Session, "send", send)
    return state


def run(*args):
    return main(["dataset", "upload", "images", *args])


def test_create_preserves_metadata(dataset, capsys):
    original = dataset.info.copy()
    assert run() == 0
    cli = dataset.upload.call_args
    argv = cli.args[0]
    assert argv[:3] == ["kaggle", "datasets", "create"]
    assert argv[-3:] == ["-t", "-r", "zip"]
    assert "--public" not in argv and TOKEN not in str(argv)
    env = cli.kwargs["env"]
    assert env["KAGGLE_API_TOKEN"] == TOKEN
    assert not {"KAGGLE_API_V1_TOKEN", "KAGGLE_KEY", "KAGGLE_USERNAME"} & env.keys()
    assert env["HOME"] == env["USERPROFILE"] == env["KAGGLE_CONFIG_DIR"] == cli.kwargs["cwd"]
    assert dataset.calls == [
        "IntrospectToken",
        "GetDatasetMetadata",
        "UpdateDatasetMetadata",
        "GetDatasetMetadata",
    ]
    for key in ("datasetId", "datasetSlug", "ownerUser"):
        del original[key]
    assert dataset.update == {**original, "collaborators": [*original["collaborators"], GROUP]}
    assert TOKEN not in "".join(capsys.readouterr())


@pytest.mark.parametrize(
    "contents", [f"{TOKEN}\n", None, "", f"{TOKEN}\nextra\n", f'{{"key":"{TOKEN}"}}']
)
def test_upload_credentials_from_default_file(dataset, monkeypatch, tmp_path, capsys, contents):
    for name in tuple(os.environ):
        if name.startswith("KAGGLE_"):
            monkeypatch.delenv(name)
    token = tmp_path / ".kaggle" / "access_token"
    if contents is not None:
        token.parent.mkdir()
        token.write_text(contents)
    metadata = tmp_path / "images" / "dataset-metadata.json"
    original = metadata.read_bytes()

    if contents == f"{TOKEN}\n":
        assert run() == 0
        assert dataset.calls[0] == "IntrospectToken"
        dataset.upload.assert_called_once()
        cli = dataset.upload.call_args
        assert cli.args[0][:3] == ["kaggle", "datasets", "create"]
        assert cli.kwargs["env"]["KAGGLE_API_TOKEN"] == TOKEN
        assert TOKEN not in str(cli.args[0])
    else:
        assert run() == 1
        assert not dataset.calls
        dataset.upload.assert_not_called()
        assert metadata.read_bytes() == original
    assert "KAGGLE_API_TOKEN" not in os.environ
    assert TOKEN not in "".join(capsys.readouterr())


def test_add_version_preserves_group_writer(dataset):
    dataset.info["collaborators"].append({**GROUP, "role": "WRITER"})
    dataset.upload.return_value.stdout = b"Dataset version is being created. Please check"
    assert run("-m", "new files") == 0
    argv = dataset.upload.call_args.args[0]
    assert argv[2] == "version" and "--message=new files" in argv
    assert "--delete-old-versions" not in argv
    assert dataset.calls == ["IntrospectToken", "GetDatasetMetadata", "GetDatasetMetadata"]


def test_failed_share_retries_without_upload(dataset, capsys):
    dataset.persist = False
    assert run() == 1
    assert "--share-only" in capsys.readouterr().err
    dataset.persist = True
    assert run("--share-only") == 0
    assert run("--share-only") == 0
    dataset.upload.assert_called_once()
    assert dataset.info["collaborators"].count(GROUP) == 1


@pytest.mark.parametrize("failure", ["public", "owner", "license", "id_no", "env", "description"])
def test_no_write_on_unsafe_version(dataset, monkeypatch, tmp_path, failure):
    if failure == "public":
        dataset.info["isPrivate"] = False
    elif failure == "owner":
        dataset.username = "someone-else"
    elif failure == "license":
        dataset.info["licenses"] = [{}]
    elif failure == "env":
        monkeypatch.setenv("KAGGLE_API_ENVIRONMENT", "TEST")
    else:
        (tmp_path / "images/dataset-metadata.json").write_text(json.dumps({**META, failure: "1"}))
    assert run("-m", "test") == 1
    dataset.upload.assert_not_called()
    assert "UpdateDatasetMetadata" not in dataset.calls


@pytest.mark.parametrize(
    "name", [".env", "credentials.json", "client_secret_x.json", "datapackage.json"]
)
def test_no_upload_of_sensitive_or_ignored_files(dataset, tmp_path, name):
    (tmp_path / "images" / name).touch()
    assert run() == 1
    assert not dataset.calls
    dataset.upload.assert_not_called()


def test_cli_can_report_failure_with_zero_exit_status(dataset, capsys):
    dataset.upload.return_value.stdout = f"Dataset creation error: {TOKEN}".encode()
    assert run() == 1
    assert dataset.calls == ["IntrospectToken"]
    assert TOKEN not in "".join(capsys.readouterr())


def test_creation_waits_for_metadata_without_repeating_upload(dataset, monkeypatch):
    delay = Mock()
    monkeypatch.setattr("hac_core.upload.time.sleep", delay)
    dataset.processing = True
    assert run() == 0
    delay.assert_called_once()
    dataset.upload.assert_called_once()
    assert dataset.calls.count("GetDatasetMetadata") == 3
    assert dataset.calls.count("UpdateDatasetMetadata") == 1
