import os
from pathlib import Path

import mlflow
import pytest
import requests
from mlflow.exceptions import MlflowException
from mlflow.tracking._tracking_service import utils

from hac_core import auth
from hac_core.cli import main
from hac_core.tracking import Settings, configure

URI = "https://tracking.example.test"
ACCESS_HEADERS = {
    "CF-Access-Client-Id": "file-id",
    "CF-Access-Client-Secret": "file-secret",
}


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    for name in tuple(os.environ):
        if name.startswith(("MLFLOW_", "HAC_", "CF_ACCESS_")):
            monkeypatch.delenv(name)
    # Track absent keys that configure may create so monkeypatch also removes them.
    for name in (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_TRACKING_AUTH",
        "MLFLOW_ENABLE_PROXY_MULTIPART_UPLOAD",
        "MLFLOW_ENABLE_PROXY_MULTIPART_DOWNLOAD",
        "MLFLOW_HTTP_REQUEST_MAX_RETRIES",
        "MLFLOW_HTTP_REQUEST_TIMEOUT",
    ):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("NETRC", str(tmp_path / ".netrc"))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(utils, "_tracking_uri", None)
    monkeypatch.setattr(utils, "reset", lambda: None)
    monkeypatch.setattr(auth, "_access", None)
    config = tmp_path / ".config" / "hac-core" / ".env"
    config.parent.mkdir(parents=True)
    config.write_text(
        f"MLFLOW_TRACKING_URI={URI}\n"
        "CF_ACCESS_CLIENT_ID=file-id\n"
        "CF_ACCESS_CLIENT_SECRET=file-secret\n"
        "HAC_USER=file-user\n"
        "HAC_RCLONE_REMOTE=file-remote\n"
        "HAC_DRIVE_FOLDER_ID=file-folder\n",
        encoding="utf-8",
    )


def test_configure_precedence(monkeypatch):
    assert configure() == Settings("file-user", "file-remote", "file-folder")
    assert mlflow.get_tracking_uri() == URI

    monkeypatch.setenv("HAC_USER", "env-user")
    monkeypatch.setenv("HAC_DRIVE_FOLDER_ID", "")
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://other.example.test")
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "env-id")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "env-secret")
    assert configure() == Settings("env-user", "file-remote", "")
    assert mlflow.get_tracking_uri() == "https://other.example.test"
    request = requests.Request("GET", mlflow.get_tracking_uri())
    prepared = request.prepare()
    auth.CloudflareAccessAuthProvider().get_auth()(prepared)
    assert prepared.headers["CF-Access-Client-Id"] == "env-id"
    assert prepared.headers["CF-Access-Client-Secret"] == "env-secret"


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"CF_ACCESS_CLIENT_ID": "env-id"}, "credentials together"),
        ({"MLFLOW_TRACKING_URI": "https://other.example.test"}, "credentials together"),
        (
            {"CF_ACCESS_CLIENT_ID": "env-id", "CF_ACCESS_CLIENT_SECRET": "env-secret"},
            "credentials together",
        ),
        ({"MLFLOW_TRACKING_INSECURE_TLS": "true"}, "Enable TLS verification"),
        ({"MLFLOW_TRACKING_SERVER_CERT_PATH": ""}, "Enable TLS verification"),
        ({"MLFLOW_TRACKING_AUTH": "other-provider"}, "Unset MLFLOW_TRACKING_AUTH"),
    ],
)
def test_reject_incompatible_credentials(monkeypatch, overrides, error):
    for name, value in overrides.items():
        monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match=error):
        configure()
    assert auth._access is None


def test_reject_http_configuration(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://tracking.example.test")
    monkeypatch.setenv("CF_ACCESS_CLIENT_ID", "env-id")
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "env-secret")
    with pytest.raises(ValueError, match="requires an HTTPS server"):
        configure()


@pytest.mark.parametrize(
    ("target", "redirect", "error"),
    [
        (URI, None, None),
        (URI, "/login", "redirected the request"),
        (URI, "https://other.example.test", "redirected the request"),
        ("http://tracking.example.test", None, "requires an HTTPS server"),
        ("https://tracking.example.test:444", None, "another origin"),
        ("https://other.example.test", None, "another origin"),
    ],
)
def test_mlflow_request_auth(monkeypatch, target, redirect, error):
    sent = []

    def send(adapter, request, **kwargs):
        sent.append(request)
        response = requests.Response()
        response.request = request
        response.url = request.url
        response.status_code = 302 if redirect else 200
        response._content = b'{"experiment": {"experiment_id": "1", "name": "demo"}}'
        if redirect:
            response.headers["Location"] = redirect
        return response

    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    configure()
    client = mlflow.MlflowClient(tracking_uri=target)
    if error:
        with pytest.raises(MlflowException, match=error):
            client.get_experiment("1")
    else:
        assert client.get_experiment("1").name == "demo"

    if target == URI:
        assert len(sent) == 1
        assert sent[0].url.startswith(f"{URI}/api/")
        for name, value in ACCESS_HEADERS.items():
            assert sent[0].headers[name] == value
    else:
        assert sent == []


def test_recheck_tls_before_sending(monkeypatch):
    configure()
    authenticate = auth.CloudflareAccessAuthProvider().get_auth()
    monkeypatch.setenv("MLFLOW_TRACKING_INSECURE_TLS", "true")
    request = requests.Request("GET", URI).prepare()
    with pytest.raises(ValueError, match="Enable TLS"):
        authenticate(request)
    assert "CF-Access-Client-Secret" not in request.headers


def test_doctor(monkeypatch, capsys, tmp_path):
    from hac_core import drive

    # An environment variable cannot substitute for the default token file.
    monkeypatch.setenv("KAGGLE_API_TOKEN", "ignored")
    token = tmp_path / ".kaggle" / "access_token"
    token.parent.mkdir()
    checked = []
    monkeypatch.setattr(drive, "probe", lambda *args: checked.append(args))
    monkeypatch.setattr(mlflow.MlflowClient, "search_experiments", lambda *a, **kw: [])
    assert main(["doctor"]) == 1
    out, err = capsys.readouterr()
    assert "Kaggle: FAILED" in err and "~/.kaggle/access_token" in err
    assert "Google Drive" in out and "MLflow" in out
    checked.clear()
    token.touch()  # Presence only, even for an empty file.
    assert main(["doctor"]) == 0
    assert checked == [("file-remote", "file-folder")]
    out = capsys.readouterr().out
    assert "Cloudflare Access" in out and "Kaggle (token file): OK" in out

    def fail(*args, **kwargs):
        raise MlflowException("file-secret")

    monkeypatch.setattr(mlflow.MlflowClient, "search_experiments", fail)
    assert main(["doctor"]) == 1
    out, err = capsys.readouterr()
    assert "FAILED" in err and "file-secret" not in out + err


def test_colab_only_forwards_validated_settings(monkeypatch):
    from hac_core.tracking import colab_env

    monkeypatch.setenv("UNRELATED_SECRET", "not-for-the-vm")
    monkeypatch.setenv("HAC_USER", "override")
    assert colab_env() == {
        "HAC_USER": "override",
        "HAC_DRIVE_FOLDER_ID": "file-folder",
        "HAC_RCLONE_REMOTE": "file-remote",
        "MLFLOW_TRACKING_URI": URI,
        "CF_ACCESS_CLIENT_ID": "file-id",
        "CF_ACCESS_CLIENT_SECRET": "file-secret",
    }
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "partial")
    with pytest.raises(ValueError, match="credentials together"):
        colab_env()
    monkeypatch.setenv("CF_ACCESS_CLIENT_SECRET", "")
    with pytest.raises(ValueError, match="Colab"):
        colab_env()
