import json
import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
from google.auth.exceptions import RefreshError
from google_auth_oauthlib.flow import InstalledAppFlow

from hac_core import drive_auth
from hac_core.cli import main

USER = {"client_id": "demo", "client_secret": "secret", "refresh_token": "refresh"}


def test_import_once(isolated, monkeypatch, capsys):
    def rclone(args, **kwargs):
        assert args[3] == "sample"
        return SimpleNamespace(
            stdout=(
                b"[sample]\ntype = drive\nclient_id = demo\nclient_secret = secret\n"
                b'token = {"refresh_token":"refresh","access_token":"old"}\n'
            )
        )

    monkeypatch.setattr(drive_auth.subprocess, "run", rclone)
    monkeypatch.setattr(drive_auth.Credentials, "refresh", lambda self, request: None)
    command = ["drive", "import-rclone", "--remote", "sample"]
    assert main(command) == 0
    path = Path.home() / ".config/hac-core/drive.json"
    if os.name != "nt":
        assert path.stat().st_mode & 0o777 == 0o600
    assert json.loads(path.read_text()) == {"type": "authorized_user", **USER}
    assert drive_auth.export_credentials() == USER
    assert main(command) == 1

    def refuse(*args):
        raise RefreshError("secret")

    monkeypatch.setattr(drive_auth.Credentials, "refresh", refuse)
    assert main([*command, "--force"]) == 1
    assert drive_auth.export_credentials() == USER
    assert "secret" not in str(capsys.readouterr())


def test_login(isolated, monkeypatch, tmp_path):
    client = tmp_path / "client.json"
    client.write_text(json.dumps({"installed": {**USER, "token_uri": "https://invalid.test"}}))
    target = tmp_path / "custom.json"
    monkeypatch.setenv("HAC_DRIVE_CREDENTIALS", str(target))

    def browser(self, **kwargs):
        assert self.client_config["token_uri"] == "https://oauth2.googleapis.com/token"
        assert logging.getLogger("google_auth_oauthlib.flow").disabled
        return SimpleNamespace(**USER)

    monkeypatch.setattr(InstalledAppFlow, "run_local_server", browser)
    monkeypatch.setattr(drive_auth.Credentials, "refresh", lambda self, request: None)
    assert main(["drive", "login", "--client", str(client)]) == 0
    assert drive_auth.credentials().refresh_token == "refresh"
    target.write_text('{"client_id":"demo","token":"secret"}')
    with pytest.raises(ValueError, match="refresh token"):
        drive_auth.credentials()
