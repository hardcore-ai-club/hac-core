import http.client
import json
import socket
from unittest.mock import Mock

import pytest

from hac_core import cli

TOKEN = "KGAT_test_token"


@pytest.fixture
def kaggle_connection(isolated, monkeypatch):
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.setattr(
        socket, "create_connection", lambda *args, **kwargs: pytest.fail("Unexpected network call")
    )
    connect = Mock()
    monkeypatch.setattr(http.client, "HTTPSConnection", connect)
    response = connect.return_value.getresponse.return_value
    response.status = 200
    response.read.return_value = b'{"active": true, "username": "member"}'
    return connect


@pytest.mark.parametrize("source", ["env", "dotenv", "file", "txt"])
def test_kaggle_token_sources(source, kaggle_connection, monkeypatch, tmp_path):
    config = tmp_path / ".kaggle"
    config.mkdir()
    (config / "access_token.txt").write_text(
        TOKEN if source == "txt" else "KGAT_lower_priority", encoding="utf-8"
    )
    if source != "txt":
        (config / "access_token").write_text(
            TOKEN if source == "file" else "KGAT_lower_priority", encoding="utf-8"
        )
    values = {}
    if source in {"env", "dotenv"}:
        values["KAGGLE_API_TOKEN"] = TOKEN if source == "dotenv" else "KGAT_lower_priority"
    if source == "env":
        monkeypatch.setenv("KAGGLE_API_TOKEN", TOKEN)

    cli._check_kaggle(values)

    kaggle_connection.assert_called_once_with("api.kaggle.com", timeout=10)
    request = kaggle_connection.return_value.request
    request.assert_called_once()
    args, kwargs = request.call_args
    assert args[:2] == ("POST", "/v1/security.OAuthService/IntrospectToken")
    assert json.loads(kwargs["body"] if "body" in kwargs else args[2])["token"] == TOKEN


@pytest.mark.parametrize(
    "values", [{}, {"KAGGLE_API_TOKEN": ""}, {"KAGGLE_API_TOKEN": "/tmp/token"}]
)
def test_kaggle_missing_or_malformed_token(values, kaggle_connection):
    with pytest.raises((ValueError, OSError)):
        cli._check_kaggle(values)
    kaggle_connection.assert_not_called()


@pytest.mark.parametrize(
    ("status", "body"),
    [
        (200, b'{"active": false, "username": "member"}'),
        (200, b'{"active": true}'),
        (200, b'{"active": true, "username": 123}'),
        (200, b'{"active": "true", "username": "member"}'),
        (200, b"invalid JSON"),
        (401, TOKEN.encode()),
        (302, b'{"active": true, "username": "member"}'),
    ],
)
def test_kaggle_rejects_invalid_response(status, body, kaggle_connection, capsys):
    response = kaggle_connection.return_value.getresponse.return_value
    response.status = status
    response.read.return_value = body
    response.getheader.return_value = "https://example.com/"

    with pytest.raises((ValueError, OSError)) as error:
        cli._check_kaggle({"KAGGLE_API_TOKEN": TOKEN})

    assert TOKEN not in str(error.value)
    assert all(TOKEN not in output for output in capsys.readouterr())
    kaggle_connection.assert_called_once()
    kaggle_connection.return_value.request.assert_called_once()


def test_kaggle_sanitizes_network_error(kaggle_connection, capsys):
    kaggle_connection.return_value.request.side_effect = OSError(TOKEN)

    with pytest.raises((ValueError, OSError)) as error:
        cli._check_kaggle({"KAGGLE_API_TOKEN": TOKEN})

    assert TOKEN not in str(error.value)
    assert all(TOKEN not in output for output in capsys.readouterr())
