"""User OAuth for Drive. Only the migration command invokes rclone."""

import configparser
import json
import logging
import os
import re
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from google.auth.exceptions import GoogleAuthError
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials

_FIELDS = ("client_id", "client_secret", "refresh_token")
_SCOPE = "https://www.googleapis.com/auth/drive"


def _path():
    override = os.getenv("HAC_DRIVE_CREDENTIALS")
    if override:
        path = Path(override)
        if not path.is_absolute():
            raise ValueError("HAC_DRIVE_CREDENTIALS must be an absolute path.")
        return path
    return Path.home() / ".config/hac-core/drive.json"


def _fields(data):
    if not isinstance(data, dict) or not all(
        isinstance(data.get(k), str) and data[k].strip() for k in _FIELDS
    ):
        raise ValueError("Drive needs an OAuth client and refresh token. Run hac drive login.")
    return {key: data[key] for key in _FIELDS}


def export_credentials(remote=None):
    # remote is retained for callers with pre-0.7 Settings.
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeError):
        raise ValueError("Run hac drive login or hac drive import-rclone first.") from None
    return _fields(data)


def credentials(remote=None):
    return _user(**export_credentials(remote))


@lru_cache(maxsize=1)
def _user(**fields):
    # Keep the short-lived access token between files. Google refreshes it on expiry.
    return Credentials.from_authorized_user_info(fields)


def _import(remote):
    if not remote:
        from .tracking import _read_env

        remote = os.getenv("HAC_RCLONE_REMOTE") or _read_env().get("HAC_RCLONE_REMOTE") or "gdrive"
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]*", remote):
        raise ValueError("Invalid rclone remote name.")
    try:
        result = subprocess.run(
            ["rclone", "config", "show", remote, "--ask-password=false"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            check=True,
            timeout=30,
        )
        parser = configparser.ConfigParser(interpolation=None)
        parser.read_string(result.stdout.decode())
        parser.defaults().clear()
        section = parser[remote]
        if section["type"] != "drive":
            raise ValueError
        return {
            "client_id": section.get("client_id"),
            "client_secret": section.get("client_secret"),
            "refresh_token": json.loads(section["token"])["refresh_token"],
        }
    except (
        OSError,
        subprocess.SubprocessError,
        configparser.Error,
        ValueError,
        KeyError,
        TypeError,
    ):
        raise ValueError(
            "Cannot import this remote. Check rclone or run hac drive login."
        ) from None


def _login(path):
    from google_auth_oauthlib.flow import InstalledAppFlow

    try:
        client = json.loads(path.read_text(encoding="utf-8"))["installed"]
        # Never use authorization or token endpoints from a downloaded JSON file.
        config = {
            "client_id": client["client_id"],
            "client_secret": client["client_secret"],
            "auth_uri": "https://accounts.google.com/o/oauth2/auth",
            "token_uri": "https://oauth2.googleapis.com/token",
        }
        flow = InstalledAppFlow.from_client_config({"installed": config}, [_SCOPE])
        # The OAuth callback request line contains the authorization code.
        logger = logging.getLogger("google_auth_oauthlib.flow")
        previous = logger.disabled
        logger.disabled = True
        try:
            user = flow.run_local_server(
                host="127.0.0.1", port=0, prompt="consent", timeout_seconds=300
            )
        finally:
            logger.disabled = previous
        return {
            "client_id": user.client_id,
            "client_secret": user.client_secret,
            "refresh_token": user.refresh_token,
        }
    except Exception:  # noqa: BLE001 - OAuth exceptions may include secrets.
        raise ValueError(
            "Drive login failed. Check the Desktop OAuth client and consent."
        ) from None


def setup(args):
    path = _path()
    if path.is_symlink() or (not args.force and path.exists()):
        raise FileExistsError("Drive credentials exist. Use --force to replace a regular file.")
    data = _fields(_login(args.client) if args.action == "login" else _import(args.remote))
    try:
        Credentials.from_authorized_user_info(data).refresh(Request())
    except GoogleAuthError:
        raise ValueError(
            "Drive token refresh failed. Check connectivity or run hac drive login."
        ) from None
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as temp:
        tmp = Path(temp) / "drive.json"
        tmp.touch(mode=0o600)
        tmp.write_text(json.dumps({"type": "authorized_user", **data}), encoding="utf-8")
        if args.force:
            tmp.replace(path)
        else:
            os.link(tmp, path)
