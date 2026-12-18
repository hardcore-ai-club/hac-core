"""Command-line tools for connection checks and sharing artifacts."""

import argparse
import json
import os
import re
import sys
from http import client
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

from . import drive, fetch_artifacts, list_artifacts, save_artifact
from .metadata import collect_tags
from .tracking import _configure, _read_env


def _check_kaggle(values):
    token = os.getenv("KAGGLE_API_TOKEN", values.get("KAGGLE_API_TOKEN"))
    if token is None:
        for name in ("access_token", "access_token.txt"):
            try:
                token = (Path.home() / ".kaggle" / name).read_text(encoding="utf-8").strip()
                break
            except FileNotFoundError:
                continue
            except (OSError, UnicodeError):
                raise OSError("Cannot read the Kaggle access token file.") from None
    if not token:
        raise ValueError("Set KAGGLE_API_TOKEN or create ~/.kaggle/access_token.")
    if not re.fullmatch(r"[A-Za-z0-9_.=~-]+", token):
        raise ValueError("Invalid KAGGLE_API_TOKEN format.")

    # Same token check as the Kaggle CLI. HTTPSConnection never follows redirects.
    connection = client.HTTPSConnection("api.kaggle.com", timeout=10)
    try:
        connection.request(
            "POST",
            "/v1/security.OAuthService/IntrospectToken",
            body=json.dumps({"token": token}),
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status in (400, 401, 403, 404):
            result = {}
        elif response.status == 200:
            result = json.loads(response.read())
        else:
            raise OSError
    except (OSError, client.HTTPException, ValueError):
        raise OSError("Could not verify the token with Kaggle. Check the connection.") from None
    finally:
        connection.close()
    if (
        not isinstance(result, dict)
        or result.get("active") is not True
        or not isinstance(result.get("username"), str)
        or not result["username"].strip()
    ):
        raise ValueError("Kaggle token is invalid or expired.")


def _doctor() -> int:
    tags = collect_tags()
    print(
        f"{tags['hac.environment']} / {tags['hac.os']} {tags['hac.arch']} / "
        f"Python {tags['hac.python.version']} / MLflow {mlflow.__version__}"
    )
    print(
        f"Git: {'detected' if 'hac.git.commit' in tags else 'unavailable'} / "
        f"GPU: {tags.get('hac.gpu.name', 'unavailable')}"
    )
    values = _read_env()
    status = 0
    try:
        _check_kaggle(values)
        print("Kaggle (API token): OK")
    except (ValueError, OSError) as error:
        print(f"Kaggle: FAILED. {error}", file=sys.stderr)
        status = 1
    settings = _configure(values)
    if not mlflow.get_tracking_uri().startswith(("http://", "https://")):
        raise ValueError("doctor requires an HTTP(S) tracking server.")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_MAX_RETRIES", "1")
    os.environ.setdefault("MLFLOW_HTTP_REQUEST_TIMEOUT", "10")
    try:
        mlflow.MlflowClient().search_experiments(max_results=1)
        method = (
            "Cloudflare Access"
            if os.getenv("MLFLOW_TRACKING_AUTH") == "hac-cloudflare"
            else "standard"
        )
        print(f"MLflow ({method}): OK")
    except (MlflowException, ValueError, OSError):
        print("MLflow: FAILED. Check the tracking URL, network and credentials.", file=sys.stderr)
        status = 1
    if not settings.folder_id:
        raise ValueError("Set HAC_DRIVE_FOLDER_ID to the shared folder ID.")
    drive.probe(settings.remote, settings.folder_id)
    print("Google Drive (rclone, list): OK")
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hac")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check environment and read access")
    save = commands.add_parser("save", help="Upload a file or directory to Drive for a run")
    save.add_argument("run_id")
    save.add_argument("path")
    listing = commands.add_parser("list", help="Show Drive references as JSON")
    listing.add_argument("run_id")
    fetch = commands.add_parser("fetch", help="Restore Drive artifacts into a new directory")
    fetch.add_argument("run_id")
    fetch.add_argument("destination")
    fetch.add_argument("--name", help="Download just this file or directory")
    args = parser.parse_args(argv)

    try:
        if args.command == "doctor":
            return _doctor()
        if args.command == "list":
            print(json.dumps(list_artifacts(args.run_id)))
        elif args.command == "save":
            print(json.dumps(save_artifact(args.path, run_id=args.run_id)))
        else:
            print(fetch_artifacts(args.run_id, args.destination, name=args.name))
    except MlflowException:
        print("MLflow request failed. Check the run ID and run hac doctor.", file=sys.stderr)
        return 1
    except (ValueError, OSError, RuntimeError) as error:
        print(f"hac: {error}", file=sys.stderr)
        return 1
    return 0
