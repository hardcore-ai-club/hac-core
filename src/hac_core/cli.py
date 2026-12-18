"""Command-line tools for connection checks and sharing artifacts."""

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

from . import drive, fetch_artifacts, list_artifacts, save_artifact
from .metadata import collect_tags
from .tracking import configure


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
    status = 0
    if (Path.home() / ".kaggle" / "access_token").is_file():
        print("Kaggle (token file): OK")
    else:
        print("Kaggle: FAILED. Expected ~/.kaggle/access_token.", file=sys.stderr)
        status = 1
    settings = configure()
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
