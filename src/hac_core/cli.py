"""Command-line tools for Kaggle experiments."""

import argparse
import json
import os
import sys
from pathlib import Path

import mlflow
from mlflow.exceptions import MlflowException

from . import drive, fetch_artifacts, list_artifacts, save_artifact
from .datasets import kaggle_token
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
    try:
        source = kaggle_token()[1]
        print(f"Kaggle ({source}): OK")
    except ValueError as error:
        print(f"Kaggle: FAILED. {error}", file=sys.stderr)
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
    print("Google Drive (API v3): OK")
    return status


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="hac")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("doctor", help="Check environment and read access")
    auth = commands.add_parser("drive", help="Configure Drive OAuth").add_subparsers(
        dest="action", required=True
    )
    login = auth.add_parser("login")
    login.add_argument("--client", type=Path, required=True)
    migrate = auth.add_parser("import-rclone")
    migrate.add_argument("--remote")
    for command in (login, migrate):
        command.add_argument("--force", action="store_true")
    save = commands.add_parser("save", help="Upload a file or directory to Drive for a run")
    save.add_argument("run_id")
    save.add_argument("path")
    listing = commands.add_parser("list", help="Show Drive references as JSON")
    listing.add_argument("run_id")
    fetch = commands.add_parser("fetch", help="Restore Drive artifacts into a new directory")
    fetch.add_argument("run_id")
    fetch.add_argument("destination")
    fetch.add_argument("--name", help="Download just this file or directory")
    datasets = commands.add_parser("dataset", help="Manage Kaggle data").add_subparsers(
        dest="action", required=True
    )
    download = datasets.add_parser("download", help="Prepare data from configs/datasets.toml")
    download.add_argument("--only", default="all", help="Comma-separated groups, e.g. raw,features")
    upload = datasets.add_parser("upload", help="Create and share a private Kaggle Dataset")
    upload.add_argument("directory", type=Path, help="Folder containing dataset-metadata.json")
    mode = upload.add_mutually_exclusive_group()
    mode.add_argument("-m", "--version-notes", help="Add a version to your private Dataset")
    mode.add_argument("--share-only", action="store_true", help="Retry sharing without uploading")
    colab = commands.add_parser("colab", help="Run a Git commit on Google Colab")
    run = colab.add_subparsers(required=True).add_parser("run")
    run.add_argument("--gpu", choices=["T4", "L4", "G4", "A100", "H100"])
    run.add_argument("--auth", choices=["oauth2", "adc"], default="oauth2")
    run.add_argument("--hac", action="store_true", help="Forward tracking and Drive credentials")
    run.add_argument("--data", help="Download selected groups or all on the runtime")
    run.add_argument("script", type=Path)
    run.add_argument("args", nargs=argparse.REMAINDER)
    lab = commands.add_parser("lab", help="Manage Slurm working directories").add_subparsers(
        dest="action", required=True
    )
    lab.add_parser("submit", help="Submit a job from the runner checkout")
    lab.add_parser("cleanup", help="Reclaim completed jobs with verified outputs")
    args = parser.parse_args(argv)

    try:
        if args.command == "doctor":
            return _doctor()
        if args.command == "drive":
            from .drive_auth import setup

            setup(args)
            print("Drive OAuth refresh verified. Run hac doctor to check folder access.")
            return 0
        if args.command == "list":
            print(json.dumps(list_artifacts(args.run_id)))
        elif args.command == "save":
            print(json.dumps(save_artifact(args.path, run_id=args.run_id)))
        elif args.command == "fetch":
            print(fetch_artifacts(args.run_id, args.destination, name=args.name))
        elif args.command == "dataset":
            if args.action == "download":
                from .datasets import download

                download(args.only)
            else:
                from .upload import upload

                upload(args.directory, args.version_notes, args.share_only)
        elif args.command == "colab":
            from .colab import run

            return run(args)
        elif args.command == "lab":
            from .lab import cleanup, submit

            if os.name != "posix":
                raise RuntimeError("Run lab commands on the Linux Slurm runner.")
            if args.action == "submit":
                submit()
            else:
                cleanup()
    except KeyboardInterrupt:
        return 130
    except MlflowException:
        print("MLflow request failed. Check the run ID and run hac doctor.", file=sys.stderr)
        return 1
    except (ValueError, OSError, RuntimeError) as error:
        print(f"hac: {error}", file=sys.stderr)
        return 1
    return 0
