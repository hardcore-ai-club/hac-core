"""Select reproducible Kaggle inputs and obtain a temporary OAuth token."""

import os
import re
import subprocess
import tempfile
import tomllib
from pathlib import Path
from threading import Lock

CONFIG = "configs/datasets.toml"
_download_lock = Lock()


def require_production():
    if os.getenv("KAGGLE_API_ENVIRONMENT", "PROD") != "PROD":
        raise ValueError("The Kaggle CLI and SDK must both target production.")


def select_data(config, only):
    try:
        sources = tomllib.loads(config)
    except ValueError:
        raise ValueError(f"Invalid TOML in {CONFIG}") from None
    selected = {}
    for dest, source in sources.items():
        if dest == "raw":
            pattern = r"[\w-]+"
        elif re.fullmatch(r"(external|processed|features)/[\w-]+", dest):
            pattern = r"[\w-]+/[\w-]+/versions/[1-9][0-9]*"
        else:
            raise ValueError(f"Invalid destination in {CONFIG}")
        if not isinstance(source, str) or not re.fullmatch(pattern, source):
            raise ValueError(f"Invalid Kaggle source for {dest} in {CONFIG}")
        if only == "all" or dest.split("/")[0] in only.split(","):
            selected[dest] = source
    if only != "all" and set(only.split(",")) - {d.split("/")[0] for d in selected}:
        raise ValueError(f"Unknown or unconfigured data group in {CONFIG}")
    if not selected:
        raise ValueError(f"No datasets configured in {CONFIG}")
    return selected


def short_token():
    require_production()
    try:
        result = subprocess.run(
            ["kaggle", "auth", "print-access-token", "--expiration", "6h"],
            check=False,
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
        )
    except (OSError, ValueError, subprocess.SubprocessError):
        raise RuntimeError("Could not issue a short-lived Kaggle OAuth token") from None
    token = result.stdout.strip()
    if result.returncode or not re.fullmatch(r"[!-~]+", token):
        raise RuntimeError("Could not issue a short-lived Kaggle OAuth token")
    return token


def _target(dest):
    root = Path("data")
    if root.is_symlink():
        raise ValueError("Expected data/ to be a directory")
    kind, _, name = dest.partition("/")
    group = root / kind
    if group.is_symlink():
        try:
            group = group.resolve(strict=True)
        except RuntimeError:
            raise ValueError(f"Invalid symlink at data/{kind}") from None
        if not group.is_dir():
            raise ValueError(f"Expected data/{kind} to link to a directory")
    target = group / name
    if target.is_symlink():
        raise ValueError(f"Unexpected symlink at data/{dest}")
    return target


def _matches(target, source):
    marker = target / ".hac-source"
    return (
        not target.is_symlink()
        and not marker.is_symlink()
        and marker.is_file()
        and marker.read_bytes() == source.encode("utf-8")
    )


def download(only="all"):
    try:
        config = Path(CONFIG).read_text(encoding="utf-8")
    except (OSError, UnicodeError):
        raise ValueError(f"Could not read {CONFIG} as UTF-8") from None

    # KaggleHub reads credentials from the process environment.
    with _download_lock:
        original_token = os.environ.get("KAGGLE_API_TOKEN")
        try:
            for dest, source in select_data(config, only).items():
                _download_one(dest, source)
        finally:
            if original_token is None:
                os.environ.pop("KAGGLE_API_TOKEN", None)
            else:
                os.environ["KAGGLE_API_TOKEN"] = original_token


def _download_one(dest, source):
    try:
        target = _target(dest)
        if _matches(target, source):
            print(f"Reusing data/{dest}")
            return
        if target.exists() and (not target.is_dir() or any(target.iterdir())):
            if _matches(target, source):
                return
            raise ValueError(f"Refusing to overwrite data/{dest}. Check the source and version.")

        require_production()
        try:
            import kagglehub
        except ImportError:
            raise RuntimeError("Install hac-core[datasets] to download Kaggle data") from None

        if not os.environ.get("KAGGLE_API_TOKEN"):
            os.environ["KAGGLE_API_TOKEN"] = short_token()
        fetch = kagglehub.competition_download if dest == "raw" else kagglehub.dataset_download
        print(f"Preparing data/{dest}", flush=True)
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
            staged = Path(tmp) / "download"
            try:
                fetch(source, output_dir=str(staged))
            except Exception:  # noqa: BLE001 - Third-party errors may include credentials.
                raise RuntimeError(f"Kaggle download failed for data/{dest}") from None
            with (staged / ".hac-source").open("x", encoding="utf-8") as receipt:
                receipt.write(source)
            try:
                if os.name == "nt" and target.is_dir():
                    target.rmdir()
                staged.rename(target)
            except OSError:
                if not _matches(target, source):
                    raise
    except OSError:
        raise OSError(f"Could not prepare data/{dest}") from None
