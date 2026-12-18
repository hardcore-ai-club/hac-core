"""Resolve Kaggle credentials and prepare reproducible competition inputs."""

import os
import re
import tempfile
import tomllib
from datetime import timedelta
from pathlib import Path

CONFIG = "configs/datasets.toml"


def _valid_token(token: str) -> bool:
    if token.upper().startswith("KGAT"):
        return bool(re.fullmatch(r"KGAT_[0-9a-fA-F]{32}", token))
    return bool(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._~+-]*", token)
        and not token.upper().startswith("KGRT_")
        and not re.fullmatch(r"[0-9a-fA-F]{32}", token)
    )


def kaggle_token() -> tuple[str, str]:
    """Return the token and a safe label for doctor, without requiring the Kaggle CLI."""
    if os.getenv("KAGGLE_API_ENVIRONMENT", "PROD") != "PROD":
        raise ValueError("The Kaggle CLI and SDK must both target production.")
    token = os.getenv("KAGGLE_API_TOKEN")
    source = "KAGGLE_API_TOKEN"
    if not token:
        source = "token file"
        path = Path.home() / ".kaggle" / "access_token"
        try:
            if not path.is_file():
                raise FileNotFoundError
            token = path.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError):
            raise ValueError("Expected a readable ~/.kaggle/access_token file.") from None
    # The SDK treats an environment value matching a local path as a credentials file.
    if not _valid_token(token) or (source == "KAGGLE_API_TOKEN" and os.path.exists(token)):
        raise ValueError(f"Invalid {source}. Use only the API token in ~/.kaggle/access_token.")
    return token, source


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


def short_token() -> str:
    """Mint a separate, time-limited credential for the Colab download process."""
    token, _ = kaggle_token()
    try:
        from kagglesdk.kaggle_client import KaggleClient
        from kagglesdk.users.types.account_service import ApiVersion, GenerateAccessTokenRequest
    except ImportError:
        raise RuntimeError("Install hac-core[datasets] for Colab --data.") from None

    request = GenerateAccessTokenRequest()
    request.api_version = ApiVersion.API_VERSION_V1
    request.expiration_duration = timedelta(hours=6)
    try:
        with KaggleClient(api_token=token) as client:
            result = client.users.account_client.generate_access_token(request)
        if (
            result.token == token
            or not _valid_token(result.token)
            or not 0 < result.expires_in <= request.expiration_duration.total_seconds()
        ):
            raise ValueError("Invalid issued token.")
        return result.token
    except Exception:  # noqa: BLE001 - SDK errors can contain credentials.
        raise RuntimeError(
            "Could not issue a short-lived Colab token. Check your Kaggle API token."
        ) from None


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

    for dest, source in select_data(config, only).items():
        _download_one(dest, source)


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

        token, _ = kaggle_token()
        try:
            import kagglehub
        except ImportError:
            raise RuntimeError("Install hac-core[datasets] to download Kaggle data") from None

        # Use native file lookup without exporting a long-lived secret to the environment.
        # A notebook login can otherwise override the selected account.
        try:
            credentials = kagglehub.config.get_kaggle_credentials()
        except (OSError, ValueError):
            raise RuntimeError("Could not read KaggleHub credentials.") from None
        if not credentials or credentials.api_key != token:
            raise RuntimeError("KaggleHub credentials differ from hac doctor. Check your login.")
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
