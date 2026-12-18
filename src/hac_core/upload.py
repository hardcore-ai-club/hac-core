"""Create private datasets with the Kaggle CLI and share them through the SDK."""

import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .artifacts import _is_directory, _validate_name
from .datasets import kaggle_token

_GROUP = "hardcore-ai-club"
_METADATA = "dataset-metadata.json"


def _check_files(directory: Path) -> None:
    for child in directory.iterdir():
        _validate_name(child.name)
        if _is_directory(child):
            _check_files(child)


def _metadata(directory: Path, create: bool) -> dict:
    path = directory / _METADATA
    if not _is_directory(directory) or _is_directory(path):
        raise ValueError("Expected a directory containing dataset-metadata.json.")
    try:
        data = json.loads(path.read_bytes())
    except ValueError:
        raise ValueError("Invalid dataset-metadata.json.") from None
    if (
        not isinstance(data, dict)
        or not isinstance(data.get("id"), str)
        or not re.fullmatch(r"[a-zA-Z0-9_-]+/[a-zA-Z0-9_-]+", data["id"])
        or "id_no" in data  # The CLI prefers a numeric ID over the checked owner/slug.
        or data.get("isPrivate", True) is not True
    ):
        raise ValueError("Use a private dataset with id 'owner/slug' and no id_no.")
    if create and not (
        data.get("title")
        and isinstance(data.get("licenses"), list)
        and len(data["licenses"]) == 1
        and isinstance(data["licenses"][0], dict)
        and isinstance(data["licenses"][0].get("name"), str)
        and data["licenses"][0]["name"].strip()
    ):
        raise ValueError("Specify a title and license in dataset-metadata.json.")
    return data


def _settings(api, request, *, wait=False):
    from kagglesdk.datasets.types.dataset_types import DatasetSettings

    # Creation is asynchronous. Retry the read only, never the upload or metadata write.
    retries = 2 if wait else 0
    for attempt in range(retries + 1):
        if attempt:
            time.sleep(2 * attempt)
        try:
            response = api.get_dataset_metadata(request)
        except OSError:
            if attempt == retries:
                raise
            continue
        if response.info and not response.error_message:
            break
    info = response.info
    if (
        response.error_message
        or not info
        or not info.is_private
        or not info.licenses
        or any(not item.name.strip() for item in info.licenses)
        or not info.title
        or (info.owner_user and info.owner_user.casefold() != request.owner_slug.casefold())
        or (info.dataset_slug and info.dataset_slug != request.dataset_slug)
    ):
        raise ValueError("Cannot confirm private dataset metadata.")
    # DatasetInfo and DatasetSettings use identical wire names for all writable fields.
    return DatasetSettings.from_dict(info.to_dict())


def _share(api, request, *, created: bool) -> None:
    from kagglesdk.datasets.types.dataset_api_service import ApiUpdateDatasetMetadataRequest
    from kagglesdk.datasets.types.dataset_types import DatasetCollaborator
    from kagglesdk.users.types.users_enums import CollaboratorType

    settings = _settings(api, request, wait=created)
    for collaborator in settings.collaborators:
        if collaborator.group_slug == _GROUP:
            if collaborator.role == CollaboratorType.COLLABORATOR_TYPE_UNSPECIFIED:
                raise ValueError("Unknown group role.")
            return  # Never downgrade an existing writer.
    reader = DatasetCollaborator()
    reader.group_slug = _GROUP
    reader.role = CollaboratorType.READER
    settings.collaborators.append(reader)
    update = ApiUpdateDatasetMetadataRequest()
    update.owner_slug, update.dataset_slug = request.owner_slug, request.dataset_slug
    update.settings = settings
    if api.update_dataset_metadata(update).errors:
        raise ValueError("Group sharing failed.")
    actual = _settings(api, request)
    for item in (actual, settings):
        item.collaborators.sort(key=lambda c: (c.group_slug, c.username))
    if actual.to_dict() != settings.to_dict():
        raise ValueError("Metadata verification failed.")


def _transfer(directory, token, notes):
    mode = "create" if notes is None else "version"
    command = ["kaggle", "datasets", mode, "-p", str(directory.resolve()), "-q", "-t", "-r", "zip"]
    if notes is not None:
        command.append("--message=" + notes)
    # Prevent the CLI from falling back to a different legacy or OAuth account.
    env = {k: v for k, v in os.environ.items() if not k.startswith("KAGGLE_")}
    with tempfile.TemporaryDirectory() as tmp:
        env.update(HOME=tmp, USERPROFILE=tmp, KAGGLE_CONFIG_DIR=tmp, KAGGLE_API_TOKEN=token)
        result = subprocess.run(
            command,
            cwd=tmp,
            env=env,
            check=False,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
    # The CLI can exit zero on an API error. Require the explicit success message.
    success = (
        b"Your private Dataset is being created."
        if notes is None
        else b"Dataset version is being created."
    )
    if result.returncode or not any(
        line.startswith(success) for line in result.stdout.splitlines()
    ):
        raise RuntimeError("Kaggle upload unconfirmed.")


def upload(directory: Path, version_notes: str | None = None, share_only: bool = False) -> None:
    try:
        from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetMetadataRequest
        from kagglesdk.kaggle_client import KaggleClient
        from kagglesdk.security.types.oauth_service import IntrospectTokenRequest
    except ImportError:
        raise RuntimeError("Install hac-core[datasets] to upload Kaggle data.") from None

    if version_notes is not None and (not version_notes.strip() or share_only):
        raise ValueError("Supply version notes or use --share-only.")
    data = _metadata(directory, not share_only and version_notes is None)
    if not share_only:
        _check_files(directory)
        files = {child.name for child in directory.iterdir()} - {_METADATA}
        if not files:
            raise ValueError("No dataset files to upload.")
        if any(
            re.fullmatch(
                r"datapackage\.json|(?:kernel|model|model-instance)-metadata\.json|"
                r"dataset-cover-image\.(?:png|jpe?g|webp)",
                name,
            )
            for name in files
        ):
            raise ValueError("Remove reserved files skipped by the Kaggle CLI.")
    request = ApiGetDatasetMetadataRequest()
    request.owner_slug, request.dataset_slug = data["id"].split("/")
    token, _ = kaggle_token()
    error = "Kaggle authentication failed. Check the token and dataset owner."
    try:
        with KaggleClient(api_token=token) as client:
            auth = IntrospectTokenRequest()
            auth.token = token
            identity = client.security.oauth_client.introspect_token(auth)
            if not identity.active or identity.username.casefold() != request.owner_slug.casefold():
                raise ValueError("Wrong account.")
            api = client.datasets.dataset_api_client
            if version_notes is not None:
                error = "Cannot confirm your private Dataset or metadata differs from Kaggle."
                current = _settings(api, request)
                # The version command can also overwrite these fields from local metadata.
                for field in ("description", "subtitle", "keywords"):
                    if field in data and data[field] != getattr(current, field):
                        raise ValueError("Conflicting metadata.")
            if not share_only:
                error = "Upload unconfirmed. Check Kaggle before retrying or adding a version."
                _transfer(directory, token, version_notes)
            error = (
                "Private sharing unconfirmed. Check Kaggle and retry with --share-only "
                "after processing finishes."
            )
            _share(api, request, created=not share_only and version_notes is None)
    except Exception:  # noqa: BLE001 - SDK errors may contain signed URLs or credentials.
        raise RuntimeError(error) from None
    print(f"Private Dataset {data['id']} shared with {_GROUP}.")
