import os
from pathlib import Path

import pytest
from mlflow.tracking import fluent
from mlflow.tracking._tracking_service import utils

from hac_core import auth, drive


@pytest.fixture
def isolated(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for key in tuple(os.environ):
        if key.startswith(("MLFLOW_", "HAC_", "CF_ACCESS_", "RCLONE_")):
            monkeypatch.delenv(key)
    monkeypatch.setenv("RCLONE_CONFIG", os.devnull)
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path.as_posix()}/runs.db")
    monkeypatch.setenv("HAC_DRIVE_FOLDER_ID", "shared")
    monkeypatch.setenv("HAC_USER", "member")
    monkeypatch.setattr(auth, "_access", None)
    monkeypatch.setattr(utils, "_tracking_uri", None)
    monkeypatch.setattr(fluent, "_active_experiment_id", None)
    monkeypatch.setattr(drive, "_run", lambda *a, **kw: pytest.fail("Unexpected rclone command"))
