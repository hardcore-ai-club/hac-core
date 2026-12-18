import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hac_core import datasets

SOURCE = "team/data/versions/3"


@pytest.mark.parametrize(
    "config,only",
    [
        ('"../out"="team/data/versions/1"', "all"),
        ('"features/a"="team/data"', "all"),
        ('raw="../demo"', "all"),
        ('raw="demo"', "raw,features"),
        ('raw="demo"\nraw="duplicate"', "all"),
        ("", "all"),
    ],
)
def test_invalid_config(config, only):
    with pytest.raises(ValueError):
        datasets.select_data(config, only)


def test_select_data():
    config = (
        f'raw="demo"\n"external/a"="{SOURCE}"\n"processed/a"="{SOURCE}"\n"features/a"="{SOURCE}"'
    )
    assert datasets.select_data(config, "external,processed") == {
        "external/a": SOURCE,
        "processed/a": SOURCE,
    }


def test_short_token(monkeypatch):
    issue = Mock(return_value=subprocess.CompletedProcess([], 0, "temporary-token\n"))
    monkeypatch.setattr(subprocess, "run", issue)
    assert datasets.short_token() == "temporary-token"
    assert issue.call_args.args[0] == ["kaggle", "auth", "print-access-token", "--expiration", "6h"]
    assert issue.call_args.kwargs["capture_output"]
    issue.return_value = subprocess.CompletedProcess([], 1, "private-output", "private-error")
    with pytest.raises(RuntimeError, match="Could not issue") as failure:
        datasets.short_token()
    assert "private" not in str(failure.value)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    config = Path(datasets.CONFIG)
    config.parent.mkdir()
    config.write_text(f'raw="demo"\n"features/a"="{SOURCE}"', encoding="utf-8")
    fake = SimpleNamespace(dataset_download=Mock(), competition_download=Mock())
    monkeypatch.setitem(sys.modules, "kagglehub", fake)
    return fake


def write_download(source, *, output_dir):
    staged = Path(output_dir)
    staged.mkdir()
    (staged / "input").write_text(source, encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="Slurm uses Linux symlinks")
def test_download_reuses_shared_directories(hub, tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "existing-token")
    issue = Mock()
    monkeypatch.setattr(datasets, "short_token", issue)
    hub.dataset_download.side_effect = write_download
    hub.competition_download.side_effect = write_download
    Path("data").mkdir()
    for kind in ("raw", "features"):
        shared = tmp_path / kind
        shared.mkdir()
        Path("data", kind).symlink_to(shared, target_is_directory=True)

    datasets.download()
    datasets.download()
    issue.assert_not_called()
    hub.dataset_download.assert_called_once()
    hub.competition_download.assert_called_once()
    assert Path("features/a/.hac-source").read_bytes() == SOURCE.encode()
    assert Path("raw/input").read_text(encoding="utf-8") == "demo"
    assert Path("data/raw").is_symlink()
    assert os.environ["KAGGLE_API_TOKEN"] == "existing-token"

    Path(datasets.CONFIG).write_text('"features/a"="team/data/versions/4"', encoding="utf-8")
    with pytest.raises(ValueError, match="Refusing to overwrite"):
        datasets.download()
    assert Path("features/a/input").read_text(encoding="utf-8") == SOURCE


def test_failed_download_removes_staging_and_token(hub, monkeypatch):
    monkeypatch.setattr(datasets, "short_token", lambda: "temporary-token")

    def fail(source, *, output_dir):
        assert os.environ["KAGGLE_API_TOKEN"] == "temporary-token"
        write_download(source, output_dir=output_dir)
        raise OSError("temporary-token")

    hub.competition_download.side_effect = fail
    with pytest.raises(RuntimeError, match="Kaggle download failed") as failure:
        datasets.download("raw")
    assert "temporary-token" not in str(failure.value)
    assert not list(Path("data").iterdir())
    assert "KAGGLE_API_TOKEN" not in os.environ


@pytest.mark.parametrize("matching", [True, False])
def test_concurrent_publication(hub, monkeypatch, matching):
    monkeypatch.setenv("KAGGLE_API_TOKEN", "existing-token")
    target = Path("data/features/a")
    winner = SOURCE if matching else "team/data/versions/4"

    def fetch(source, *, output_dir):
        write_download(source, output_dir=output_dir)
        write_download(winner, output_dir=target)
        (target / ".hac-source").write_text(winner, encoding="utf-8")

    hub.dataset_download.side_effect = fetch
    if matching:
        datasets.download("features")
    else:
        with pytest.raises(OSError, match="Could not prepare"):
            datasets.download("features")
    assert (target / "input").read_text(encoding="utf-8") == winner
    assert list(target.parent.iterdir()) == [target]


@pytest.mark.skipif(os.name == "nt", reason="Creating symlinks may require Windows privileges")
def test_rejects_dataset_destination_symlink(hub, tmp_path):
    Path("data/features").mkdir(parents=True)
    Path("data/features/a").symlink_to(tmp_path, target_is_directory=True)
    with pytest.raises(ValueError, match="Unexpected symlink"):
        datasets.download("features")
    hub.dataset_download.assert_not_called()
